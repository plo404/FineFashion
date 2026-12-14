from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights

from .config import (
    ARCHITECTURE, CHECKPOINT_DIR, LOG_DIR, TASKS, TRAINING_PROTOCOL,
    TrainConfig, config_hash, ensure_output_path,
)
from .data import ExplicitTripletDataset, Manifest
from .inference import load_or_build_text_features
from .models import (
    AutomaticWeightedLoss, TaskMaskedLinearHead, TaskSupervisedContrastive,
    build_embedding_model, task_masked_cross_entropy,
)
from .proto_cam import ProtoCAMHead


TrainingVariant = Literal["baseline", "proto_cam"]


def class_to_task_tensor() -> torch.Tensor:
    output = torch.full((26,), -1, dtype=torch.long)
    for task in TASKS:
        output[task.start:task.stop] = task.index
    return output


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _worker_seed(worker_id: int) -> None:
    value = torch.initial_seed() % (2**32)
    random.seed(value + worker_id)
    np.random.seed(value + worker_id)


def _logger(run_name: str) -> logging.Logger:
    path = ensure_output_path(
        LOG_DIR / f"train_{run_name}_seed_42_{time.strftime('%Y%m%d_%H%M%S')}.log"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"dfch_train_{run_name}_{id(path)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _plan_hash(dataset: ExplicitTripletDataset) -> str:
    value = json.dumps(dataset.triplet_plan, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _state_to_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


def _model_state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def pretrained_identity(config: TrainConfig) -> dict:
    if not config.pretrained_backbone:
        return {"source": "seeded_random", "sha256": None}
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(ResNet50_Weights.IMAGENET1K_V1.url).name
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"source": "ImageNet-1K V1", "sha256": digest.hexdigest()}


def text_feature_fingerprint(features) -> str:
    digest = hashlib.sha256()
    for task_id, pair in sorted(features.items()):
        digest.update(str(task_id).encode())
        for tensor in pair:
            value = tensor.detach().cpu().contiguous()
            digest.update(str((value.dtype, tuple(value.shape))).encode())
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def training_protocol(config: TrainConfig, manifest: Manifest, variant: str) -> dict:
    return {
        "name": TRAINING_PROTOCOL,
        "manifest_hash": manifest.manifest_hash,
        "architecture": ARCHITECTURE,
        "ensemble": "six_independent_task_networks",
        "checkpoint": "fixed_epoch_20_no_validation_selection",
        "triplets_per_task_per_epoch": config.num_triplets,
        "triplets_per_ensemble_per_epoch": config.num_triplets * len(TASKS),
        "task_sampling": "one_independent_network_per_task_uniform_value",
        "negative_sampling": "full_train_pool_different_value_in_task",
        "base_loss": "bounded_AWL(triplet,task_supervised_contrastive_ANP)+1e-4_KD",
        "classification": "anchor_negative_positive_shared_affine_head_plus_proto_auxiliary",
        "classification_temperature": config.temperature,
        "classification_loss_weight": config.classification_loss_weight,
        "prototype_initialization": "epoch_1_training_anchor_positive_arithmetic_means",
        "prototype_margin": "true_class_cosine_subtract_0_to_0.05_epochs_1_to_5",
        "variant": variant,
        "config": config.to_dict(),
    }


def _build_head(variant: TrainingVariant, config: TrainConfig, mapping: torch.Tensor) -> nn.Module:
    return TaskMaskedLinearHead(config.embedding_dim, 26, mapping, config.temperature)


def build_auxiliary_head(config: TrainConfig, mapping: torch.Tensor, seed: int) -> ProtoCAMHead:
    # Do not consume the shared model/data RNG stream.
    with torch.random.fork_rng(devices=[]):
        # torch.manual_seed also resets CUDA RNGs; only seed the CPU generator
        # used by this CPU-created auxiliary head.
        torch.random.default_generator.manual_seed(seed + 7077)
        head = ProtoCAMHead(config.embedding_dim, 26, config.temperature, mapping, torch.arange(26))
    with torch.no_grad():
        head.prototypes.copy_(nn.functional.normalize(head.prototypes, dim=1))
    return head


def _atomic_torch_save(payload: dict, path: Path) -> Path:
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return path


def regularized_optimizer_groups(model, head, weighting, auxiliary, config):
    """Native Adam learning rates; V1 reconstruction defaults to no L2."""
    groups = []
    backbone_ids = {id(p) for p in model.backbonenet.parameters()}
    for module, default_rate in ((model, config.learning_rate), (head, config.head_learning_rate),
                                 (weighting, config.learning_rate), (auxiliary, config.prototype_learning_rate)):
        if module is None:
            continue
        buckets = {}
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad:
                continue
            rate = config.backbone_learning_rate if module is model and id(parameter) in backbone_ids else default_rate
            decay = config.weight_decay if parameter.ndim > 1 and not name.endswith("bias") else 0.0
            buckets.setdefault((rate, decay), []).append(parameter)
        groups.extend({"params": parameters, "lr": rate, "weight_decay": decay}
                      for (rate, decay), parameters in buckets.items())
    return groups


def validate_final_epoch(payload):
    """Formal weights come from epoch 20, never validation epoch selection."""
    if payload.get("training_protocol", {}).get("name") == "deepfashion_proto_baseline_finetune_v1":
        return (payload.get("epochs_trained") == 20
                and payload.get("epoch") == payload.get("selected_epoch")
                and payload.get("epoch") in (5, 10, 15, 20)
                and payload.get("variant") == "proto_cam"
                and bool(payload.get("source_checkpoint_sha256")))
    return (
        payload.get("epoch") == 20 and payload.get("epochs_trained") == 20
        and "selected_epoch" not in payload and "validation_selection" not in payload
        and "task_epoch_candidates" not in payload
    )


def run_training(
    manifest: Manifest,
    config: TrainConfig,
    device: torch.device,
    *,
    variant: TrainingVariant,
    output_path: Path | None = None,
    run_name: str | None = None,
    task_index: int | None = None,
    warm_start: Path | None = None,
    initial_prototypes: torch.Tensor | None = None,
    snapshot_dir: Path | None = None,
) -> Path:
    """Execute the dataset-specific source training recipe.
    Training labels supervise only the prescribed triplet/contrastive/head
    terms. Physical microbatches define actual BN statistics and comparison
    sets; accumulating gradients is not asserted to enlarge those sets.
    Optimizer updates the student and enabled heads; EMA is updated once
    per prescribed step. Checkpoints bind the manifest and training recipe.
    Do not replace this implementation with another backend: supervision
    scope, loss weighting, initialization and selection differ intentionally."""
    if variant not in ("baseline", "proto_cam"):
        raise ValueError(f"Unsupported training variant: {variant}")
    run_name = run_name or variant
    log = _logger(run_name)
    text_features = load_or_build_text_features(device)
    mapping = class_to_task_tensor()
    protocol = training_protocol(config, manifest, variant)
    source_payload = None
    source_hash = None
    if warm_start is not None:
        if variant != "proto_cam" or snapshot_dir is None or initial_prototypes is None:
            raise ValueError("Warm-start requires Proto, train-only prototypes and private snapshots")
        source_payload = torch.load(warm_start, map_location="cpu", weights_only=False)
        if (source_payload.get("variant") != "baseline" or not validate_final_epoch(source_payload)
                or source_payload.get("manifest_hash") != manifest.manifest_hash
                or source_payload.get("ensemble_size") != 6):
            raise ValueError("Warm-start source must be the frozen complete baseline")
        from .inference import checkpoint_fingerprint
        source_hash = checkpoint_fingerprint(warm_start)
        protocol.update(name="deepfashion_proto_baseline_finetune_v1",
                        checkpoint="validation_top1_global_epoch_after_20_trained",
                        source_checkpoint_sha256=source_hash,
                        prototype_initialization="frozen_baseline_train_arithmetic_means",
                        prototype_margin="none", batchnorm="frozen_running_statistics_trainable_affine",
                        additional_epochs=20)
    protocol_hash = config_hash(protocol)
    task_models: dict[str, dict] = {}
    task_heads: dict[str, dict] = {}
    task_auxiliary_states: dict[str, dict] = {}
    task_training_states: dict[str, dict] = {}
    task_initial_head_hashes: dict[str, str] = {}
    task_head_types: dict[str, str] = {}
    task_initial_hashes: dict[str, str] = {}
    task_plan_hashes: dict[str, tuple[str, ...]] = {}
    task_diagnostics: dict[str, dict] = {}
    target = ensure_output_path(output_path or CHECKPOINT_DIR / variant / "seed_42" / "model_final.pth.tar")
    initialization = None
    log.info(
        "variant=%s device=%s manifest=%s protocol=%s ensemble_tasks=%d cls_weight=%.3f activation_checkpointing=%s",
        variant, device, manifest.manifest_hash, protocol_hash, len(TASKS),
        config.classification_loss_weight, config.activation_checkpointing,
    )

    selected_tasks = TASKS if task_index is None else tuple(task for task in TASKS if task.index == task_index)
    if not selected_tasks:
        raise ValueError("Invalid task index")
    for task in selected_tasks:
        task_seed = config.seed + task.index * 1009
        seed_everything(task_seed)
        model = build_embedding_model(
            config.embedding_dim, config.ema_decay, config.pretrained_backbone
        ).to(device)
        model.backbonenet.activation_checkpointing = config.activation_checkpointing
        if initialization is None:
            initialization = pretrained_identity(config)
        head = _build_head(variant, config, mapping).to(device)
        auxiliary = build_auxiliary_head(config, mapping, task_seed).to(device) if variant == "proto_cam" else None
        weighting = AutomaticWeightedLoss(2).to(device)
        if source_payload is not None:
            model.load_state_dict(source_payload["task_model_states"][str(task.index)], strict=True)
            head.load_state_dict(source_payload["task_head_states"][str(task.index)], strict=True)
            weighting.load_state_dict(source_payload["task_training_states"][str(task.index)]["automatic_weights"], strict=True)
            with torch.no_grad():
                auxiliary.prototypes.copy_(nn.functional.normalize(initial_prototypes.to(device), dim=1))
        task_initial_hashes[str(task.index)] = _model_state_hash(model)
        task_initial_head_hashes[str(task.index)] = _model_state_hash(head)
        contrastive_loss = TaskSupervisedContrastive(
            config.contrastive_temperature
        ).to(device)
        margin_loss = nn.MarginRankingLoss(margin=config.margin)
        groups = regularized_optimizer_groups(model, head, weighting, auxiliary, config)
        optimizer = optim.Adam(groups)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, config.step_size, gamma=config.decay_rate
        )
        dataset = ExplicitTripletDataset(
            manifest.images("train"), text_features,
            num_triplets=config.num_triplets, seed=config.seed, task_id=task.index,
        )
        plan_hashes: list[str] = []
        last_totals: dict[str, float] = {}
        sums = torch.zeros(26, config.embedding_dim, device=device)
        counts = torch.zeros(26, device=device)

        for epoch in range(1, config.epochs + 1):
            dataset.set_epoch(epoch)
            plan_hash = _plan_hash(dataset)
            plan_hashes.append(plan_hash)
            loader = DataLoader(
                dataset, batch_size=config.batch_size, shuffle=True,
                num_workers=config.num_workers, pin_memory=device.type == "cuda",
                worker_init_fn=_worker_seed,
                generator=torch.Generator().manual_seed(
                    config.seed * 1_000_003 + task.index * 97_409 + epoch
                ),
            )
            model.train()
            if source_payload is not None:
                for module in model.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
            head.train()
            weighting.train()
            totals = {key: 0.0 for key in (
                "total", "triplet", "contrastive", "kd", "class",
                "active_triplet", "classification_accuracy",
                "head_gradient_norm", "positive_similarity", "negative_similarity",
                "prototype_ce", "prototype_gradient_norm", "weighted_kd", "weighted_prototype",
                "weighted_triplet", "weighted_nce", "legal_logit_rms",
                "classification_embedding_gradient", "prototype_embedding_gradient", "embedding_gradient_cosine",
            )}
            seen = 0
            gradient_seen = 0
            for batch_index, batch in enumerate(loader):
                (
                    anchor, negative, positive, anchor_aug, negative_aug, positive_aug,
                    task_ids, text0, text1, anchor_ids, negative_ids, positive_ids,
                ) = [value.to(device, non_blocking=True) for value in batch]
                if not bool((task_ids == task.index).all()):
                    raise RuntimeError("A task-specific loader emitted another task")
                anchor_embedding, anchor_student, anchor_teacher = model(
                    anchor, text0, text1, augmented_images=anchor_aug
                )
                negative_embedding, negative_student, negative_teacher = model(
                    negative, text0, text1, augmented_images=negative_aug
                )
                positive_embedding, positive_student, positive_teacher = model(
                    positive, text0, text1, augmented_images=positive_aug
                )
                negative_similarity = (anchor_embedding * negative_embedding).sum(dim=1)
                positive_similarity = (anchor_embedding * positive_embedding).sum(dim=1)
                ranking_target = negative_similarity.new_full(negative_similarity.shape, -1.0)
                triplet = margin_loss(negative_similarity, positive_similarity, ranking_target)

                all_embeddings = torch.cat((anchor_embedding, negative_embedding, positive_embedding), dim=0)
                all_targets = torch.cat((anchor_ids, negative_ids, positive_ids), dim=0)
                all_tasks = torch.cat((task_ids, task_ids, task_ids), dim=0)
                if epoch == 1:
                    with torch.no_grad():
                        initialization_targets = torch.cat((anchor_ids, positive_ids))
                        initialization_features = torch.cat((anchor_embedding, positive_embedding)).detach()
                        sums.index_add_(0, initialization_targets, initialization_features)
                        counts.index_add_(0, initialization_targets, torch.ones_like(initialization_targets, dtype=sums.dtype))
                contrastive = contrastive_loss(all_embeddings, all_targets)
                kd = sum(
                    nn.functional.mse_loss(
                        nn.functional.normalize(student, dim=1),
                        nn.functional.normalize(teacher.detach(), dim=1),
                    )
                    for student, teacher in (
                        (anchor_student, anchor_teacher),
                        (negative_student, negative_teacher),
                        (positive_student, positive_teacher),
                    )
                )
                logits = head(all_embeddings, all_tasks)
                classification = task_masked_cross_entropy(
                    logits, all_targets, all_tasks, mapping.to(device),
                    label_smoothing=config.label_smoothing,
                )
                total = (
                    weighting(triplet, contrastive)
                    + config.kd_weight * kd
                    + config.classification_loss_weight * classification
                )
                prototype_ce = total.new_zeros(())
                auxiliary_weight = config.auxiliary_weight(epoch)
                if auxiliary is not None and auxiliary_weight > 0:
                    prototype_ce = task_masked_cross_entropy(
                        auxiliary.training_logits(all_embeddings, all_tasks, all_targets,
                                                  config.auxiliary_margin(epoch)), all_targets, all_tasks,
                        mapping.to(device), label_smoothing=config.label_smoothing,
                    )
                    total = total + auxiliary_weight * prototype_ce
                if not bool(torch.isfinite(total)):
                    raise FloatingPointError(
                        f"Non-finite loss task={task.key} epoch={epoch} batch={batch_index}"
                    )
                optimizer.zero_grad(set_to_none=True)
                class_gradient = proto_gradient = gradient_cosine = 0.0
                if batch_index % config.log_interval == 0:
                    cg, = torch.autograd.grad(config.classification_loss_weight * classification,
                                              all_embeddings, retain_graph=True)
                    class_gradient = float(cg.norm())
                    if auxiliary is not None and auxiliary_weight > 0:
                        pg, = torch.autograd.grad(auxiliary_weight * prototype_ce, all_embeddings, retain_graph=True)
                        proto_gradient = float(pg.norm())
                        gradient_cosine = float(nn.functional.cosine_similarity(cg.flatten(), pg.flatten(), dim=0))
                total.backward()
                nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"]],
                    float("inf"), error_if_nonfinite=True,
                )
                head_gradient = sum(
                    float(parameter.grad.detach().square().sum())
                    for parameter in head.parameters() if parameter.grad is not None
                ) ** 0.5
                prototype_gradient = 0.0 if auxiliary is None else sum(
                    float(p.grad.detach().square().sum()) for p in auxiliary.parameters() if p.grad is not None
                ) ** 0.5
                optimizer.step()
                with torch.no_grad():
                    weighting.params.clamp_(-5, 5)
                if auxiliary is not None:
                    with torch.no_grad():
                        auxiliary.prototypes.copy_(nn.functional.normalize(auxiliary.prototypes, dim=1))
                model.update_teacher()

                count = anchor.shape[0]
                seen += count
                if batch_index % config.log_interval == 0:
                    gradient_seen += count
                active = (
                    negative_similarity + config.margin > positive_similarity
                ).float().mean()
                accuracy = (logits.detach().argmax(dim=1) == all_targets).float().mean()
                values = {
                    "total": total, "triplet": triplet, "contrastive": contrastive,
                    "kd": kd, "class": classification, "active_triplet": active,
                    "classification_accuracy": accuracy,
                    "head_gradient_norm": total.new_tensor(head_gradient),
                    "positive_similarity": positive_similarity.mean(),
                    "negative_similarity": negative_similarity.mean(),
                    "prototype_ce": prototype_ce,
                    "prototype_gradient_norm": total.new_tensor(prototype_gradient),
                    "weighted_kd": config.kd_weight * kd,
                    "weighted_prototype": auxiliary_weight * prototype_ce,
                    "weighted_triplet": torch.exp(-weighting.params[0].detach().clamp(-5, 5)) * triplet,
                    "weighted_nce": torch.exp(-weighting.params[1].detach().clamp(-5, 5)) * contrastive,
                    "legal_logit_rms": logits.detach()[:, task.start:task.stop].square().mean().sqrt(),
                    "classification_embedding_gradient": total.new_tensor(class_gradient),
                    "prototype_embedding_gradient": total.new_tensor(proto_gradient),
                    "embedding_gradient_cosine": total.new_tensor(gradient_cosine),
                }
                for key, value in values.items():
                    totals[key] += float(value.detach()) * count
                if batch_index % config.log_interval == 0:
                    log.info(
                        "task=%s epoch=%d batch=%d total=%.4f tri=%.4f task_supcon=%.4f "
                        "kd=%.6f class=%.4f active=%.3f class_acc=%.4f head_grad=%.4f aux_weight=%.5f proto_ce=%.4f proto_grad=%.4f",
                        task.key, epoch, batch_index, float(total), float(triplet),
                        float(contrastive), float(kd), float(classification), float(active),
                        float(accuracy), head_gradient, auxiliary_weight, float(prototype_ce), prototype_gradient,
                    )
            scheduler.step()
            if epoch == 1 and auxiliary is not None and config.prototype_loss_weight > 0 and source_payload is None:
                auxiliary.initialize_from_training_sums(sums, counts,
                    torch.arange(task.start, task.stop, device=device))
            last_totals = {key: value / max(1, seen) for key, value in totals.items()}
            for key in ("classification_embedding_gradient", "prototype_embedding_gradient", "embedding_gradient_cosine"):
                last_totals[key] = totals[key] / max(1, gradient_seen)
            if auxiliary is not None and config.auxiliary_weight(epoch) > 0 and last_totals["prototype_gradient_norm"] <= 0:
                raise RuntimeError(f"Auxiliary prototype received no training gradient: {task.key}/{epoch}")
            log.info(
                "task=%s epoch=%d plan=%s train=%s awl=%s effective_awl=%s head_norm=%.4f",
                task.key, epoch, plan_hash[:12], json.dumps(last_totals),
                [float(value.detach()) for value in weighting.params],
                [float(torch.exp(-value.detach().clamp(-5, 5))) for value in weighting.params],
                float(head.classifier.weight.detach().norm(dim=1).mean()),
            )
            if source_payload is not None and epoch in (5, 10, 15, 20):
                key = str(task.index)
                snapshot = {
                    "epoch": epoch, "selected_epoch": epoch, "epochs_trained": 20,
                    "training_incomplete": epoch < 20,
                    "variant": variant, "ensemble_size": 1,
                    "source_checkpoint_sha256": source_hash,
                    "task_model_states": {key: _state_to_cpu(model)},
                    "task_head_states": {key: _state_to_cpu(head)},
                    "task_auxiliary_states": {key: _state_to_cpu(auxiliary)},
                    "task_training_states": {key: {"automatic_weights": _state_to_cpu(weighting)}},
                    "task_head_types": {key: type(head).__name__},
                    "task_triplet_plan_hashes": {key: tuple(plan_hashes)},
                    "task_initial_model_hashes": {key: task_initial_hashes[key]},
                    "task_initial_head_hashes": {key: task_initial_head_hashes[key]},
                    "task_diagnostics": {key: last_totals},
                    "manifest_hash": manifest.manifest_hash, "manifest_protocol": manifest.protocol,
                    "train_config": config.to_dict(), "training_protocol": protocol,
                    "training_protocol_hash": protocol_hash, "initialization": initialization,
                    "task_text_features_sha256": text_feature_fingerprint(text_features),
                }
                _atomic_torch_save(snapshot, snapshot_dir / f"epoch_{epoch}" / f"task_{task.index}.pt")

        task_models[str(task.index)] = _state_to_cpu(model)
        task_heads[str(task.index)] = _state_to_cpu(head)
        if auxiliary is not None:
            task_auxiliary_states[str(task.index)] = _state_to_cpu(auxiliary)
        task_training_states[str(task.index)] = {
            "optimizer": None, "optimizer_resume_supported": False, "scheduler": scheduler.state_dict(),
            "automatic_weights": _state_to_cpu(weighting),
        }
        task_head_types[str(task.index)] = type(head).__name__
        task_plan_hashes[str(task.index)] = tuple(plan_hashes)
        task_diagnostics[str(task.index)] = last_totals
        del optimizer, scheduler, weighting, head, model, auxiliary
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "epoch": config.epochs,
        "epochs_trained": config.epochs,
        "variant": variant,
        "ensemble_size": len(selected_tasks),
        "task_model_states": task_models,
        "task_head_states": task_heads,
        "task_auxiliary_states": task_auxiliary_states,
        "task_training_states": task_training_states,
        "task_initial_head_hashes": task_initial_head_hashes,
        "task_head_types": task_head_types,
        "task_initial_model_hashes": task_initial_hashes,
        "task_triplet_plan_hashes": task_plan_hashes,
        "task_diagnostics": task_diagnostics,
        "manifest_hash": manifest.manifest_hash,
        "manifest_protocol": manifest.protocol,
        "train_config": config.to_dict(),
        "training_protocol": protocol,
        "training_protocol_hash": protocol_hash,
        "initialization": initialization,
        "task_text_features_sha256": text_feature_fingerprint(text_features),
    }
    if source_payload is not None:
        payload.update(selected_epoch=20, source_checkpoint_sha256=source_hash)
    _atomic_torch_save(payload, target)
    if output_path is None:
        _atomic_torch_save(payload, CHECKPOINT_DIR / variant / "seed_42" / "checkpoint.pth.tar")
    log.info("training complete ensemble=%d checkpoint=%s", len(TASKS), target)
    return Path(target)
