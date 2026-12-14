from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import (
    ARCHITECTURE, CHECKPOINT_DIR, LOG_DIR, TRAINING_PROTOCOL, TrainConfig,
    config_hash, ensure_output_path,
)
from .data import ExplicitTripletDataset, Manifest
from .inference import load_or_build_text_features
from .models import (
    AutomaticWeightedLoss, LinearClassificationHead, TaskSupervisedContrastive,
    build_embedding_model,
)
from .proto_cam import ProtoCAMHead


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_seed(worker_id: int) -> None:
    value = torch.initial_seed() % (2**32)
    random.seed(value + worker_id)
    np.random.seed(value + worker_id)


def _logger(name: str) -> logging.Logger:
    path = ensure_output_path(LOG_DIR / f"train_{name}_seed_42_{time.strftime('%Y%m%d_%H%M%S')}.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    output = logging.getLogger(f"cub_train_{name}_{id(path)}")
    output.setLevel(logging.INFO)
    output.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        output.addHandler(handler)
    return output


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _plan_hash(dataset: ExplicitTripletDataset) -> str:
    return hashlib.sha256(json.dumps(dataset.triplet_plan, separators=(",", ":")).encode()).hexdigest()


def _atomic_save(payload: dict, path: Path) -> Path:
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return path


def training_protocol(config: TrainConfig, manifest: Manifest, variant: str, source_hash=None) -> dict:
    return {
        "name": TRAINING_PROTOCOL,
        "variant": variant,
        "manifest_hash": manifest.manifest_hash,
        "manifest_protocol": manifest.protocol,
        "architecture": ARCHITECTURE,
        "checkpoint": "fixed_epoch_20_no_test_selection",
        "base_loss": "bounded_AWL(triplet,class_supervised_contrastive_ANP)+1e-4_KD",
        "classification": "temperature_scaled_affine_head_ANP",
        "prototype": (
            "train_mean_initialized_direction_auxiliary_no_margin_no_compactness"
            if variant == "proto_cam" else None
        ),
        "source_checkpoint_sha256": source_hash,
        "config": config.to_dict(),
    }


def _optimizer_groups(model, head, weighting, prototype, config):
    backbone = {id(parameter) for parameter in model.backbonenet.parameters()}
    groups = []
    for module, default_lr in (
        (model, config.learning_rate),
        (head, config.head_learning_rate),
        (weighting, config.learning_rate),
        (prototype, config.prototype_learning_rate),
    ):
        if module is None:
            continue
        buckets = {}
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            lr = config.backbone_learning_rate if module is model and id(parameter) in backbone else default_lr
            buckets.setdefault(lr, []).append(parameter)
        groups.extend({"params": parameters, "lr": lr} for lr, parameters in buckets.items())
    return groups


def validate_checkpoint(payload: dict, manifest: Manifest, variant: str) -> None:
    if payload.get("training_protocol", {}).get("name") != TRAINING_PROTOCOL:
        raise ValueError("Legacy CUB checkpoint protocol")
    if payload.get("manifest_hash") != manifest.manifest_hash:
        raise ValueError("Checkpoint manifest mismatch")
    if payload.get("variant") != variant or payload.get("epoch") != 20:
        raise ValueError("Checkpoint variant/epoch mismatch")
    if not payload.get("model_state") or not payload.get("classification_state"):
        raise ValueError("Checkpoint lacks model or classification head")
    if variant == "proto_cam" and not payload.get("proto_state"):
        raise ValueError("Proto checkpoint lacks auxiliary prototypes")


def run_training(
    manifest: Manifest,
    config: TrainConfig,
    device: torch.device,
    *,
    variant: str,
    namespace: str,
    warm_start: Path | None = None,
    initial_prototypes: torch.Tensor | None = None,
    resume: bool = False,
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
        raise ValueError("Only baseline and proto_cam are formal variants")
    if (variant == "proto_cam") != (warm_start is not None):
        raise ValueError("Proto must warm-start from its matching baseline")
    if variant == "proto_cam" and initial_prototypes is None:
        raise ValueError("Proto requires train-only class-mean initialization")

    seed_everything(config.seed)
    log = _logger(f"{namespace.replace('/', '_')}_{variant}")
    text_features = load_or_build_text_features(device)
    model = build_embedding_model(config.embedding_dim, config.ema_decay, config.pretrained_backbone).to(device)
    model.backbonenet.activation_checkpointing = config.activation_checkpointing
    head = LinearClassificationHead(config.embedding_dim, manifest.num_classes, config.temperature).to(device)
    weighting = AutomaticWeightedLoss(2).to(device)
    prototype = None
    source_hash = None
    if warm_start is not None:
        source = torch.load(warm_start, map_location="cpu", weights_only=False)
        validate_checkpoint(source, manifest, "baseline")
        source_hash = _sha256_file(warm_start)
        model.load_state_dict(source["model_state"], strict=True)
        head.load_state_dict(source["classification_state"], strict=True)
        weighting.load_state_dict(source["weighting_state"], strict=True)
        prototype = ProtoCAMHead(config.embedding_dim, manifest.num_classes, config.temperature).to(device)
        if initial_prototypes.shape != prototype.prototypes.shape:
            raise ValueError("Initial prototype shape mismatch")
        with torch.no_grad():
            prototype.prototypes.copy_(nn.functional.normalize(initial_prototypes.to(device), dim=1))

    initial_model_hash = _state_hash(model)
    initial_head_hash = _state_hash(head)
    protocol = training_protocol(config, manifest, variant, source_hash)
    protocol_hash = config_hash(protocol)
    optimizer = optim.Adam(_optimizer_groups(model, head, weighting, prototype, config))
    scheduler = optim.lr_scheduler.StepLR(optimizer, config.step_size, gamma=config.decay_rate)
    margin_loss = nn.MarginRankingLoss(config.margin)
    supcon = TaskSupervisedContrastive(config.contrastive_temperature).to(device)
    dataset = ExplicitTripletDataset(
        manifest.select("train"), text_features, num_triplets=config.num_triplets,
        seed=config.seed, negative_scope="global",
    )
    output_dir = ensure_output_path(CHECKPOINT_DIR / namespace / variant / "seed_42")
    final_path = output_dir / "model_final.pth.tar"
    latest_path = output_dir / "checkpoint.pth.tar"
    plan_hashes = []
    last_diagnostics = {}
    accumulation = config.batch_size // config.micro_batch_size
    start_epoch = 1
    payload = None
    if resume and latest_path.exists():
        candidate = torch.load(latest_path, map_location="cpu", weights_only=False)
        identity_matches = (
            candidate.get("variant") == variant
            and candidate.get("manifest_hash") == manifest.manifest_hash
            and candidate.get("train_config") == config.to_dict()
            and candidate.get("training_protocol_hash") == protocol_hash
            and candidate.get("source_checkpoint_sha256") == source_hash
            and 1 <= int(candidate.get("epoch", 0)) <= config.epochs
        )
        required_states = all(candidate.get(key) is not None for key in (
            "model_state", "classification_state", "weighting_state",
            "optimizer_state", "scheduler_state",
        ))
        if prototype is not None:
            required_states = required_states and candidate.get("proto_state") is not None
        if not identity_matches or not required_states:
            raise ValueError(f"Refusing incompatible/incomplete resume checkpoint: {latest_path}")
        model.load_state_dict(candidate["model_state"], strict=True)
        head.load_state_dict(candidate["classification_state"], strict=True)
        weighting.load_state_dict(candidate["weighting_state"], strict=True)
        if prototype is not None:
            prototype.load_state_dict(candidate["proto_state"], strict=True)
        optimizer.load_state_dict(candidate["optimizer_state"])
        scheduler.load_state_dict(candidate["scheduler_state"])
        plan_hashes = list(candidate.get("triplet_plan_hashes", ()))
        if len(plan_hashes) != int(candidate["epoch"]):
            raise ValueError("Resume checkpoint has an invalid triplet-plan history")
        initial_model_hash = candidate.get("initial_model_hash", initial_model_hash)
        initial_head_hash = candidate.get("initial_head_hash", initial_head_hash)
        last_diagnostics = dict(candidate.get("diagnostics", {}))
        start_epoch = int(candidate["epoch"]) + 1
        payload = candidate
        log.info("resuming checkpoint=%s completed_epoch=%d", latest_path, start_epoch - 1)
    log.info("variant=%s manifest=%s protocol=%s warm_start=%s low_memory=%s",
             variant, manifest.manifest_hash, protocol_hash, bool(warm_start), config.activation_checkpointing)

    for epoch in range(start_epoch, config.epochs + 1):
        dataset.set_epoch(epoch)
        plan_hashes.append(_plan_hash(dataset))
        loader = DataLoader(
            dataset, batch_size=config.micro_batch_size, shuffle=True,
            num_workers=config.num_workers, pin_memory=device.type == "cuda",
            worker_init_fn=_worker_seed,
            generator=torch.Generator().manual_seed(config.seed * 1_000_003 + epoch),
        )
        model.train()
        if warm_start is not None:
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        head.train()
        weighting.train()
        if prototype is not None:
            prototype.train()
        totals = {key: 0.0 for key in (
            "total", "triplet", "supcon", "classification", "kd", "prototype",
            "active_triplet", "classification_accuracy", "prototype_gradient_norm",
        )}
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(loader):
            (
                anchor, negative, positive, anchor_aug, negative_aug, positive_aug,
                task_ids, text0, text1, anchor_ids, negative_ids, positive_ids,
            ) = [value.to(device, non_blocking=True) for value in batch]
            ae, astudent, ateacher = model(anchor, text0, text1, augmented_images=anchor_aug)
            ne, nstudent, nteacher = model(negative, text0, text1, augmented_images=negative_aug)
            pe, pstudent, pteacher = model(positive, text0, text1, augmented_images=positive_aug)
            negative_similarity = (ae * ne).sum(1)
            positive_similarity = (ae * pe).sum(1)
            triplet = margin_loss(negative_similarity, positive_similarity, -torch.ones_like(negative_similarity))
            embeddings = torch.cat((ae, ne, pe))
            targets = torch.cat((anchor_ids, negative_ids, positive_ids))
            contrastive = supcon(embeddings, targets)
            main_logits = head(embeddings)
            classification = nn.functional.cross_entropy(
                main_logits, targets, label_smoothing=config.label_smoothing
            )
            kd = sum(
                nn.functional.mse_loss(nn.functional.normalize(student, dim=1),
                                       nn.functional.normalize(teacher.detach(), dim=1))
                for student, teacher in ((astudent, ateacher), (nstudent, nteacher), (pstudent, pteacher))
            )
            proto_loss = embeddings.new_zeros(())
            auxiliary_weight = config.auxiliary_weight(epoch)
            if prototype is not None and auxiliary_weight > 0:
                proto_loss = nn.functional.cross_entropy(
                    prototype(embeddings), targets, label_smoothing=config.label_smoothing
                )
            total = (
                weighting(triplet, contrastive) + config.kd_weight * kd
                + config.classification_loss_weight * classification
                + auxiliary_weight * proto_loss
            )
            if not bool(torch.isfinite(total)):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch} batch={batch_index}")
            window_start = (batch_index // accumulation) * accumulation
            window_size = min(accumulation, len(loader) - window_start)
            (total / window_size).backward()
            stepped = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(loader)
            prototype_gradient = 0.0
            if stepped:
                if prototype is not None:
                    prototype_gradient = sum(
                        float(p.grad.detach().square().sum())
                        for p in prototype.parameters() if p.grad is not None
                    ) ** 0.5
                nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"]],
                    float("inf"), error_if_nonfinite=True,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    weighting.params.clamp_(-5, 5)
                    if prototype is not None:
                        prototype.prototypes.copy_(nn.functional.normalize(prototype.prototypes, dim=1))
                model.update_teacher()
            count = len(anchor)
            seen += count
            values = {
                "total": total, "triplet": triplet, "supcon": contrastive,
                "classification": classification, "kd": kd, "prototype": proto_loss,
                "active_triplet": (negative_similarity + config.margin > positive_similarity).float().mean(),
                "classification_accuracy": (main_logits.detach().argmax(1) == targets).float().mean(),
                "prototype_gradient_norm": total.new_tensor(prototype_gradient),
            }
            for key, value in values.items():
                totals[key] += float(value.detach()) * count
            if batch_index % config.log_interval == 0:
                log.info("epoch=%d batch=%d total=%.4f tri=%.4f supcon=%.4f cls=%.4f proto=%.4f aux=%.5f",
                         epoch, batch_index, float(total), float(triplet), float(contrastive),
                         float(classification), float(proto_loss), auxiliary_weight)
        scheduler.step()
        last_diagnostics = {key: value / max(1, seen) for key, value in totals.items()}
        if prototype is not None and epoch >= 2 and last_diagnostics["prototype_gradient_norm"] <= 0:
            raise RuntimeError("Auxiliary prototype received no gradient")
        payload = {
            "epoch": epoch, "epochs_trained": config.epochs, "variant": variant,
            "model_state": model.state_dict(), "classification_state": head.state_dict(),
            "weighting_state": weighting.state_dict(),
            "proto_state": prototype.state_dict() if prototype is not None else None,
            "head_type": "LinearClassificationHead", "head_class_count": manifest.num_classes,
            "manifest_hash": manifest.manifest_hash, "manifest_protocol": manifest.protocol,
            "train_config": config.to_dict(), "training_protocol": protocol,
            "training_protocol_hash": protocol_hash, "source_checkpoint_sha256": source_hash,
            "initial_model_hash": initial_model_hash, "initial_head_hash": initial_head_hash,
            "triplet_plan_hashes": tuple(plan_hashes), "diagnostics": last_diagnostics,
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
        }
        _atomic_save(payload, latest_path)
        log.info("epoch=%d plan=%s diagnostics=%s", epoch, plan_hashes[-1][:12], json.dumps(last_diagnostics))

    if payload is None:
        raise RuntimeError("Training produced no checkpoint payload")
    _atomic_save(payload, final_path)
    validate_checkpoint(payload, manifest, variant)
    log.info("training complete checkpoint=%s sha256=%s", final_path, _sha256_file(final_path))
    return final_path
