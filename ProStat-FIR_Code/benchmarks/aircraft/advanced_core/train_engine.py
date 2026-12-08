from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import (
    CHECKPOINT_DIR,
    DATASET_KIND,
    DATASET_NAME,
    LOG_DIR,
    PREPROCESSING_POLICY,
    SPLIT_POLICY,
    SUPER_CATEGORIES,
    TrainConfig,
    config_hash,
    ensure_output_path,
)
from .data import ExplicitTripletDataset, Manifest
from .inference import load_or_build_text_features, manifest_class_to_task
from .models import (
    AutomaticWeightedLoss, InstanceInfoNCELoss,
    LinearClassificationHead, build_embedding_model,
)
from .proto_cam import ProtoCAMHead


TrainingVariant = Literal["baseline", "proto_cam"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_seed(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed + worker_id)
    np.random.seed(worker_seed + worker_id)


def _training_protocol(config: TrainConfig, manifest: Manifest) -> dict:
    payload = config.to_dict()
    payload.pop("seed", None)
    for auxiliary_key in (
        "classifier_learning_rate", "temperature", "classification_loss_weight",
        "proto_compact_weight", "proto_label_smoothing",
    ):
        payload.pop(auxiliary_key, None)
    return {
        "name": "public_fgic_448_classification_v1",
        "dataset": {
            "name": DATASET_NAME,
            "kind": DATASET_KIND,
            "manifest_hash": manifest.manifest_hash,
            "split_policy": SPLIT_POLICY,
            "preprocessing_policy": PREPROCESSING_POLICY,
            "task_prompts": [item.text_name for item in SUPER_CATEGORIES],
        },
        "architecture": "resnet50_layer3_1024x28x28_asa_aca_128",
        "base_loss": "upstream_awl(triplet,anchor_positive_infonce)",
        "kd_role": "diagnostic_only",
        "checkpoint_metric": "frozen_epoch_20_no_test_selection",
        "train_config_without_seed": payload,
    }


def create_logger(name: str) -> logging.Logger:
    log_path = ensure_output_path(LOG_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"advanced_{name}_{id(log_path)}")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _triplet_plan_hash(dataset: ExplicitTripletDataset) -> str:
    encoded = json.dumps(dataset.triplet_plan, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _module_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def run_training(
    manifest: Manifest,
    config: TrainConfig,
    device: torch.device,
    *,
    variant: TrainingVariant = "baseline",
    run_name: str | None = None,
    checkpoint_namespace: str = "classification_standard",
    checkpoint_mode: Literal["final_epoch"] = "final_epoch",
) -> Path:
    """Execute the dataset-specific source training recipe.
    Training labels supervise only the prescribed triplet/contrastive/head
    terms. Physical microbatches define actual BN statistics and comparison
    sets; accumulating gradients is not asserted to enlarge those sets.
    Optimizer updates the student and enabled heads; EMA is updated once
    per prescribed step. Checkpoints bind the manifest and training recipe.
    Do not replace this implementation with another backend: supervision
    scope, loss weighting, initialization and selection differ intentionally."""
    if variant not in {"baseline", "proto_cam"}:
        raise ValueError(f"Unknown training variant: {variant}")
    seed_everything(config.seed)
    logger = create_logger(f"train_{variant}_{(run_name or f'seed_{config.seed}').replace('/', '_')}")
    protocol = _training_protocol(config, manifest)
    protocol_hash = config_hash(protocol)
    logger.info(
        "variant=%s device=%s manifest=%s protocol=%s",
        variant, device, manifest.manifest_hash, protocol_hash,
    )
    text_features = load_or_build_text_features(device)
    model = build_embedding_model(
        config.embedding_dim, config.ema_decay, config.pretrained_backbone
    ).to(device)
    initial_model_hash = _module_state_hash(model)
    base_weighting = AutomaticWeightedLoss(2).to(device)
    info_nce = InstanceInfoNCELoss(temperature=0.3).to(device)

    head: Optional[ProtoCAMHead] = None
    classification_head: Optional[nn.Module] = None
    head_class_count = max(manifest.training_class_ids) + 1
    if variant == "proto_cam":
        head = ProtoCAMHead(
            config.embedding_dim, manifest.num_classes, config.temperature,
            manifest_class_to_task(manifest), torch.tensor(manifest.training_class_ids),
        ).to(device)
    elif variant == "baseline":
        classification_head = LinearClassificationHead(
            config.embedding_dim, head_class_count
        ).to(device)
    parameter_groups = [
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": config.learning_rate},
        {"params": base_weighting.parameters(), "lr": config.learning_rate},
    ]
    if head is not None:
        parameter_groups.append({"params": head.parameters(), "lr": config.classifier_learning_rate})
    if classification_head is not None:
        parameter_groups.append({"params": classification_head.parameters(), "lr": config.classifier_learning_rate})
    optimizer = optim.Adam(parameter_groups)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=config.step_size, gamma=config.decay_rate
    )
    criterion = nn.MarginRankingLoss(margin=config.margin)
    train_dataset = ExplicitTripletDataset(
        manifest.select("train"), text_features,
        num_triplets=config.num_triplets, seed=config.seed,
        negative_scope=config.negative_scope,
    )

    output_dir = ensure_output_path(CHECKPOINT_DIR / checkpoint_namespace / variant / (run_name or f"seed_{config.seed}"))
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "checkpoint.pth.tar"
    best_path = output_dir / "model_best.pth.tar"
    best_map, best_macro, best_epoch = float("-inf"), float("-inf"), 0
    triplet_plan_hashes = []

    for epoch in range(1, config.epochs + 1):
        train_dataset.set_epoch(epoch)
        plan_hash = _triplet_plan_hash(train_dataset)
        triplet_plan_hashes.append(plan_hash)
        loader = DataLoader(
            train_dataset, batch_size=config.micro_batch_size, shuffle=True,
            num_workers=config.num_workers, pin_memory=device.type == "cuda",
            worker_init_fn=_worker_seed,
            generator=torch.Generator().manual_seed(config.seed * 1_000_003 + epoch),
        )
        model.train()
        base_weighting.train()
        if head is not None:
            head.train()
        if classification_head is not None:
            classification_head.train()
        totals = {key: 0.0 for key in (
            "total", "triplet", "info_nce", "kd", "auxiliary", "class", "compact"
        )}
        seen = 0
        for batch_index, batch in enumerate(loader):
            (
                anchor, negative, positive, anchor_aug, negative_aug, positive_aug,
                task_ids, text0, text1, anchor_ids, negative_ids, positive_ids,
            ) = [tensor.to(device, non_blocking=True) for tensor in batch]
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
            target = negative_similarity.new_full(negative_similarity.shape, -1.0)
            triplet_loss = criterion(negative_similarity, positive_similarity, target)
            contrastive_loss = info_nce(anchor_embedding, positive_embedding)
            kd_loss = sum(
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
            base_loss = base_weighting(triplet_loss, contrastive_loss)
            auxiliary_loss = anchor_embedding.new_zeros(())
            class_loss = anchor_embedding.new_zeros(())
            compact_loss = anchor_embedding.new_zeros(())
            if head is not None:
                class_loss, compact_loss = head.loss_components(
                    torch.cat((anchor_embedding, negative_embedding, positive_embedding)),
                    torch.cat((anchor_ids, negative_ids, positive_ids)),
                    torch.cat((task_ids, task_ids, task_ids)),
                    label_smoothing=config.proto_label_smoothing,
                )
                auxiliary_loss = class_loss + config.proto_compact_weight * compact_loss
            elif classification_head is not None:
                class_loss = nn.functional.cross_entropy(
                    classification_head(torch.cat((anchor_embedding, negative_embedding, positive_embedding))),
                    torch.cat((anchor_ids, negative_ids, positive_ids)),
                    label_smoothing=config.proto_label_smoothing,
                )
                auxiliary_loss = class_loss
            total_loss = base_loss + config.classification_loss_weight * auxiliary_loss
            accumulation_steps = config.batch_size // config.micro_batch_size
            window_start = (batch_index // accumulation_steps) * accumulation_steps
            window_size = min(accumulation_steps, len(loader) - window_start)
            if batch_index % accumulation_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            (total_loss / window_size).backward()
            if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(loader):
                optimizer.step()
                model.update_teacher()

            count = anchor.shape[0]
            seen += count
            for key, value in (
                ("total", total_loss), ("triplet", triplet_loss),
                ("info_nce", contrastive_loss), ("kd", kd_loss),
                ("auxiliary", auxiliary_loss), ("class", class_loss),
                ("compact", compact_loss),
            ):
                totals[key] += float(value.detach()) * count
            if batch_index % config.log_interval == 0:
                logger.info(
                    "epoch=%d batch=%d total=%.4f tri=%.4f info=%.4f kd=%.4f aux=%.4f",
                    epoch, batch_index, float(total_loss.detach()), float(triplet_loss.detach()),
                    float(contrastive_loss.detach()), float(kd_loss.detach()),
                    float(auxiliary_loss.detach()),
                )

        validation = {"protocol": "frozen_epoch_20", "mAP": None, "macro_mAP": None}
        is_best = epoch == config.epochs
        if is_best:
            best_epoch = epoch
        payload = {
            "epoch": epoch, "variant": variant,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "weighting_state": base_weighting.state_dict(),
            "proto_state": head.state_dict() if head is not None else None,
            "classification_state": classification_head.state_dict() if classification_head is not None else None,
            "head_type": type(head).__name__ if head is not None else type(classification_head).__name__,
            "head_class_count": head_class_count,
            "manifest_hash": manifest.manifest_hash,
            "manifest_protocol": manifest.protocol,
            "class_names": list(manifest.class_names),
            "train_config": config.to_dict(),
            "training_protocol": protocol,
            "training_protocol_hash": protocol_hash,
            "triplet_plan_hash": plan_hash,
            "triplet_plan_hashes": tuple(triplet_plan_hashes),
            "initial_model_hash": initial_model_hash,
            "validation": validation,
            "best_validation_mAP": None,
            "best_validation_macro_mAP": None,
            "best_epoch": best_epoch,
            "class_to_task": manifest_class_to_task(manifest),
        }
        torch.save(payload, latest_path)
        if is_best:
            torch.save(payload, best_path)
        logger.info(
            "epoch=%d plan=%s train=%s frozen_final=%s",
            epoch, plan_hash[:12],
            json.dumps({key: value / max(1, seen) for key, value in totals.items()}),
            is_best,
        )
        scheduler.step()
    logger.info("training complete best_checkpoint=%s", best_path)
    return best_path
