from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import (
    ARCHITECTURE, ARTIFACT_DIR, RESIDUAL_STRENGTH_GRID, TASKS, TRAINING_PROTOCOL,
    StatAConfig, config_hash, ensure_output_path,
)
from .data import (
    ImageInferenceDataset, ImageRecord, Manifest, TrainingImageDataset,
    UnlabeledImageRecord, build_clip_text_features, task_prompt_pairs,
)
from .metrics import (
    build_retrieval_scores, evaluate_classification, evaluate_retrieval_scores,
    merge_metrics,
)
from .models import ASENetV2Advanced, TaskMaskedLinearHead, build_embedding_model
from .stata_tta import StatAResult, StatATTA


TaskEnsemble = dict[int, tuple[ASENetV2Advanced, nn.Module]]


def class_to_task_tensor() -> torch.Tensor:
    output = torch.full((26,), -1, dtype=torch.long)
    for task in TASKS:
        output[task.start:task.stop] = task.index
    return output


@dataclass(frozen=True)
class FeatureBatch:
    features: torch.Tensor
    logits: torch.Tensor
    sample_ids: Tuple[str, ...]
    image_ids: Tuple[str, ...]
    content_hashes: Tuple[str, ...]
    task_ids: Tuple[int, ...]
    elapsed_seconds: float


@dataclass(frozen=True)
class TrainingFeatureBatch:
    features: torch.Tensor
    targets: torch.Tensor
    task_ids: torch.Tensor
    sample_ids: Tuple[str, ...]


def checkpoint_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_or_build_text_features(device: torch.device):
    cache = ensure_output_path(ARTIFACT_DIR / "clip_text_features.pt")
    cache.parent.mkdir(parents=True, exist_ok=True)
    prompts = task_prompt_pairs()
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        if (
            payload.get("model_id") == "openai/clip-vit-base-patch16"
            and tuple(tuple(item) for item in payload.get("prompts", ())) == prompts
        ):
            return {int(key): tuple(value) for key, value in payload["features"].items()}
    features = build_clip_text_features(device)
    temporary = cache.with_name(cache.name + f".{os.getpid()}.tmp")
    torch.save({
        "model_id": "openai/clip-vit-base-patch16",
        "prompts": prompts,
        "features": features,
    }, temporary)
    os.replace(temporary, cache)
    return features


def _head_for_payload(payload: dict, task_index: int, mapping: torch.Tensor) -> nn.Module:
    config = payload["train_config"]
    head_type = payload["task_head_types"][str(task_index)]
    if payload["variant"] in ("baseline", "proto_cam") and head_type == "TaskMaskedLinearHead":
        return TaskMaskedLinearHead(config["embedding_dim"], 26, mapping, config["temperature"])
    raise ValueError(f"Checkpoint head mismatch for task {task_index}")


def load_checkpoint(checkpoint: Path, manifest: Manifest, device: torch.device):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("manifest_hash") != manifest.manifest_hash or payload.get("manifest_protocol") != manifest.protocol:
        raise ValueError("Checkpoint was trained with another manifest")
    protocol = payload.get("training_protocol", {})
    if protocol.get("name") not in (TRAINING_PROTOCOL, "deepfashion_proto_baseline_finetune_v1") or protocol.get("architecture") != ARCHITECTURE:
        raise ValueError("Legacy or incompatible checkpoint")
    if payload.get("training_protocol_hash") != config_hash(protocol):
        raise ValueError("Checkpoint configuration hash mismatch")
    if protocol.get("config") != payload.get("train_config") or protocol.get("variant") != payload.get("variant"):
        raise ValueError("Checkpoint configuration/variant mismatch")
    from .train_engine import text_feature_fingerprint, validate_final_epoch
    if payload.get("task_text_features_sha256") != text_feature_fingerprint(load_or_build_text_features(device)):
        raise ValueError("Checkpoint task-text initialization differs from the current cache")
    if not validate_final_epoch(payload) or payload.get("ensemble_size") != len(TASKS):
        raise ValueError("Formal evaluation requires a completed 20-epoch, fixed-epoch-20 six-task ensemble")
    if payload.get("training_incomplete"):
        raise ValueError("Cannot evaluate an unfinished fine-tuning ensemble")
    if set(payload.get("task_model_states", {})) != {str(i) for i in range(len(TASKS))}:
        raise ValueError("Checkpoint does not contain all six task models")
    if payload["variant"] == "proto_cam" and set(payload.get("task_auxiliary_states", {})) != {str(i) for i in range(6)}:
        raise ValueError("Proto ensemble lacks trained auxiliary prototypes")
    config = payload["train_config"]
    mapping = class_to_task_tensor()
    ensemble: TaskEnsemble = {}
    for task in TASKS:
        model = build_embedding_model(config["embedding_dim"], config["ema_decay"], pretrained=False)
        model.load_state_dict(payload["task_model_states"][str(task.index)], strict=True)
        head = _head_for_payload(payload, task.index, mapping)
        head.load_state_dict(payload["task_head_states"][str(task.index)], strict=True)
        ensemble[task.index] = (model.to(device).eval(), head.to(device).eval())
    return ensemble, payload


def extract_features(
    ensemble: TaskEnsemble,
    records: Sequence[UnlabeledImageRecord],
    text_features: Mapping[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> FeatureBatch:
    """Extract each task with its independent model from label-free records."""
    if set(ensemble) != {task.index for task in TASKS}:
        raise ValueError("A complete six-task ensemble is required")
    loader = DataLoader(
        ImageInferenceDataset(records), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    features, logits = [], []
    sample_ids, image_ids, hashes, task_ids = [], [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for task in TASKS:
            model, head = ensemble[task.index]
            model.eval(); head.eval()
            text0, text1 = text_features[task.index]
            for images, batch_image_ids, batch_hashes in loader:
                images = images.to(device, non_blocking=True)
                count = images.shape[0]
                batch_text0 = text0.to(device).unsqueeze(0).expand(count, -1)
                batch_text1 = text1.to(device).unsqueeze(0).expand(count, -1)
                embedding = model(
                    images, batch_text0, batch_text1, inference=True
                )
                tasks = torch.full((count,), task.index, dtype=torch.long, device=device)
                features.append(embedding.cpu())
                logits.append(head(embedding, tasks).cpu())
                image_ids.extend(batch_image_ids)
                hashes.extend(batch_hashes)
                task_ids.extend([task.index] * count)
                sample_ids.extend(f"{item}::task_{task.index}" for item in batch_image_ids)
    return FeatureBatch(
        torch.cat(features), torch.cat(logits), tuple(sample_ids), tuple(image_ids),
        tuple(hashes), tuple(task_ids), time.perf_counter() - start,
    )


def extract_training_features(
    ensemble: TaskEnsemble,
    records: Sequence[ImageRecord],
    text_features,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> TrainingFeatureBatch:
    if any(row.split != "train" for row in records):
        raise ValueError("Anchor statistics may only use train records")
    loader = DataLoader(
        TrainingImageDataset(records), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    features, targets, tasks, sample_ids = [], [], [], []
    with torch.inference_mode():
        for task in TASKS:
            model, _head = ensemble[task.index]
            model.eval()
            text0, text1 = text_features[task.index]
            for images, image_ids, _hashes, batch_targets in loader:
                count = images.shape[0]
                batch_text0 = text0.to(device).unsqueeze(0).expand(count, -1)
                batch_text1 = text1.to(device).unsqueeze(0).expand(count, -1)
                features.append(model(
                    images.to(device, non_blocking=True), batch_text0, batch_text1,
                    inference=True,
                ).cpu())
                targets.append(batch_targets[:, task.index].long())
                tasks.append(torch.full((count,), task.index, dtype=torch.long))
                sample_ids.extend(f"{item}::task_{task.index}" for item in image_ids)
    return TrainingFeatureBatch(
        torch.cat(features), torch.cat(targets), torch.cat(tasks), tuple(sample_ids)
    )


def build_training_anchors(batch: TrainingFeatureBatch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    anchors, covariances = [], []
    within = {}
    mapping = class_to_task_tensor()
    for task in TASKS:
        rows = batch.task_ids == task.index
        residuals = batch.features[rows].clone()
        values = batch.targets[rows]
        for value in range(task.start, task.stop):
            selected = values == value
            if not bool(selected.any()):
                raise ValueError(f"Missing training value {value}")
            residuals[selected] -= batch.features[rows][selected].mean(0)
        within[task.index] = residuals.square().mean(0)
    for class_id in range(26):
        mask = batch.targets == class_id
        if not bool(mask.any()):
            raise ValueError(f"Training split has no sample for class {class_id}")
        mean = batch.features[mask].mean(dim=0)
        anchors.append(mean)
        diagonal = (batch.features[mask] - mean).square().mean(0)
        covariances.append((0.5 * diagonal + 0.5 * within[int(mapping[class_id])]).clamp_min(1e-4))
    return torch.stack(anchors), mapping, torch.stack(covariances)


def cache_training_anchors(
    ensemble: TaskEnsemble,
    manifest: Manifest,
    checkpoint: Path,
    text_features,
    config,
    device: torch.device,
    *,
    cache_dir: Path | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Path]:
    checkpoint_hash = checkpoint_fingerprint(checkpoint)
    cache = ensure_output_path(
        (cache_dir or ARTIFACT_DIR / "anchors") / f"{manifest.manifest_hash[:12]}_{checkpoint_hash[:12]}.pt"
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        if payload["manifest_hash"] != manifest.manifest_hash or payload["checkpoint_hash"] != checkpoint_hash:
            raise ValueError("Anchor cache identity mismatch")
        if payload.get("statistics_protocol") != TRAINING_PROTOCOL:
            raise ValueError("Legacy anchor statistics")
        return payload["anchors"], payload["anchor_task_ids"], payload["initial_covariance"], cache
    training = extract_training_features(
        ensemble, manifest.images("train"), text_features, device,
        config.batch_size, config.num_workers,
    )
    anchors, anchor_tasks, covariance = build_training_anchors(training)
    temporary = cache.with_name(cache.name + f".{os.getpid()}.tmp")
    torch.save({
        "anchors": anchors, "anchor_task_ids": anchor_tasks,
        "manifest_hash": manifest.manifest_hash, "checkpoint_hash": checkpoint_hash,
        "initial_covariance": covariance, "statistics_protocol": TRAINING_PROTOCOL,
    }, temporary)
    os.replace(temporary, cache)
    return anchors, anchor_tasks, covariance, cache


def targets_for_batch(batch: FeatureBatch, manifest: Manifest) -> list[int]:
    image_map = {row.sample_id: row for row in manifest.records}
    return [
        image_map[image_id].targets[task_id]
        for image_id, task_id in zip(batch.image_ids, batch.task_ids)
    ]


def build_score_matrices(batch: FeatureBatch, features: torch.Tensor):
    return build_retrieval_scores(features.numpy(), batch.task_ids)


def evaluate_frozen_outputs(batch: FeatureBatch, logits: torch.Tensor, score_matrices, manifest: Manifest) -> dict:
    targets = targets_for_batch(batch, manifest)
    classification = evaluate_classification(logits.numpy(), targets, batch.task_ids)
    retrieval = evaluate_retrieval_scores(
        score_matrices, targets, batch.sample_ids, batch.content_hashes
    )
    return merge_metrics(classification, retrieval)


def source_posteriors(logits: torch.Tensor, task_ids=None, temperatures=None) -> torch.Tensor:
    scaled = logits.float()
    if temperatures is not None:
        if len(temperatures) != len(TASKS) or any(t <= 0 for t in temperatures):
            raise ValueError("Six strictly positive calibration temperatures required")
        tasks = torch.as_tensor(task_ids, dtype=torch.long, device=logits.device)
        scaled = scaled / scaled.new_tensor(temperatures)[tasks, None]
    posterior = F.softmax(scaled, dim=1)
    if not bool(torch.isfinite(posterior).all()):
        raise FloatingPointError("Source classifier produced non-finite posteriors")
    return posterior


def run_stata(
    batch: FeatureBatch,
    anchors: torch.Tensor,
    anchor_task_ids: torch.Tensor,
    config: StatAConfig,
    device: torch.device,
    initial_covariance: torch.Tensor,
    temperatures=None,
) -> StatAResult:
    return StatATTA(config).adapt(
        batch.features.to(device), source_posteriors(batch.logits, batch.task_ids, temperatures).to(device),
        anchors.to(device),
        torch.tensor(batch.task_ids, dtype=torch.long, device=device),
        anchor_task_ids.to(device),
        initial_covariance=initial_covariance.to(device),
    )


@torch.no_grad()
def refine_statistical_features(
    features: torch.Tensor,
    source: torch.Tensor,
    state: StatAResult,
    training_means: torch.Tensor,
    task_ids: Sequence[int],
    task_strengths: Sequence[float],
    *,
    strength_grid: Sequence[float] = RESIDUAL_STRENGTH_GRID,
    source_max_below: float = 0.95,
    neighbor_margin_at_least: float = 0.1,
) -> torch.Tensor:
    """Label-free statistical drift, not posterior retrieval or center attraction."""
    if len(task_strengths) != len(TASKS) or any(v not in strength_grid for v in task_strengths):
        raise ValueError("Invalid frozen residual strengths")
    if any(not 0 <= v <= 0.2 for v in task_strengths):
        raise ValueError("Residual strength must be between zero and 0.2")
    if not 0 < source_max_below <= 1 or not 0 <= neighbor_margin_at_least <= 1:
        raise ValueError("Invalid confidence gate")
    tasks = torch.as_tensor(task_ids, device=features.device, dtype=torch.long)
    if tasks.shape != (len(features),) or bool(((tasks < 0) | (tasks >= len(TASKS))).any()):
        raise ValueError("Invalid known task IDs")
    strengths = features.new_tensor(task_strengths)[tasks]
    if not bool((strengths > 0).any()):
        return features.clone()  # No normalize: exact identity, including rounding.
    source = source.to(features.device)
    adapted = state.posteriors.to(features.device)
    neighbors = state.neighbor_posteriors.to(features.device)
    means = state.adapted_means.to(features.device)
    training_means = training_means.to(features.device)
    if source.shape != adapted.shape or neighbors.shape != source.shape or len(source) != len(features):
        raise ValueError("Posterior or feature shapes differ")
    if means.shape != training_means.shape or means.shape != (source.shape[1], features.shape[1]):
        raise ValueError("Mean and feature dimensions differ")
    top = neighbors.topk(min(2, neighbors.shape[1]), dim=1).values
    gap = top[:, 0] if top.shape[1] == 1 else top[:, 0] - top[:, 1]
    gate = (source.max(1).values < source_max_below) & neighbors.argmax(1).eq(adapted.argmax(1)) & (gap >= neighbor_margin_at_least)
    active = gate & (strengths > 0)
    delta = adapted @ means - source @ training_means
    if not bool(torch.isfinite(delta).all()):
        raise FloatingPointError("Non-finite statistical drift")
    output = features.clone()
    output[active] = F.normalize(features[active] + strengths[active, None] * delta[active], dim=1)
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError("Non-finite refined features")
    return output


@torch.no_grad()
def logits_for_features(ensemble: TaskEnsemble, batch: FeatureBatch, features: torch.Tensor) -> torch.Tensor:
    """Use only the frozen source heads; unmodified rows retain exact logits."""
    if features.shape != batch.features.shape:
        raise ValueError("Refined feature shape mismatch")
    output = batch.logits.clone()
    changed = features.ne(batch.features).any(1)
    tasks = torch.as_tensor(batch.task_ids)
    for task in TASKS:
        positions = torch.where((tasks == task.index) & changed)[0]
        if not len(positions):
            continue
        head = ensemble[task.index][1]
        device = next(head.parameters()).device
        for indices in positions.split(256):
            known = torch.full((len(indices),), task.index, device=device, dtype=torch.long)
            output[indices] = head(features[indices].to(device), known).cpu()
    return output


def _task_accuracy(
    posterior: torch.Tensor,
    targets: Sequence[int],
    task_ids: Sequence[int],
    task_index: int,
    *,
    allow_missing_classes: bool = False,
) -> tuple[float, float]:
    target_tensor = torch.as_tensor(targets, dtype=torch.long)
    task_tensor = torch.as_tensor(task_ids, dtype=torch.long)
    positions = torch.where(task_tensor == task_index)[0]
    if not positions.numel():
        raise ValueError(f"No samples for validation task {task_index}")
    predictions = posterior[positions].argmax(dim=1).cpu()
    truth = target_tensor[positions]
    task = TASKS[task_index]
    top1 = float((predictions == truth).float().mean())
    recalls = []
    for class_id in range(task.start, task.stop):
        class_mask = truth == class_id
        if not bool(class_mask.any()):
            if allow_missing_classes:
                continue
            raise ValueError(f"Validation has no sample for {task.key} class {class_id}")
        recalls.append(float((predictions[class_mask] == class_id).float().mean()))
    return float(sum(recalls) / len(recalls)), top1


def _validation_fold_positions(validation: FeatureBatch, targets: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Task/class-stratified content groups; every feature occurs in one fold."""
    folds: list[list[int]] = [[] for _ in range(5)]
    targets_tensor = torch.as_tensor(targets, dtype=torch.long)
    tasks_tensor = torch.as_tensor(validation.task_ids, dtype=torch.long)
    for task in TASKS:
        task_positions = torch.where(tasks_tensor == task.index)[0].tolist()
        content_groups: dict[str, list[int]] = {}
        for position in task_positions:
            content_groups.setdefault(validation.content_hashes[position], []).append(position)
        stratified_groups: dict[int, list[tuple[str, list[int]]]] = {}
        for content_hash, group_positions in content_groups.items():
            # Conflicting duplicate labels remain inseparable; the smallest
            # class id is used only as their deterministic stratification key.
            stratification_class = min(int(targets_tensor[p]) for p in group_positions)
            stratified_groups.setdefault(stratification_class, []).append(
                (content_hash, group_positions)
            )
        for class_id in range(task.start, task.stop):
            ordered = sorted(
                stratified_groups.get(class_id, []),
                key=lambda item: hashlib.sha256(
                    f"42|{task.index}|{class_id}|{item[0]}".encode()
                ).hexdigest(),
            )
            for index, (_content_hash, group_positions) in enumerate(ordered):
                folds[index % 5].extend(group_positions)
    flattened = sorted(position for fold in folds for position in fold)
    if flattened != list(range(len(validation.task_ids))):
        raise RuntimeError("Validation folds are not an exact partition")
    return tuple(tuple(sorted(fold)) for fold in folds)


def slice_positions(batch: FeatureBatch, positions: Sequence[int]) -> FeatureBatch:
    indices = list(positions)
    tensor_positions = torch.tensor(indices, dtype=torch.long)
    return FeatureBatch(
        batch.features[tensor_positions], batch.logits[tensor_positions],
        tuple(batch.sample_ids[i] for i in indices),
        tuple(batch.image_ids[i] for i in indices),
        tuple(batch.content_hashes[i] for i in indices),
        tuple(batch.task_ids[i] for i in indices), 0.0,
    )


def choose_pareto_strength(candidates: Sequence[dict], *, minimum_gain: float = 0.001) -> float:
    eligible = [
        row for row in candidates
        if row["strength"] > 0.0
        and row.get("nonregression_folds", 0) >= 4
        and row["delta_macro_accuracy"] >= minimum_gain
        and row["delta_top1_accuracy"] >= -0.002 - 1e-10
        and (row.get("delta_mAP") if row.get("delta_mAP") is not None else float("-inf")) >= -0.002 - 1e-10
        and row.get("bootstrap_macro_ci95", [0.0, 0.0])[0] > 0.0
    ]
    if not eligible:
        return 0.0
    best = max(eligible, key=lambda row: (
        row["delta_macro_accuracy"], row["delta_top1_accuracy"], row["delta_mAP"], -row["strength"]))
    return float(best["strength"])


def paired_content_macro_bootstrap(source_predictions, candidate_predictions,
                                  targets, content_hashes, task_index, *, repeats=2000):
    """Paired, class-stratified content-cluster bootstrap on validation only.

    Conflicting-label content groups stay inseparable. Resample groups within
    their deterministic strata; an absent rare value conservatively contributes
    zero gain, rather than being dropped from the macro denominator.
    """
    import numpy as np
    before = np.asarray(source_predictions, dtype=np.int64)
    after = np.asarray(candidate_predictions, dtype=np.int64)
    truth = np.asarray(targets, dtype=np.int64)
    task = TASKS[task_index]
    if before.shape != truth.shape or after.shape != truth.shape or len(content_hashes) != len(truth):
        raise ValueError("Invalid paired bootstrap inputs")
    if not len(truth) or np.any((truth < task.start) | (truth >= task.stop)):
        raise ValueError("Bootstrap truth must belong to its validation task")
    changes = (after == truth).astype(float) - (before == truth).astype(float)
    if not changes.any():
        return [0.0, 0.0]
    groups = {}
    for i, content_hash in enumerate(content_hashes):
        groups.setdefault(content_hash, []).append(i)
    width = task.stop - task.start
    gain, count = np.zeros((repeats, width)), np.zeros((repeats, width))
    rng = np.random.default_rng(42017 + task_index)
    strata = {}
    for key, indices in sorted(groups.items()):
        strata.setdefault(int(truth[indices].min()), []).append(indices)
    for group_list in strata.values():
        group_gain, group_count = [], []
        for indices in group_list:
            group_gain.append(np.bincount(truth[indices] - task.start, weights=changes[indices], minlength=width))
            group_count.append(np.bincount(truth[indices] - task.start, minlength=width))
        group_gain, group_count = np.asarray(group_gain), np.asarray(group_count)
        # Multinomial multiplicities retain exact cluster resampling semantics
        # without allocating repeats x samples x classes tensors.
        multiplicities = rng.multinomial(len(group_list), np.full(len(group_list), 1 / len(group_list)), size=repeats)
        gain += multiplicities @ group_gain
        count += multiplicities @ group_count
    deltas = np.divide(gain, count, out=np.zeros_like(gain), where=count > 0).mean(1)
    return [float(value) for value in np.quantile(deltas, [0.025, 0.975])]


def select_feature_residual(
    validation: FeatureBatch,
    anchors: torch.Tensor,
    anchor_task_ids: torch.Tensor,
    manifest: Manifest,
    device: torch.device,
    initial_covariance: torch.Tensor,
    ensemble: TaskEnsemble,
) -> Tuple[StatAConfig, tuple[float, ...], tuple[float, ...], list]:
    if not set(validation.image_ids).issubset({row.sample_id for row in manifest.images("val")}):
        raise ValueError("Parameter selection accepts official validation only")
    # All source features/logits exist before validation truth is materialized.
    targets = targets_for_batch(validation, manifest)
    folds = _validation_fold_positions(validation, targets)
    target_tensor = torch.tensor(targets)
    tasks_tensor = torch.tensor(validation.task_ids)
    temperatures = tuple(min(
        (1.0, 1.5, 2.0, 3.0),
        key=lambda temperature: (float(F.cross_entropy(
            validation.logits[tasks_tensor == task.index] / temperature,
            target_tensor[tasks_tensor == task.index])), temperature),
    ) for task in TASKS)
    source = source_posteriors(validation.logits, validation.task_ids, temperatures)
    baselines = [_task_accuracy(source, targets, validation.task_ids, task.index) for task in TASKS]
    from .metrics import _retrieval_one_task
    def task_map(vectors, positions):
        task_index = validation.task_ids[int(positions[0])]
        # Match the public evaluator's float32 NumPy normalization/cosine
        # exactly, including tie ordering, rather than a second implementation.
        scores = build_retrieval_scores(vectors.numpy(), [task_index] * len(vectors))[task_index][0]
        return _retrieval_one_task(
            scores, target_tensor[positions].numpy(),
            [validation.sample_ids[i] for i in positions.tolist()],
            [validation.content_hashes[i] for i in positions.tolist()],
        )["mAP"]
    positions_by_task = [torch.where(tasks_tensor == task.index)[0] for task in TASKS]
    baseline_maps = [task_map(validation.features[p], p) for p in positions_by_task]
    trial_configs = []
    for ratio in (0.01, 0.05, 0.1):
        for prior_weight in (0.5, 1.0):
            config = replace(StatAConfig(), anchor_ratio=ratio, lambda_y_hat=prior_weight)
            # Exactly one full-validation adaptation per structure, never per fold.
            state = run_stata(validation, anchors, anchor_task_ids, config, device, initial_covariance, temperatures)
            selected, task_rows = [], []
            for task in TASKS:
                base_macro, base_top1 = baselines[task.index]
                task_positions = positions_by_task[task.index]
                task_batch = slice_positions(validation, task_positions.tolist())
                task_source = source[task_positions]
                task_state = StatAResult(state.posteriors[task_positions.to(state.posteriors.device)],
                    state.adapted_means, state.covariance,
                    state.neighbor_posteriors[task_positions.to(state.neighbor_posteriors.device)])
                rows = []
                for strength in RESIDUAL_STRENGTH_GRID:
                    strengths = [0.0] * len(TASKS)
                    strengths[task.index] = strength
                    refined = refine_statistical_features(task_batch.features, task_source, task_state,
                                                         anchors, task_batch.task_ids, strengths)
                    candidate = source.clone()
                    candidate[task_positions] = source_posteriors(
                        logits_for_features(ensemble, task_batch, refined), task_batch.task_ids, temperatures)
                    macro, top1 = _task_accuracy(candidate, targets, validation.task_ids, task.index)
                    deltas = []
                    for positions in folds:
                        indices = torch.tensor(positions)
                        fold_tasks = tasks_tensor[indices]
                        before = _task_accuracy(source[indices], target_tensor[indices], fold_tasks,
                                                task.index, allow_missing_classes=True)
                        after = _task_accuracy(candidate[indices], target_tensor[indices], fold_tasks,
                                               task.index, allow_missing_classes=True)
                        deltas.append((after[0] - before[0], after[1] - before[1]))
                    row = {
                        "task": task.key, "strength": strength,
                        "macro_accuracy": macro, "top1_accuracy": top1,
                        "delta_macro_accuracy": macro - base_macro,
                        "delta_top1_accuracy": top1 - base_top1,
                        "nonregression_folds": sum(a >= -1e-10 and b >= -0.002 - 1e-10 for a, b in deltas),
                        "fold_deltas": deltas,
                        "bootstrap_macro_ci95": [0.0, 0.0],
                        "mAP": baseline_maps[task.index] if strength == 0 else None,
                        "delta_mAP": 0.0 if strength == 0 else None,
                    }
                    if (strength > 0 and row["delta_macro_accuracy"] >= .001
                            and row["delta_top1_accuracy"] >= -.002 - 1e-10 and row["nonregression_folds"] >= 4):
                        row["bootstrap_macro_ci95"] = paired_content_macro_bootstrap(
                            task_source.argmax(1).numpy(), candidate[task_positions].argmax(1).numpy(),
                            target_tensor[task_positions].numpy(), task_batch.content_hashes, task.index)
                        if row["bootstrap_macro_ci95"][0] > 0:
                            row["mAP"] = task_map(refined, task_positions)
                            row["delta_mAP"] = row["mAP"] - baseline_maps[task.index]
                    rows.append(row)
                strength = choose_pareto_strength(rows)
                selected.append(strength)
                task_rows.append(rows)
            chosen = [next(row for row in rows if row["strength"] == strength)
                      for rows, strength in zip(task_rows, selected)]
            trial_configs.append({
                "config": config.to_dict(), "task_strengths": selected,
                "average_delta_macro": sum(row["delta_macro_accuracy"] for row in chosen) / 6,
                "average_delta_top1": sum(row["delta_top1_accuracy"] for row in chosen) / 6,
                "average_delta_mAP": sum(row["delta_mAP"] for row in chosen) / 6,
                "tasks": task_rows,
            })
            del state
    winner = max(trial_configs, key=lambda row: (
        row["average_delta_macro"], row["average_delta_top1"], row["average_delta_mAP"],
        -sum(row["task_strengths"]), row["config"]["anchor_ratio"], row["config"]["lambda_y_hat"],
    ))
    return StatAConfig(**winner["config"]), tuple(winner["task_strengths"]), temperatures, trial_configs


def slice_batch(batch: FeatureBatch, allowed_image_ids: set[str]) -> FeatureBatch:
    return slice_positions(
        batch,
        [index for index, image_id in enumerate(batch.image_ids) if image_id in allowed_image_ids],
    )


def tensor_sha256(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_json_atomic(path: Path, payload: dict) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    descriptor = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return output
