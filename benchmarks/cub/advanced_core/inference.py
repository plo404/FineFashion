from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import (
    ARCHITECTURE, ARTIFACT_DIR, RESIDUAL_STRENGTH_GRID, SUPER_CATEGORIES,
    TRAINING_PROTOCOL, StatAConfig, ensure_output_path,
)
from .data import (
    InferenceDataset, Manifest, SampleRecord, TrainingFeatureDataset,
    UnlabeledRecord, build_clip_text_features,
)
from .models import LinearClassificationHead, build_embedding_model
from .retrieval_metrics import evaluate_all_vs_all, evaluate_classification
from .stata_tta import StatAResult, StatATTA


@dataclass(frozen=True)
class FeatureBatch:
    features: torch.Tensor
    logits: torch.Tensor
    sample_ids: tuple[str, ...]
    elapsed_seconds: float


@dataclass(frozen=True)
class TrainingStatistics:
    means: torch.Tensor
    covariance: torch.Tensor
    class_ids: torch.Tensor
    cache_path: Path


def checkpoint_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_or_build_text_features(device: torch.device):
    path = ensure_output_path(ARTIFACT_DIR / "clip_text_features.pt")
    prompts = tuple(item.text_name for item in SUPER_CATEGORIES)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("model_id") != "openai/clip-vit-base-patch16" or tuple(payload.get("task_prompts", ())) != prompts:
            raise ValueError("Cached task text is incompatible")
        return {int(key): tuple(value) for key, value in payload["features"].items()}
    features = build_clip_text_features(device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_id": "openai/clip-vit-base-patch16", "task_prompts": prompts, "features": features}, path)
    return features


def load_checkpoint(path: Path, manifest: Manifest, device: torch.device, variant: str):
    payload = torch.load(path, map_location="cpu", weights_only=False)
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
    protocol = payload["training_protocol"]
    if protocol.get("architecture") != ARCHITECTURE or protocol.get("name") != TRAINING_PROTOCOL:
        raise ValueError("Checkpoint architecture/protocol mismatch")
    config = payload["train_config"]
    model = build_embedding_model(config["embedding_dim"], config["ema_decay"], False)
    model.load_state_dict(payload["model_state"], strict=True)
    head = LinearClassificationHead(config["embedding_dim"], manifest.num_classes, config["temperature"])
    head.load_state_dict(payload["classification_state"], strict=True)
    return model.to(device).eval(), head.to(device).eval(), payload


def extract_features(model, head, records: Sequence[UnlabeledRecord], text_features,
                     device: torch.device, batch_size: int, num_workers: int) -> FeatureBatch:
    loader = DataLoader(
        InferenceDataset(records, text_features), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    features, logits, identifiers = [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for images, _tasks, text0, text1, sample_ids in loader:
            embedding = model(images.to(device), text0.to(device), text1.to(device), inference=True)
            features.append(embedding.cpu())
            logits.append(head(embedding).cpu())
            identifiers.extend(sample_ids)
    return FeatureBatch(torch.cat(features), torch.cat(logits), tuple(identifiers), time.perf_counter() - start)


def _extract_training(model, records: Sequence[SampleRecord], text_features, device, batch_size, num_workers):
    loader = DataLoader(
        TrainingFeatureDataset(records, text_features), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    features, targets, identifiers = [], [], []
    with torch.inference_mode():
        for images, _tasks, text0, text1, sample_ids, class_ids in loader:
            features.append(model(images.to(device), text0.to(device), text1.to(device), inference=True).cpu())
            targets.append(class_ids.long())
            identifiers.extend(sample_ids)
    return torch.cat(features), torch.cat(targets), tuple(identifiers)


def training_statistics(model, manifest: Manifest, checkpoint: Path, text_features,
                        device, batch_size, num_workers) -> TrainingStatistics:
    checkpoint_hash = checkpoint_fingerprint(checkpoint)
    path = ensure_output_path(
        ARTIFACT_DIR / "training_statistics" /
        f"{manifest.manifest_hash[:12]}_{checkpoint_hash[:12]}.pt"
    )
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("manifest_hash") != manifest.manifest_hash or payload.get("checkpoint_hash") != checkpoint_hash:
            raise ValueError("Training statistics cache identity mismatch")
        return TrainingStatistics(payload["means"], payload["covariance"], payload["class_ids"], path)
    features, targets, identifiers = _extract_training(
        model, manifest.select("train"), text_features, device, batch_size, num_workers
    )
    if set(identifiers) != {row.sample_id for row in manifest.select("train")}:
        raise RuntimeError("Training statistics did not use exactly the train split")
    means, class_covariances = [], []
    for class_id in range(manifest.num_classes):
        block = features[targets == class_id]
        if not len(block):
            raise ValueError(f"Training split lacks class {class_id}")
        mean = block.mean(0)
        means.append(mean)
        class_covariances.append((block - mean).square().mean(0))
    means = torch.stack(means)
    class_covariances = torch.stack(class_covariances)
    pooled_mean = features.mean(0)
    pooled_covariance = (features - pooled_mean).square().mean(0)
    covariance = (0.5 * class_covariances + 0.5 * pooled_covariance[None]).clamp_min(1e-4)
    payload = {
        "means": means, "covariance": covariance,
        "class_ids": torch.arange(manifest.num_classes),
        "manifest_hash": manifest.manifest_hash, "checkpoint_hash": checkpoint_hash,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return TrainingStatistics(means, covariance, payload["class_ids"], path)


def source_posteriors(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("Source temperature must be positive")
    posterior = F.softmax(logits.float() / temperature, dim=1)
    if not bool(torch.isfinite(posterior).all()):
        raise FloatingPointError("Non-finite source posterior")
    return posterior


@torch.no_grad()
def refine_features(features, source, state: StatAResult, training_means, rho: float,
                    source_max_below=0.95, neighbor_margin_at_least=0.1):
    if rho not in RESIDUAL_STRENGTH_GRID:
        raise ValueError("Unregistered residual strength")
    if rho == 0:
        return features.clone()
    neighbors = state.neighbor_posteriors.to(features.device)
    adapted = state.posteriors.to(features.device)
    top = neighbors.topk(2, dim=1).values
    gate = (
        (source.max(1).values < source_max_below)
        & neighbors.argmax(1).eq(adapted.argmax(1))
        & ((top[:, 0] - top[:, 1]) >= neighbor_margin_at_least)
    )
    delta = adapted @ state.adapted_means.to(features.device) - source @ training_means.to(features.device)
    output = features.clone()
    output[gate] = F.normalize(features[gate] + rho * delta[gate], dim=1)
    if not bool(torch.isfinite(output).all()):
        raise FloatingPointError("Non-finite StatA refined feature")
    return output


def metadata(batch: FeatureBatch, manifest: Manifest):
    by_id = manifest.by_id()
    records = [by_id[value] for value in batch.sample_ids]
    return (
        [row.class_id for row in records],
        [row.content_hash for row in records],
    )


def evaluate_outputs(batch: FeatureBatch, features: torch.Tensor, logits: torch.Tensor, manifest: Manifest) -> dict:
    targets, content_hashes = metadata(batch, manifest)
    classification = evaluate_classification(logits.numpy(), targets, manifest.class_names)
    normalized = F.normalize(features.float(), dim=1)
    scores = (normalized @ normalized.T).numpy()
    retrieval = evaluate_all_vs_all(scores, targets, batch.sample_ids, content_hashes)
    return {
        **retrieval,
        "average_macro_accuracy": classification["macro_per_class_accuracy"],
        "average_top1_accuracy": classification["top1_accuracy"],
    }


def _folds(manifest: Manifest, sample_ids: Sequence[str], count=5):
    by_id = manifest.by_id()
    grouped = {}
    for position, sample_id in enumerate(sample_ids):
        row = by_id[sample_id]
        grouped.setdefault((row.class_id, row.content_hash), []).append(position)
    folds = [[] for _ in range(count)]
    by_class = {}
    for (class_id, digest), positions in grouped.items():
        by_class.setdefault(class_id, []).append((digest, positions))
    for class_id, groups in by_class.items():
        groups.sort(key=lambda item: hashlib.sha256(f"42|fold|{class_id}|{item[0]}".encode()).hexdigest())
        for index, (_digest, positions) in enumerate(groups):
            folds[index % count].extend(positions)
    if sorted(position for fold in folds for position in fold) != list(range(len(sample_ids))):
        raise RuntimeError("Validation folds are not an exact partition")
    return tuple(tuple(sorted(fold)) for fold in folds)


def _classification_pair(logits, targets, class_count):
    prediction = logits.argmax(1).numpy()
    truth = np.asarray(targets)
    top1 = float(np.mean(prediction == truth))
    recalls = [float(np.mean(prediction[truth == c] == c)) for c in range(class_count) if np.any(truth == c)]
    return top1, float(np.mean(recalls))


def _paired_intervals(source_logits, candidate_logits, targets, repeats=2000):
    truth = np.asarray(targets)
    before = source_logits.argmax(1).numpy() == truth
    after = candidate_logits.argmax(1).numpy() == truth
    delta = after.astype(float) - before.astype(float)
    rng = np.random.default_rng(42017)
    image = np.asarray([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(repeats)])
    class_delta = np.asarray([delta[truth == c].mean() for c in np.unique(truth)])
    macro = np.asarray([class_delta[rng.integers(0, len(class_delta), len(class_delta))].mean() for _ in range(repeats)])
    return [float(x) for x in np.quantile(image, (0.025, 0.975))], [float(x) for x in np.quantile(macro, (0.025, 0.975))]


def select_stata(validation: FeatureBatch, statistics: TrainingStatistics, head,
                 manifest: Manifest, device: torch.device):
    if set(validation.sample_ids) != {row.sample_id for row in manifest.select("val")}:
        raise ValueError("StatA selection accepts only the development validation split")
    targets, _ = metadata(validation, manifest)
    target_tensor = torch.tensor(targets)
    temperature = min(
        (1.0, 1.5, 2.0, 3.0),
        key=lambda value: (float(F.cross_entropy(validation.logits / value, target_tensor)), value),
    )
    source = source_posteriors(validation.logits, temperature)
    source_metrics = evaluate_outputs(validation, validation.features, validation.logits, manifest)
    folds = _folds(manifest, validation.sample_ids)
    trials = []
    for ratio in (0.01, 0.05, 0.1):
        for prior in (0.5, 1.0):
            config = StatAConfig(anchor_ratio=ratio, lambda_y_hat=prior)
            state = StatATTA(config).adapt(
                validation.features.to(device), source.to(device), statistics.means.to(device),
                initial_covariance=statistics.covariance.to(device),
            )
            for rho in RESIDUAL_STRENGTH_GRID:
                refined = refine_features(
                    validation.features.to(device), source.to(device), state,
                    statistics.means.to(device), rho,
                ).cpu()
                with torch.inference_mode():
                    logits = head(refined.to(device)).cpu()
                metrics = evaluate_outputs(validation, refined, logits, manifest)
                fold_passes = 0
                for positions in folds:
                    index = torch.tensor(positions)
                    before = _classification_pair(validation.logits[index], target_tensor[index], manifest.num_classes)
                    after = _classification_pair(logits[index], target_tensor[index], manifest.num_classes)
                    fold_passes += int(after[0] >= before[0] - 1e-12 and after[1] >= before[1] - 0.002 - 1e-12)
                image_ci, class_ci = _paired_intervals(validation.logits, logits, targets)
                delta_top1 = metrics["average_top1_accuracy"] - source_metrics["average_top1_accuracy"]
                delta_macro = metrics["average_macro_accuracy"] - source_metrics["average_macro_accuracy"]
                delta_map = metrics["mAP"] - source_metrics["mAP"]
                passed = rho == 0 or (
                    delta_top1 > 0 and delta_macro >= -0.002 - 1e-12
                    and delta_map >= -0.002 - 1e-12 and fold_passes >= 4
                    and (image_ci[0] > 0 or class_ci[0] > 0)
                )
                trials.append({
                    "config": config.to_dict(), "rho": rho, "source_temperature": temperature,
                    "metrics": metrics, "delta_top1": delta_top1, "delta_macro": delta_macro,
                    "delta_mAP": delta_map, "fold_passes": fold_passes,
                    "image_top1_ci95": image_ci, "class_macro_ci95": class_ci, "passed": passed,
                })
    eligible = [row for row in trials if row["passed"]]
    winner = max(eligible, key=lambda row: (
        row["metrics"]["average_top1_accuracy"], row["metrics"]["average_macro_accuracy"],
        row["metrics"]["mAP"], -row["rho"], row["config"]["anchor_ratio"],
    ))
    return StatAConfig(**winner["config"]), float(winner["rho"]), float(temperature), trials


def apply_stata(batch: FeatureBatch, statistics: TrainingStatistics, head, config: StatAConfig,
                rho: float, source_temperature: float, device: torch.device):
    source = source_posteriors(batch.logits, source_temperature)
    state = StatATTA(config).adapt(
        batch.features.to(device), source.to(device), statistics.means.to(device),
        initial_covariance=statistics.covariance.to(device),
    )
    refined = refine_features(
        batch.features.to(device), source.to(device), state, statistics.means.to(device), rho
    ).cpu()
    with torch.inference_mode():
        logits = head(refined.to(device)).cpu()
    return refined, logits, state


def save_json_atomic(path: Path, payload: dict) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    return output
