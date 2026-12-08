from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import ARTIFACT_DIR, REFINEMENT_GRID, SUPER_CATEGORIES, StatAConfig, ensure_output_path
from .data import (
    InferenceDataset,
    Manifest,
    SampleRecord,
    TrainingFeatureDataset,
    UnlabeledRecord,
    build_clip_text_features,
)
from .models import (
    ASENetV2Advanced, LinearClassificationHead,
    build_embedding_model,
)
from .proto_cam import ProtoCAMHead
from .retrieval_metrics import classification_top1, evaluate_with_supercategories
from .stata_tta import StatAResult, StatATTA


LAYER3_ARCHITECTURE = "resnet50_layer3_1024x28x28_asa_aca_128"


@dataclass(frozen=True)
class FeatureBatch:
    features: torch.Tensor
    sample_ids: Tuple[str, ...]
    supercat_ids: Tuple[int, ...]
    elapsed_seconds: float
    logits: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class TrainingFeatureBatch:
    features: torch.Tensor
    sample_ids: Tuple[str, ...]
    class_indices: torch.Tensor
    supercat_ids: Tuple[int, ...]
    elapsed_seconds: float


def checkpoint_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_or_build_text_features(device: torch.device) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    cache_path = ensure_output_path(ARTIFACT_DIR / "clip_text_features.pt")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prompts = tuple(value.text_name for value in SUPER_CATEGORIES)
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if payload.get("model_id") != "openai/clip-vit-base-patch16" or tuple(payload.get("task_prompts", ())) != prompts:
            raise ValueError("Cached CLIP task features belong to a different dataset protocol")
        return {int(key): tuple(value) for key, value in payload["features"].items()}
    features = build_clip_text_features(device)
    torch.save({"model_id": "openai/clip-vit-base-patch16", "task_prompts": prompts,
                "features": features}, cache_path)
    return features


def extract_features(
    model: ASENetV2Advanced,
    records: Sequence[UnlabeledRecord],
    text_features: Mapping[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    proto_head: Optional[ProtoCAMHead] = None,
) -> FeatureBatch:
    loader = DataLoader(
        InferenceDataset(records, text_features),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    if proto_head is not None:
        proto_head.eval()
    output_features, output_logits = [], []
    sample_ids, supercat_ids = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for images, supercats, text0, text1, identifiers in loader:
            embeddings = model(
                images.to(device, non_blocking=True),
                text0.to(device, non_blocking=True),
                text1.to(device, non_blocking=True),
                inference=True,
            )
            output_features.append(embeddings.cpu())
            if proto_head is not None:
                if isinstance(proto_head, ProtoCAMHead):
                    logits = proto_head(embeddings, supercats.to(device, non_blocking=True))
                else:
                    logits = proto_head(embeddings)
                output_logits.append(logits.cpu())
            sample_ids.extend(identifiers)
            supercat_ids.extend(int(value) for value in supercats)
    return FeatureBatch(
        features=torch.cat(output_features),
        sample_ids=tuple(sample_ids),
        supercat_ids=tuple(supercat_ids),
        elapsed_seconds=time.perf_counter() - start,
        logits=torch.cat(output_logits) if output_logits else None,
    )


def extract_training_features(
    model: ASENetV2Advanced,
    records: Sequence[SampleRecord],
    text_features: Mapping[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> TrainingFeatureBatch:
    if not records or any(record.split != "train" for record in records):
        raise ValueError("Training anchors may only be extracted from train records")
    loader = DataLoader(
        TrainingFeatureDataset(records, text_features),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    features, identifiers, indices, supercats = [], [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for images, batch_supercats, text0, text1, batch_ids, batch_indices in loader:
            embeddings = model(
                images.to(device, non_blocking=True),
                text0.to(device, non_blocking=True),
                text1.to(device, non_blocking=True),
                inference=True,
            )
            features.append(embeddings.cpu())
            identifiers.extend(batch_ids)
            indices.append(batch_indices.long())
            supercats.extend(int(value) for value in batch_supercats)
    return TrainingFeatureBatch(
        features=torch.cat(features),
        sample_ids=tuple(identifiers),
        class_indices=torch.cat(indices),
        supercat_ids=tuple(supercats),
        elapsed_seconds=time.perf_counter() - start,
    )


def build_training_anchors(
    batch: TrainingFeatureBatch, class_ids: Sequence[int]
) -> torch.Tensor:
    anchors = []
    for class_id in class_ids:
        mask = batch.class_indices == class_id
        if not bool(mask.any()):
            raise ValueError(f"Training split has no samples for class {class_id}")
        anchors.append(batch.features[mask].mean(dim=0))
    return F.normalize(torch.stack(anchors), dim=1)


def manifest_class_to_task(manifest: Manifest) -> torch.Tensor:
    mapping = torch.full((manifest.num_classes,), -1, dtype=torch.long)
    for row in manifest.records:
        existing = int(mapping[row.class_id])
        if existing not in (-1, row.supercat_id):
            raise ValueError(f"Class {row.class_id} appears in multiple known tasks")
        mapping[row.class_id] = row.supercat_id
    if bool((mapping < 0).any()):
        raise ValueError("Manifest contains a class without a known task")
    return mapping


def anchor_class_to_task(manifest: Manifest, class_ids: Sequence[int]) -> torch.Tensor:
    return manifest_class_to_task(manifest)[torch.as_tensor(tuple(class_ids), dtype=torch.long)]


def cache_training_anchors(
    batch: TrainingFeatureBatch, manifest: Manifest, checkpoint_path: Path
) -> Tuple[torch.Tensor, torch.Tensor, Path]:
    checkpoint_hash = checkpoint_fingerprint(checkpoint_path)
    path = ensure_output_path(
        ARTIFACT_DIR
        / "anchors"
        / f"train_{manifest.manifest_hash[:12]}_{checkpoint_hash[:12]}.pt"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload["manifest_hash"] != manifest.manifest_hash
            or payload["checkpoint_hash"] != checkpoint_hash
        ):
            raise ValueError("Anchor cache identity mismatch")
        return payload["anchors"], payload["class_ids"].long(), path
    class_ids = torch.tensor(manifest.training_class_ids, dtype=torch.long)
    anchors = build_training_anchors(batch, class_ids.tolist())
    torch.save(
        {
            "anchors": anchors,
            "class_ids": class_ids,
            "manifest_hash": manifest.manifest_hash,
            "checkpoint_hash": checkpoint_hash,
        },
        path,
    )
    return anchors, class_ids, path


def load_checkpoint(
    checkpoint_path: Path,
    manifest: Manifest,
    device: torch.device,
    *,
    with_proto: bool = False,
    with_head: bool = False,
) -> Tuple[ASENetV2Advanced, Optional[ProtoCAMHead], dict]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("manifest_hash") != manifest.manifest_hash:
        raise ValueError("Checkpoint was trained with a different split manifest")
    if payload.get("manifest_protocol") != manifest.protocol:
        raise ValueError("Checkpoint and manifest protocols differ")
    protocol = payload.get("training_protocol", {})
    if protocol.get("architecture") != LAYER3_ARCHITECTURE:
        raise ValueError("Checkpoint is not the reproduced layer3 MCL-FIR architecture")
    config = payload["train_config"]
    model = build_embedding_model(config["embedding_dim"], config["ema_decay"], pretrained=False)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device).eval()
    proto_head = None
    if with_proto or with_head:
        head_type = payload.get("head_type")
        config = payload["train_config"]
        if head_type == "LinearClassificationHead":
            proto_head = LinearClassificationHead(config["embedding_dim"], payload["head_class_count"])
            proto_head.load_state_dict(payload["classification_state"], strict=True)
        elif head_type != "ProtoCAMHead":
            raise ValueError(f"Checkpoint has unsupported classification head: {head_type}")
    if (with_proto or with_head) and payload.get("head_type") == "ProtoCAMHead":
        if payload.get("variant") != "proto_cam" or not payload.get("proto_state"):
            raise ValueError("Checkpoint has no Proto-CAM state")
        proto_head = ProtoCAMHead(
            config["embedding_dim"],
            manifest.num_classes,
            config["temperature"],
            manifest_class_to_task(manifest),
            torch.tensor(manifest.training_class_ids),
        )
        proto_head.load_state_dict(payload["proto_state"], strict=True)
    if proto_head is not None:
        proto_head.to(device).eval()
    return model, proto_head, payload


def cosine_scores(query: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    return F.normalize(query, dim=1) @ F.normalize(gallery, dim=1).T


def apply_task_condition(
    scores: torch.Tensor, query: FeatureBatch, gallery: FeatureBatch
) -> torch.Tensor:
    if scores.shape != (len(query.sample_ids), len(gallery.sample_ids)):
        raise ValueError("Score shape differs from query/gallery metadata")
    conditioned = scores.clone()
    query_tasks = torch.tensor(query.supercat_ids, device=conditioned.device)
    gallery_tasks = torch.tensor(gallery.supercat_ids, device=conditioned.device)
    conditioned.masked_fill_(
        query_tasks[:, None] != gallery_tasks[None, :], float("-inf")
    )
    return conditioned


def _metadata(manifest: Manifest, sample_ids: Sequence[str]):
    by_id = manifest.by_id()
    records = [by_id[sample_id] for sample_id in sample_ids]
    return [row.class_id for row in records], [row.supercat_id for row in records]


def evaluate_scores(
    scores: torch.Tensor | np.ndarray,
    query: FeatureBatch,
    gallery: FeatureBatch,
    manifest: Manifest,
) -> Dict[str, object]:
    query_indices, query_supercats = _metadata(manifest, query.sample_ids)
    gallery_indices, gallery_supercats = _metadata(manifest, gallery.sample_ids)
    supercat_names = {row.supercat_id: row.supercat_name for row in manifest.records}
    scores = torch.as_tensor(scores) if not torch.is_tensor(scores) else scores
    result = evaluate_with_supercategories(
        apply_task_condition(scores, query, gallery).detach().cpu().numpy(),
        query_indices,
        gallery_indices,
        query.sample_ids,
        gallery.sample_ids,
        query_supercats,
        gallery_supercats,
        supercat_names,
    )
    if query.logits is not None:
        result["proto_cam_classification_top1"] = classification_top1(
            query.logits.numpy(), query_indices
        )
    return result


def run_stata(
    query: FeatureBatch,
    gallery: FeatureBatch,
    anchors: torch.Tensor,
    anchor_task_ids: torch.Tensor,
    config: StatAConfig,
    device: torch.device,
) -> Tuple[torch.Tensor, StatAResult, float]:
    combined = torch.cat((query.features, gallery.features), dim=0).to(device)
    tasks = torch.tensor(
        query.supercat_ids + gallery.supercat_ids, dtype=torch.long, device=device
    )
    start = time.perf_counter()
    result = StatATTA(config).adapt(
        combined, anchors.to(device), tasks, anchor_task_ids.to(device)
    )
    split = len(query.sample_ids)
    scores = cosine_scores(
        result.refined_features[:split], result.refined_features[split:]
    )
    return apply_task_condition(scores, query, gallery).cpu(), result, time.perf_counter() - start


def _slice_feature_batch(batch: FeatureBatch, indices: Sequence[int]) -> FeatureBatch:
    positions = torch.as_tensor(indices, dtype=torch.long)
    return FeatureBatch(
        features=batch.features[positions],
        sample_ids=tuple(batch.sample_ids[index] for index in indices),
        supercat_ids=tuple(batch.supercat_ids[index] for index in indices),
        elapsed_seconds=0.0,
        logits=batch.logits[positions] if batch.logits is not None else None,
    )


def build_validation_folds(
    validation: FeatureBatch, manifest: Manifest, n_folds: int = 5
) -> Tuple[Tuple[FeatureBatch, FeatureBatch], ...]:
    by_id = manifest.by_id()
    positions_by_class_group: Dict[int, Dict[str, list]] = defaultdict(
        lambda: defaultdict(list)
    )
    for position, sample_id in enumerate(validation.sample_ids):
        row = by_id[sample_id]
        if row.split != "val":
            raise ValueError("Validation folds refuse non-validation records")
        positions_by_class_group[row.class_id][row.content_hash].append(position)
    eligible = {
        category: sorted(groups)
        for category, groups in positions_by_class_group.items()
        if len(groups) >= 2
    }
    if not eligible:
        raise ValueError("Validation requires classes with at least two content groups")
    folds = []
    for fold_index in range(n_folds):
        query_indices, gallery_indices = [], []
        for category in sorted(eligible):
            groups = eligible[category]
            query_group = groups[fold_index % len(groups)]
            query_indices.extend(positions_by_class_group[category][query_group])
            for group in groups:
                if group != query_group:
                    gallery_indices.extend(positions_by_class_group[category][group])
        folds.append(
            (
                _slice_feature_batch(validation, sorted(query_indices)),
                _slice_feature_batch(validation, sorted(gallery_indices)),
            )
        )
    return tuple(folds)


def select_refinement_weight(
    validation: FeatureBatch,
    anchors: torch.Tensor,
    anchor_task_ids: torch.Tensor,
    manifest: Manifest,
    device: torch.device,
    base: StatAConfig,
) -> Tuple[StatAConfig, list]:
    """Choose only rho on validation; structural StatA settings remain fixed."""

    metrics_by_rho = {rho: [] for rho in REFINEMENT_GRID}
    seconds = 0.0
    for query, gallery in build_validation_folds(validation, manifest):
        combined = torch.cat((query.features, gallery.features), dim=0).to(device)
        tasks = torch.tensor(
            query.supercat_ids + gallery.supercat_ids, dtype=torch.long, device=device
        )
        # rho affects only the final residual. Adapt once per fold, not once per candidate.
        start = time.perf_counter()
        state = StatATTA(replace(base, refinement_weight=0.0)).adapt(
            combined, anchors.to(device), tasks, anchor_task_ids.to(device)
        )
        seconds += time.perf_counter() - start
        class_centers = state.posteriors @ state.adapted_means
        split = len(query.sample_ids)
        for rho in REFINEMENT_GRID:
            refined = F.normalize(
                (1.0 - rho) * state.refined_features + rho * class_centers,
                p=2,
                dim=1,
            )
            scores = cosine_scores(refined[:split], refined[split:]).cpu()
            metrics_by_rho[rho].append(
                evaluate_scores(scores, query, gallery, manifest)["overall"]
            )
    trials = []
    best = None
    for rho in REFINEMENT_GRID:
        folds = metrics_by_rho[rho]
        mean_map = float(np.mean([item["mAP"] for item in folds]))
        mean_macro = float(np.mean([item["macro_mAP"] for item in folds]))
        trial = {
            "refinement_weight": rho,
            "validation_mAP": mean_map,
            "validation_macro_mAP": mean_macro,
            "folds": folds,
        }
        trials.append(trial)
        key = (mean_map, mean_macro, -rho)
        if best is None or key > best[0]:
            best = (key, rho)
    selected = replace(base, refinement_weight=float(best[1]))
    for trial in trials:
        trial["shared_adaptation_seconds"] = seconds
    return selected, trials


def save_json_result(path: Path, payload: dict) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def save_score_artifact(
    path: Path,
    scores: torch.Tensor,
    query: FeatureBatch,
    gallery: FeatureBatch,
    *,
    manifest_hash: str,
) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    cpu_scores = apply_task_condition(scores, query, gallery).detach().float().cpu().contiguous()
    score_hash = hashlib.sha256(cpu_scores.numpy().tobytes()).hexdigest()
    torch.save(
        {
            "scores": cpu_scores,
            "query_ids": query.sample_ids,
            "gallery_ids": gallery.sample_ids,
            "manifest_hash": manifest_hash,
            "score_hash": score_hash,
        },
        output,
    )
    return output


def save_metrics_csv(path: Path, named_metrics: Mapping[str, Dict[str, object]]) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant",
        "scope",
        "mAP",
        "macro_mAP",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "valid_queries",
        "skipped_queries",
        "gallery_size",
    ]
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for variant, report in named_metrics.items():
            sections = [("overall", report["overall"])]
            sections.extend(report.get("per_supercategory", {}).items())
            for scope, metrics in sections:
                writer.writerow({"variant": variant, "scope": scope, **metrics})
    return output
