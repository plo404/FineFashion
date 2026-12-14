#!/usr/bin/env python3
"""Train and evaluate the four strict myFashion ablation variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from advanced_core.config import (
    CHECKPOINT_DIR,
    DATASET_ROOT,
    LOG_DIR,
    MANIFEST_DIR,
    RESULT_DIR,
    StatAConfig,
    TrainConfig,
    ensure_output_path,
)
from advanced_core.data import build_manifest, load_manifest, save_manifest
from advanced_core.inference import (
    LAYER3_ARCHITECTURE,
    anchor_class_to_task,
    cache_training_anchors,
    checkpoint_fingerprint,
    cosine_scores,
    evaluate_scores,
    extract_features,
    extract_training_features,
    load_checkpoint,
    load_or_build_text_features,
    run_stata,
    save_json_result,
    save_metrics_csv,
    save_score_artifact,
    select_refinement_weight,
)
from advanced_core.train_engine import run_training


def _logger() -> logging.Logger:
    path = ensure_output_path(LOG_DIR / f"run_ablation_{time.strftime('%Y%m%d_%H%M%S')}.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"run_ablation_{id(path)}")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset(manifest) -> str:
    """Rehash every source image; no dataset write is performed."""
    digest = hashlib.sha256()
    for record in sorted(manifest.records, key=lambda row: row.sample_id):
        path = Path(record.path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset image disappeared: {path}")
        actual = _file_sha256(path)
        if actual != record.content_hash:
            raise RuntimeError(f"Dataset image changed after manifest creation: {path}")
        digest.update(record.sample_id.encode("utf-8"))
        digest.update(actual.encode("ascii"))
    return digest.hexdigest()


def _load_or_create_manifest(path: Path):
    if path.exists():
        manifest = load_manifest(path)
    else:
        manifest = build_manifest(DATASET_ROOT, seed=42, protocol="closed_set")
        save_manifest(manifest, path)
    if manifest.protocol != "closed_set":
        raise ValueError("The integrated ablation accepts only the strict closed-set manifest")
    return manifest


def _require_completed_training(path, manifest, config, *, payload=None):
    """A validation-best file can predate completion; require the final epoch too."""
    from release_runtime import require_file
    payload = payload or torch.load(require_file(path), map_location="cpu", weights_only=False)
    latest = torch.load(require_file(path.with_name("checkpoint.pth.tar")), map_location="cpu", weights_only=False)
    if (latest.get("epoch") != config.epochs
            or latest.get("manifest_hash") != manifest.manifest_hash
            or latest.get("train_config") != config.to_dict()
            or latest.get("variant") != payload.get("variant")
            or latest.get("best_epoch") != payload.get("epoch")
            or latest.get("training_protocol_hash") != payload.get("training_protocol_hash")):
        raise ValueError("Core checkpoint lacks matching proof of the complete training budget; do not reuse an interrupted best snapshot")


def _checkpoint_for(
    variant: str,
    seed: int,
    manifest,
    config: TrainConfig,
    device: torch.device,
    reuse: bool,
) -> Path:
    path = CHECKPOINT_DIR / variant / f"seed_{seed}" / "model_best.pth.tar"
    if reuse and path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        expected = {
            "variant": variant,
            "manifest_hash": manifest.manifest_hash,
            "train_config": config.to_dict(),
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"Refusing incompatible --reuse checkpoint: {path} ({key})")
        if payload.get("training_protocol", {}).get("architecture") != LAYER3_ARCHITECTURE:
            raise ValueError(f"Refusing non-layer3 --reuse checkpoint: {path}")
        _require_completed_training(path, manifest, config, payload=payload)
        return path
    result = run_training(
        manifest,
        config,
        device,
        variant=variant,
        run_name=f"seed_{seed}",
    )
    _require_completed_training(result, manifest, config)
    return result


def _selection_payload(
    name: str,
    selected: StatAConfig,
    trials: list,
    manifest,
    checkpoint: Path,
    protocol_hash: str,
) -> dict:
    return {
        "variant": name,
        "selection_source": "validation_only",
        "test_metrics_accessed": False,
        "manifest_hash": manifest.manifest_hash,
        "checkpoint_hash": checkpoint_fingerprint(checkpoint),
        "training_protocol_hash": protocol_hash,
        "fixed_structural_config": {
            "alpha": 1.0,
            "n_neighbors": 3,
            "max_iter": 10,
            "temperature": 0.07,
            "lambda_laplacian": 1.0,
        },
        "selected_config": selected.to_dict(),
        "trials": trials,
    }


def evaluate_seed(
    seed: int,
    manifest,
    baseline_checkpoint: Path,
    proto_checkpoint: Path,
    device: torch.device,
    batch_size: int,
    workers: int,
) -> dict:
    result_dir = ensure_output_path(RESULT_DIR / f"seed_{seed}")
    result_dir.mkdir(parents=True, exist_ok=True)
    text = load_or_build_text_features(device)
    baseline_model, _, baseline_payload = load_checkpoint(
        baseline_checkpoint, manifest, device, with_proto=False
    )
    proto_model, proto_head, proto_payload = load_checkpoint(
        proto_checkpoint, manifest, device, with_proto=True
    )

    # Training truth is permitted only here to build baseline anchors.
    train_features = extract_training_features(
        baseline_model,
        manifest.select("train"),
        text,
        device,
        batch_size,
        workers,
    )
    baseline_anchors, baseline_class_ids, anchor_path = cache_training_anchors(
        train_features, manifest, baseline_checkpoint
    )
    baseline_anchor_tasks = anchor_class_to_task(manifest, baseline_class_ids.tolist())
    training_class_ids = torch.tensor(manifest.training_class_ids, dtype=torch.long)
    proto_anchors = proto_head.normalized_prototypes().detach().cpu()[training_class_ids]
    proto_anchor_tasks = anchor_class_to_task(manifest, training_class_ids.tolist())

    baseline_validation = extract_features(
        baseline_model,
        manifest.inference_select("val"),
        text,
        device,
        batch_size,
        workers,
    )
    proto_validation = extract_features(
        proto_model,
        manifest.inference_select("val"),
        text,
        device,
        batch_size,
        workers,
        proto_head,
    )
    fixed_stata = StatAConfig(
        alpha=1.0,
        n_neighbors=3,
        max_iter=10,
        temperature=0.07,
        lambda_laplacian=1.0,
        refinement_weight=0.0,
    )
    baseline_stata, baseline_trials = select_refinement_weight(
        baseline_validation,
        baseline_anchors,
        baseline_anchor_tasks,
        manifest,
        device,
        fixed_stata,
    )
    full_stata, full_trials = select_refinement_weight(
        proto_validation,
        proto_anchors,
        proto_anchor_tasks,
        manifest,
        device,
        fixed_stata,
    )
    baseline_selection = _selection_payload(
        "baseline_stata",
        baseline_stata,
        baseline_trials,
        manifest,
        baseline_checkpoint,
        baseline_payload["training_protocol_hash"],
    )
    full_selection = _selection_payload(
        "proto_cam_stata",
        full_stata,
        full_trials,
        manifest,
        proto_checkpoint,
        proto_payload["training_protocol_hash"],
    )
    # Freeze both validation decisions before any test image is loaded.
    save_json_result(result_dir / "selection_baseline_stata.json", baseline_selection)
    save_json_result(result_dir / "selection_proto_cam_stata.json", full_selection)

    test_query = manifest.inference_select("test", "query")
    test_gallery = manifest.inference_select("test", "gallery")
    baseline_query = extract_features(
        baseline_model, test_query, text, device, batch_size, workers
    )
    baseline_gallery = extract_features(
        baseline_model, test_gallery, text, device, batch_size, workers
    )
    proto_query = extract_features(
        proto_model, test_query, text, device, batch_size, workers, proto_head
    )
    proto_gallery = extract_features(
        proto_model, test_gallery, text, device, batch_size, workers, proto_head
    )

    baseline_scores = cosine_scores(baseline_query.features, baseline_gallery.features)
    proto_scores = cosine_scores(proto_query.features, proto_gallery.features)
    stata_scores, stata_state, stata_seconds = run_stata(
        baseline_query,
        baseline_gallery,
        baseline_anchors,
        baseline_anchor_tasks,
        baseline_stata,
        device,
    )
    full_scores, full_state, full_seconds = run_stata(
        proto_query,
        proto_gallery,
        proto_anchors,
        proto_anchor_tasks,
        full_stata,
        device,
    )

    score_specs = {
        "baseline": (baseline_scores, baseline_query, baseline_gallery),
        "proto_cam": (proto_scores, proto_query, proto_gallery),
        "stata": (stata_scores, baseline_query, baseline_gallery),
        "proto_cam_stata": (full_scores, proto_query, proto_gallery),
    }
    # Persist every label-free score before the evaluator reads test truth.
    for name, (scores, query, gallery) in score_specs.items():
        save_score_artifact(
            result_dir / f"scores_{name}.pt",
            scores,
            query,
            gallery,
            manifest_hash=manifest.manifest_hash,
        )
    metrics = {
        name: evaluate_scores(scores, query, gallery, manifest)
        for name, (scores, query, gallery) in score_specs.items()
    }
    payload = {
        "seed": seed,
        "manifest_hash": manifest.manifest_hash,
        "architecture": LAYER3_ARCHITECTURE,
        "primary_scores": {
            "baseline": "embedding_cosine",
            "proto_cam": "embedding_cosine",
            "stata": "stata_refined_embedding_cosine",
            "proto_cam_stata": "stata_refined_embedding_cosine",
        },
        "checkpoints": {
            "baseline": str(baseline_checkpoint),
            "proto_cam": str(proto_checkpoint),
        },
        "checkpoint_hashes": {
            "baseline": checkpoint_fingerprint(baseline_checkpoint),
            "proto_cam": checkpoint_fingerprint(proto_checkpoint),
        },
        "baseline_anchor_cache": str(anchor_path),
        "stata_configs": {
            "baseline": baseline_stata.to_dict(),
            "proto_cam": full_stata.to_dict(),
        },
        "efficiency_seconds": {
            "baseline_features": baseline_query.elapsed_seconds + baseline_gallery.elapsed_seconds,
            "proto_cam_features": proto_query.elapsed_seconds + proto_gallery.elapsed_seconds,
            "baseline_stata": stata_seconds,
            "proto_cam_stata": full_seconds,
        },
        "stata_diagnostics": {
            "baseline_posterior_shape": list(stata_state.posteriors.shape),
            "proto_cam_posterior_shape": list(full_state.posteriors.shape),
        },
        "metrics": metrics,
    }
    save_json_result(result_dir / "summary.json", payload)
    save_metrics_csv(result_dir / "metrics.csv", metrics)
    return payload


def _aggregate(seed_payloads: list[dict], dataset_digest: str) -> dict:
    variants = ("baseline", "proto_cam", "stata", "proto_cam_stata")
    aggregate = {}
    for variant in variants:
        values = [item["metrics"][variant]["overall"] for item in seed_payloads]
        aggregate[variant] = {}
        for metric in ("mAP", "macro_mAP", "recall_at_1", "recall_at_5", "recall_at_10"):
            samples = np.asarray([row[metric] for row in values], dtype=np.float64)
            aggregate[variant][metric] = {
                "mean": float(samples.mean()),
                "std": float(samples.std(ddof=1)) if len(samples) > 1 else 0.0,
            }
    baseline = aggregate["baseline"]["mAP"]["mean"]
    for variant in variants[1:]:
        aggregate[variant]["mAP_delta_vs_baseline"] = (
            aggregate[variant]["mAP"]["mean"] - baseline
        )
    return {
        "seeds": [item["seed"] for item in seed_payloads],
        "dataset_digest_before_after": dataset_digest,
        "aggregate": aggregate,
        "seed_results": seed_payloads,
    }




