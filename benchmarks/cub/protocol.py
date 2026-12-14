#!/usr/bin/env python3
"""CUB official classification plus four frozen ablation results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path

import torch

from advanced_core.config import (
    ARTIFACT_DIR, CHECKPOINT_DIR, DATASET_ROOT, LOG_DIR, MANIFEST_DIR, RESULT_DIR,
    TRAINING_PROTOCOL, TrainConfig, config_hash, ensure_output_path, prepare_output_dirs,
)
from advanced_core.data import build_manifest, load_manifest, save_manifest
from advanced_core.inference import (
    apply_stata, checkpoint_fingerprint, evaluate_outputs, extract_features,
    load_checkpoint, load_or_build_text_features, save_json_atomic, select_stata,
    training_statistics,
)
from advanced_core.train_engine import run_training, validate_checkpoint


STAGES = (
    "all", "train-development-baseline", "train-development-proto",
    "train-final-baseline", "train-final-proto", "select-stata", "evaluate", "audit",
)


def logger() -> logging.Logger:
    path = ensure_output_path(LOG_DIR / f"run_ablation_{time.strftime('%Y%m%d_%H%M%S')}.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    output = logging.getLogger(f"cub_run_{id(path)}")
    output.setLevel(logging.INFO)
    output.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        output.addHandler(handler)
    return output


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_digest(manifest) -> str:
    digest = hashlib.sha256()
    for row in sorted(manifest.records, key=lambda item: item.sample_id):
        actual = sha256_file(Path(row.path))
        if actual != row.content_hash:
            raise RuntimeError(f"Dataset image changed: {row.path}")
        digest.update(row.sample_id.encode())
        digest.update(actual.encode())
    for relative, expected in manifest.annotation_hashes:
        actual = sha256_file(Path(manifest.dataset_root) / relative)
        if actual != expected:
            raise RuntimeError(f"Official annotation changed: {relative}")
        digest.update(relative.encode())
        digest.update(actual.encode())
    return digest.hexdigest()


def manifest_for(phase: str):
    protocol = f"classification_{phase}"
    path = MANIFEST_DIR / f"official_{phase}_seed42.json"
    if not path.exists():
        save_manifest(build_manifest(DATASET_ROOT, 42, protocol), path)
    return load_manifest(path)


def baseline_config(args) -> TrainConfig:
    return TrainConfig(
        micro_batch_size=args.micro_batch_size,
        num_workers=args.num_workers,
        pretrained_backbone=not args.no_pretrained,
        activation_checkpointing=args.low_memory,
    )


def proto_config(args) -> TrainConfig:
    return replace(
        baseline_config(args), learning_rate=1e-5, backbone_learning_rate=1e-5,
        head_learning_rate=2e-5, prototype_learning_rate=1e-3,
        prototype_loss_weight=0.025, warm_start=True,
    )


def checkpoint_path(phase: str, variant: str) -> Path:
    return CHECKPOINT_DIR / phase / variant / "seed_42" / "model_final.pth.tar"


def compatible_checkpoint(path: Path, manifest, variant: str, config: TrainConfig) -> bool:
    if not path.exists():
        return False
    payload = torch.load(path, map_location="cpu", weights_only=False)
    try:
        validate_checkpoint(payload, manifest, variant)
    except ValueError:
        return False
    return payload.get("train_config") == config.to_dict()


def train_baseline(phase: str, args, device, log):
    manifest = manifest_for(phase)
    config = baseline_config(args)
    path = checkpoint_path(phase, "baseline")
    if args.reuse and compatible_checkpoint(path, manifest, "baseline", config):
        log.info("reuse phase=%s baseline=%s", phase, path)
        return path
    return run_training(
        manifest, config, device, variant="baseline", namespace=phase,
        resume=args.reuse,
    )


def train_proto(phase: str, args, device, log):
    manifest = manifest_for(phase)
    source = checkpoint_path(phase, "baseline")
    if not compatible_checkpoint(source, manifest, "baseline", baseline_config(args)):
        raise ValueError(f"Matching {phase} baseline must finish before Proto: {source}")
    config = proto_config(args)
    path = checkpoint_path(phase, "proto_cam")
    if args.reuse and compatible_checkpoint(path, manifest, "proto_cam", config):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("source_checkpoint_sha256") == checkpoint_fingerprint(source):
            log.info("reuse phase=%s proto=%s", phase, path)
            return path
    model, _head, _ = load_checkpoint(source, manifest, device, "baseline")
    text = load_or_build_text_features(device)
    statistics = training_statistics(
        model, manifest, source, text, device, args.inference_batch_size, args.num_workers
    )
    return run_training(
        manifest, config, device, variant="proto_cam", namespace=phase,
        warm_start=source, initial_prototypes=statistics.means,
        resume=args.reuse,
    )


def selection_path(variant: str) -> Path:
    return ARTIFACT_DIR / "stata_selection" / f"development_{variant}_seed42.json"


def select_one(variant: str, args, device, log):
    manifest = manifest_for("development")
    path = checkpoint_path("development", variant)
    config = baseline_config(args) if variant == "baseline" else proto_config(args)
    if not compatible_checkpoint(path, manifest, variant, config):
        raise ValueError(f"Development checkpoint is missing/incompatible: {path}")
    model, head, _ = load_checkpoint(path, manifest, device, variant)
    text = load_or_build_text_features(device)
    validation = extract_features(
        model, head, manifest.inference_select("val"), text, device,
        args.inference_batch_size, args.num_workers,
    )
    statistics = training_statistics(
        model, manifest, path, text, device, args.inference_batch_size, args.num_workers
    )
    stata, rho, temperature, trials = select_stata(
        validation, statistics, head, manifest, device
    )
    payload = {
        "variant": variant, "manifest_hash": manifest.manifest_hash,
        "checkpoint_sha256": checkpoint_fingerprint(path),
        "training_protocol": TRAINING_PROTOCOL,
        "stata_config": stata.to_dict(), "rho": rho,
        "source_temperature": temperature, "trials": trials,
        "test_accessed": False,
    }
    payload["selection_hash"] = config_hash(payload)
    save_json_atomic(selection_path(variant), payload)
    log.info("frozen StatA variant=%s rho=%s config=%s", variant, rho, stata.to_dict())
    return payload


def select_both(args, device, log):
    return {variant: select_one(variant, args, device, log) for variant in ("baseline", "proto_cam")}


def load_selection(variant: str):
    path = selection_path(variant)
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = dict(payload)
    expected = value.pop("selection_hash")
    if config_hash(value) != expected:
        raise ValueError(f"StatA selection integrity failure: {path}")
    development = manifest_for("development")
    checkpoint = checkpoint_path("development", variant)
    if (
        payload.get("manifest_hash") != development.manifest_hash
        or payload.get("checkpoint_sha256") != checkpoint_fingerprint(checkpoint)
        or payload.get("training_protocol") != TRAINING_PROTOCOL
        or payload.get("test_accessed") is not False
    ):
        raise ValueError(f"StatA selection identity mismatch: {path}")
    return payload


def output_hash(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_csv(path: Path, summary: dict):
    fields = [
        "variant", "mAP", "macro_mAP", "recall_at_1", "recall_at_5",
        "recall_at_10", "average_macro_accuracy", "average_top1_accuracy",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for variant, metrics in summary.items():
            writer.writerow({"variant": variant, **metrics})
    os.replace(temporary, path)


def publish_results_transactionally(summary: dict) -> None:
    """Publish the three public result files as one rollback-capable transaction."""
    publish_root = ensure_output_path(RESULT_DIR / f".publish_{os.getpid()}")
    if publish_root.exists():
        shutil.rmtree(publish_root)
    new_root = publish_root / "new"
    backup_root = publish_root / "backup"
    new_root.mkdir(parents=True)
    backup_root.mkdir(parents=True)

    staged_summary = new_root / "summary.json"
    staged_seed_summary = new_root / "seed_42_summary.json"
    staged_metrics = new_root / "metrics.csv"
    save_json_atomic(staged_summary, summary)
    save_json_atomic(staged_seed_summary, summary)
    write_csv(staged_metrics, summary)

    targets = (
        (staged_seed_summary, ensure_output_path(RESULT_DIR / "seed_42" / "summary.json")),
        (staged_metrics, ensure_output_path(RESULT_DIR / "seed_42" / "metrics.csv")),
        (staged_summary, ensure_output_path(RESULT_DIR / "summary.json")),
    )
    backups: dict[Path, Path | None] = {}
    replaced: list[Path] = []
    try:
        for index, (_source, target) in enumerate(targets):
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = backup_root / f"{index}_{target.name}"
                shutil.copy2(target, backup)
                backups[target] = backup
            else:
                backups[target] = None
        for source, target in targets:
            os.replace(source, target)
            replaced.append(target)
    except Exception:
        for target in reversed(replaced):
            backup = backups[target]
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                os.replace(backup, target)
        raise
    finally:
        shutil.rmtree(publish_root, ignore_errors=True)


def evaluate(args, device, log):
    manifest = manifest_for("final")
    selections = {variant: load_selection(variant) for variant in ("baseline", "proto_cam")}
    loaded = {}
    for variant in ("baseline", "proto_cam"):
        config = baseline_config(args) if variant == "baseline" else proto_config(args)
        path = checkpoint_path("final", variant)
        if not compatible_checkpoint(path, manifest, variant, config):
            raise ValueError(f"Final checkpoint missing/incompatible: {path}")
        if variant == "proto_cam":
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload.get("source_checkpoint_sha256") != checkpoint_fingerprint(checkpoint_path("final", "baseline")):
                raise ValueError("Final Proto was not initialized from final Baseline")
        loaded[variant] = (*load_checkpoint(path, manifest, device, variant), path)

    text = load_or_build_text_features(device)
    records = manifest.inference_select("test")
    batches, adapted = {}, {}
    # All label-free outputs are produced before evaluate_outputs reads truth.
    for variant, (model, head, _payload, path) in loaded.items():
        batch = extract_features(
            model, head, records, text, device, args.inference_batch_size, args.num_workers
        )
        statistics = training_statistics(
            model, manifest, path, text, device, args.inference_batch_size, args.num_workers
        )
        selection = selections[variant]
        config = selection["stata_config"]
        from advanced_core.config import StatAConfig
        refined, logits, state = apply_stata(
            batch, statistics, head, StatAConfig(**config), float(selection["rho"]),
            float(selection["source_temperature"]), device,
        )
        batches[variant] = batch
        adapted[variant] = (refined, logits)
        hash_payload = {
            "variant": variant,
            "source_output_sha256": output_hash(batch.features, batch.logits),
            "adapted_output_sha256": output_hash(refined, logits, state.posteriors),
            "checkpoint_sha256": checkpoint_fingerprint(path),
            "selection_hash": selection["selection_hash"],
        }
        save_json_atomic(ARTIFACT_DIR / "output_hashes" / f"final_{variant}_seed42.json", hash_payload)

    summary = {
        "baseline": evaluate_outputs(
            batches["baseline"], batches["baseline"].features,
            batches["baseline"].logits, manifest,
        ),
        "proto_cam": evaluate_outputs(
            batches["proto_cam"], batches["proto_cam"].features,
            batches["proto_cam"].logits, manifest,
        ),
        "baseline_stata": evaluate_outputs(
            batches["baseline"], adapted["baseline"][0], adapted["baseline"][1], manifest,
        ),
        "proto_cam_stata": evaluate_outputs(
            batches["proto_cam"], adapted["proto_cam"][0], adapted["proto_cam"][1], manifest,
        ),
    }
    expected_keys = {
        "mAP", "macro_mAP", "recall_at_1", "recall_at_5", "recall_at_10",
        "average_macro_accuracy", "average_top1_accuracy",
    }
    if any(set(metrics) != expected_keys for metrics in summary.values()):
        raise RuntimeError("Summary schema contains unexpected metrics")
    publish_results_transactionally(summary)
    log.info("published summary=%s", json.dumps(summary))
    return summary






