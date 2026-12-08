from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Literal

import torch

from .config import (
    ARTIFACT_DIR, MANIFEST_DIR, RESIDUAL_STRENGTH_GRID, PROJECT_DIR,
    TASKS, TRAINING_PROTOCOL, StatAConfig, TrainConfig, config_hash,
    ensure_output_path, prepare_output_dirs,
)
from .data import (
    Manifest, build_manifest, duplicate_audit, load_manifest, save_manifest,
    split_summary, verify_dataset_unchanged,
)
from .inference import (
    build_score_matrices, cache_training_anchors, checkpoint_fingerprint,
    evaluate_frozen_outputs, extract_features, refine_statistical_features, logits_for_features, load_checkpoint,
    load_or_build_text_features, run_stata, save_json_atomic,
    select_feature_residual, slice_batch, source_posteriors, tensor_sha256,
)
from .train_engine import (run_training, training_protocol, pretrained_identity,
                          text_feature_fingerprint, _atomic_torch_save,
                          validate_final_epoch)

SourceVariant = Literal["baseline", "proto_cam"]
ExperimentVariant = Literal["baseline", "proto_cam", "baseline_stata", "proto_cam_stata"]
EXPERIMENTS = ("baseline", "proto_cam", "baseline_stata", "proto_cam_stata")





def output_root() -> Path:
    return PROJECT_DIR




def ensure_manifest(*, rebuild: bool = False) -> Manifest:
    prepare_output_dirs()
    path = MANIFEST_DIR / "official_anno_fine_seed42.json"
    if rebuild or not path.exists():
        save_manifest(build_manifest(), path)
    manifest = load_manifest(path)
    actual = {split: len(manifest.images(split)) for split in ("train", "val", "test")}
    if actual != {"train": 14000, "val": 2000, "test": 4000} or manifest.num_classes != 26:
        raise RuntimeError(f"Official Anno_fine protocol mismatch: {actual}")
    return manifest


def checkpoint_path(source: SourceVariant) -> Path:
    return output_root() / "checkpoints" / source / "seed_42" / "model_final.pth.tar"


def latest_checkpoint_path(source: SourceVariant) -> Path:
    return checkpoint_path(source).with_name("checkpoint.pth.tar")




def _valid_checkpoint(path, manifest, config, variant) -> bool:
    if not path.exists():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return (
            validate_final_epoch(payload) and payload.get("ensemble_size") == 6
            and payload.get("manifest_hash") == manifest.manifest_hash
            and payload.get("training_protocol_hash") == config_hash(training_protocol(config, manifest, variant))
            and set(payload.get("task_model_states", {})) == {str(i) for i in range(6)}
            and set(payload.get("task_head_types", {})) == {str(i) for i in range(6)}
            and all(kind == "TaskMaskedLinearHead" for kind in payload.get("task_head_types", {}).values())
            and payload.get("initialization") == pretrained_identity(config)
            and payload.get("task_text_features_sha256") == text_feature_fingerprint(load_or_build_text_features(torch.device("cpu")))
        )
    except (KeyError, TypeError, ValueError, RuntimeError, OSError):
        return False


def train_source(source: SourceVariant, device: torch.device, config: TrainConfig, *, reuse: bool) -> Path:
    if source != "baseline":
        raise ValueError("Use the release CAP entry point for the prescribed Proto warm-start stage")
    manifest = ensure_manifest()
    path = checkpoint_path(source)
    if reuse and path.exists():
        if not _valid_checkpoint(path, manifest, config, source):
            raise ValueError(f"--reuse rejected incompatible checkpoint: {path}")
        return path
    result = run_training(manifest, config, device, variant=source, output_path=path)
    latest = ensure_output_path(latest_checkpoint_path(source))
    temporary = latest.with_name(latest.name + f".{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    os.link(result, temporary)
    os.replace(temporary, latest)
    return result






def selection_path(source) -> Path:
    return output_root() / "artifacts" / "stata_selection" / f"{source}_seed42.json"


def _anchor_inputs(ensemble, checkpoint, manifest, text_features, config, device):
    return cache_training_anchors(ensemble, manifest, checkpoint, text_features, config, device,
                                  cache_dir=output_root() / "artifacts" / "anchors")


def select_stata(source, device) -> Path:
    manifest = ensure_manifest()
    checkpoint = checkpoint_path(source)
    ensemble, payload = load_checkpoint(checkpoint, manifest, device)
    config = TrainConfig(**payload["train_config"])
    text = load_or_build_text_features(device)
    validation = extract_features(
        ensemble, manifest.inference_images("val"), text, device,
        config.batch_size, config.num_workers,
    )
    anchors, tasks, covariance, cache = _anchor_inputs(ensemble, checkpoint, manifest, text, config, device)
    stata, weights, temperatures, trials = select_feature_residual(
        validation, anchors, tasks, manifest, device, covariance, ensemble,
    )
    validation_metrics = evaluate_frozen_outputs(
        validation, source_posteriors(validation.logits, validation.task_ids, temperatures),
        build_score_matrices(validation, validation.features), manifest,
    )
    print(f"{source} official validation: {json.dumps(validation_metrics, ensure_ascii=False)}", flush=True)
    identity = {
        "source": source, "manifest_hash": manifest.manifest_hash,
        "checkpoint_sha256": checkpoint_fingerprint(checkpoint),
        "training_protocol": TRAINING_PROTOCOL,
        "training_protocol_hash": payload["training_protocol_hash"],
        "stata_config": stata.to_dict(), "task_strengths": list(weights),
        "source_temperatures": list(temperatures),
        "source_validation_metrics": validation_metrics,
        "selection_policy": "feature_drift_macro_4of5_top1_map_tolerance_0.002_bootstrap2000_lower95_positive",
        "confidence_gate": {"source_max_below": 0.95, "neighbor_margin_at_least": 0.1},
        "trials": trials, "anchor_source": "train_feature_means_and_shrunk_diagonal_covariance",
        "anchor_cache": str(cache.relative_to(output_root())), "anchor_cache_sha256": checkpoint_fingerprint(cache),
    }
    identity["selection_hash"] = config_hash(identity)
    return save_json_atomic(selection_path(source), identity)


def load_selection(source, checkpoint, manifest):
    path = selection_path(source)
    if not path.exists():
        raise FileNotFoundError(f"Freeze validation configuration BEFORE testing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("source") != source or payload.get("manifest_hash") != manifest.manifest_hash
        or payload.get("checkpoint_sha256") != checkpoint_fingerprint(checkpoint)
        or payload.get("training_protocol") != TRAINING_PROTOCOL
    ):
        raise ValueError("Frozen StatA selection identity mismatch")
    expected_hash = payload.pop("selection_hash", None)
    if expected_hash != config_hash(payload):
        raise ValueError("StatA selection integrity check failed")
    payload["selection_hash"] = expected_hash
    weights = tuple(float(value) for value in payload["task_strengths"])
    temperatures = tuple(float(value) for value in payload["source_temperatures"])
    if len(weights) != 6 or any(value not in RESIDUAL_STRENGTH_GRID for value in weights):
        raise ValueError("Invalid frozen task weights")
    if len(temperatures) != 6 or any(value not in (1.0, 1.5, 2.0, 3.0) for value in temperatures):
        raise ValueError("Invalid frozen calibration")
    if payload.get("confidence_gate") != {"source_max_below": 0.95, "neighbor_margin_at_least": 0.1}:
        raise ValueError("Unknown gate configuration")
    if payload.get("selection_policy") != "feature_drift_macro_4of5_top1_map_tolerance_0.002_bootstrap2000_lower95_positive":
        raise ValueError("Frozen selection lacks the registered bootstrap safeguard")
    return StatAConfig(**payload["stata_config"]), weights, payload




def part_path(variant) -> Path:
    return output_root() / "results" / "seed_42" / "parts" / f"{variant}.json"


def _clean_image_ids(manifest) -> set[str]:
    # Label-free content/split audit. No attribute truth is examined.
    groups = {}
    for row in manifest.records:
        groups.setdefault(row.content_hash, []).append(row)
    return {
        min(rows, key=lambda row: row.sample_id).sample_id
        for rows in groups.values() if all(row.split == "test" for row in rows)
    }


def evaluate_experiment(variant, device) -> Path:
    if variant not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {variant}")
    source = "proto_cam" if variant.startswith("proto_cam") else "baseline"
    use_stata = variant.endswith("stata")
    manifest = ensure_manifest()
    checkpoint = checkpoint_path(source)
    # Source and adapted groups use the SAME frozen temperature calibration.
    stata_config, weights, selection = load_selection(source, checkpoint, manifest)
    ensemble, payload = load_checkpoint(checkpoint, manifest, device)
    if selection["training_protocol_hash"] != payload["training_protocol_hash"]:
        raise ValueError("Selection training-configuration binding mismatch")
    config = TrainConfig(**payload["train_config"])
    text = load_or_build_text_features(device)
    anchors = tasks = covariance = None
    if use_stata:
        cache = ensure_output_path(output_root() / selection["anchor_cache"])
        if checkpoint_fingerprint(cache) != selection["anchor_cache_sha256"]:
            raise ValueError("Frozen training-statistics cache changed")
        anchors, tasks, covariance, _ = _anchor_inputs(ensemble, checkpoint, manifest, text, config, device)
    batch = extract_features(
        ensemble, manifest.inference_images("test"), text, device, config.batch_size, config.num_workers,
    )
    clean_batch = slice_batch(batch, _clean_image_ids(manifest))
    output_states = []
    temperatures = selection["source_temperatures"]

    def predictions(inputs):
        source_p = source_posteriors(inputs.logits, inputs.task_ids, temperatures)
        if not use_stata:
            return source_p, inputs.features
        state = run_stata(inputs, anchors, tasks, stata_config, device, covariance, temperatures)
        output_states.extend((state.posteriors.cpu(), state.adapted_means.cpu(), state.covariance.cpu(), state.neighbor_posteriors.cpu()))
        refined = refine_statistical_features(inputs.features, source_p, state, anchors, inputs.task_ids, weights)
        refined_logits = logits_for_features(ensemble, inputs, refined)
        output_states.extend((refined, refined_logits))
        return source_posteriors(refined_logits, inputs.task_ids, temperatures), refined

    logits, features = predictions(batch)
    clean_logits, clean_features = predictions(clean_batch)  # Independent clean adaptation.
    scores = build_score_matrices(batch, features)
    clean_scores = build_score_matrices(clean_batch, clean_features)
    tensors = [batch.features, batch.logits, logits, clean_batch.features, clean_logits, *output_states]
    tensors.extend(torch.from_numpy(value[0]) for mapping in (scores, clean_scores) for value in mapping.values())
    output_hash = tensor_sha256(*tensors)
    save_json_atomic(output_root() / "artifacts" / "output_hashes" / f"{variant}.json", {
        "checkpoint_sha256": checkpoint_fingerprint(checkpoint),
        "manifest_hash": manifest.manifest_hash, "outputs_sha256": output_hash,
        "selection_hash": selection["selection_hash"],
    })
    # Only now may the independent evaluator materialize official test truth.
    metrics = evaluate_frozen_outputs(batch, logits, scores, manifest)
    clean_metrics = evaluate_frozen_outputs(clean_batch, clean_logits, clean_scores, manifest)
    return save_json_atomic(part_path(variant), {
        "variant": variant, "source": source, "metrics": metrics,
        "clean_test_metrics": clean_metrics, "official_test_images": 4000,
        "clean_test_images": len(set(clean_batch.image_ids)),
        "manifest_hash": manifest.manifest_hash,
        "checkpoint_sha256": checkpoint_fingerprint(checkpoint),
        "output_sha256_before_labels": output_hash,
        "stata_selection_hash": selection["selection_hash"],
        "stata_task_strengths": list(weights) if use_stata else None,
        "stata_calls": int(use_stata), "clean_audit_stata_calls": int(use_stata),
        "training_protocol": TRAINING_PROTOCOL, "inference_seconds": batch.elapsed_seconds,
    })


def _atomic_csv(path, rows):
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    fields = ["variant", "average_macro_accuracy", "average_top1_accuracy",
              "mAP", "macro_mAP", "recall_at_1", "recall_at_5", "recall_at_10"]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def aggregate_results() -> Path:
    manifest = ensure_manifest()
    verify_dataset_unchanged(manifest)
    parts, clean_parts, rows = {}, {}, []
    retrieval_keys = ("mAP", "macro_mAP", "recall_at_1", "recall_at_5", "recall_at_10")
    for variant in EXPERIMENTS:
        source = "proto_cam" if variant.startswith("proto_cam") else "baseline"
        path = part_path(variant)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("manifest_hash") != manifest.manifest_hash
            or payload.get("training_protocol") != TRAINING_PROTOCOL
            or payload.get("checkpoint_sha256") != checkpoint_fingerprint(checkpoint_path(source))
        ):
            raise ValueError(f"Stale experiment result: {path}")
        _, _, selection = load_selection(source, checkpoint_path(source), manifest)
        if payload.get("stata_selection_hash") != selection["selection_hash"]:
            raise ValueError("Result does not match frozen validation configuration")
        parts[variant] = payload["metrics"]
        clean_parts[variant] = payload["clean_test_metrics"]
        rows.append({"variant": variant, **{
            key: payload["metrics"][key] for key in
            ("average_macro_accuracy", "average_top1_accuracy", *retrieval_keys)
        }})
    root = output_root() / "results"
    seed = root / "seed_42"
    save_json_atomic(seed / "summary.json", parts)
    audit = duplicate_audit(manifest)
    save_json_atomic(seed / "leakage_audit.json", {
        "official_test_images": 4000, "clean_test_images": audit["clean_test_count"],
        "duplicate_groups": audit["duplicate_groups"],
        "cross_split_duplicate_groups": audit["cross_split_duplicate_groups"],
        "label_conflict_groups": audit["label_conflict_groups"], "results": clean_parts,
    })
    _atomic_csv(seed / "metrics.csv", rows)
    save_json_atomic(root / "summary.json", parts)
    return root / "summary.json"




def manifest_report() -> dict:
    manifest = ensure_manifest()
    verify_dataset_unchanged(manifest)
    return split_summary(manifest)

