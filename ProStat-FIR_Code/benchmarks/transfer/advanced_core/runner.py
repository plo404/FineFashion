from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import (
    ARTIFACT_DIR,
    BASELINE_ANCHOR_CACHE,
    BASELINE_CHECKPOINT,
    BASELINE_SELECTION,
    EXPECTED_COUNTS,
    LOG_DIR,
    MANIFEST_DIR,
    PREPROCESSING_ID,
    PROTO_CHECKPOINT,
    PROTO_SELECTION,
    RESULT_DIR,
    SOURCE_MANIFEST,
    SOURCE_MANIFEST_HASH,
    SUPER_CATEGORIES,
    TEXT_FEATURE_CACHE,
    ensure_output_path,
    prepare_output_dirs,
    sha256_file,
    verify_source_assets,
)
from .metrics import PUBLIC_METRICS, evaluate_score_artifact
from .source_bridge import source_module
from .target_data import (
    InferenceRecord,
    TargetManifest,
    build_target_manifest,
    load_target_manifest,
    save_target_manifest,
    selected_dataset_digest,
)


VARIANTS = ("baseline", "proto_cam", "stata", "proto_cam_stata")
SCOPES = ("shared84", "novel13")


def _atomic_json(path: Path, payload) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
    return output


def _atomic_torch_save(path: Path, payload) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    return output


def _load_or_build_target(seed: int, hash_workers: int) -> TargetManifest:
    paths = [
        MANIFEST_DIR / f"target_inference_seed{seed}.json",
        MANIFEST_DIR / f"target_labels_seed{seed}.json",
        MANIFEST_DIR / f"target_audit_seed{seed}.json",
    ]
    if all(path.is_file() for path in paths):
        manifest = load_target_manifest(seed, load_labels=False)
        if manifest.audit.get("counts") != EXPECTED_COUNTS:
            raise RuntimeError("Existing target manifest has non-audited counts")
        return manifest
    manifest = build_target_manifest(seed=seed, hash_workers=hash_workers)
    save_target_manifest(manifest)
    return load_target_manifest(seed, load_labels=False)


def _load_selection(path: Path, checkpoint_hash: str):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("manifest_hash") != SOURCE_MANIFEST_HASH:
        raise RuntimeError(f"StatA selection uses a different Core manifest: {path}")
    if payload.get("checkpoint_hash") != checkpoint_hash:
        raise RuntimeError(f"StatA selection uses a different checkpoint: {path}")
    config = payload["selected_config"]
    if payload.get("selection_source") != "validation_only" or payload.get("test_metrics_accessed") is not False:
        raise RuntimeError("Transfer requires source-validation-frozen StatA settings.")
    return config


def _feature_fingerprint(features: torch.Tensor) -> str:
    value = features.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(value).hexdigest()


def _extract_or_load_features(
    *,
    name: str,
    model,
    records: list[InferenceRecord],
    text_features,
    device: torch.device,
    batch_size: int,
    workers: int,
    manifest_hash: str,
    checkpoint_hash: str,
    reuse: bool,
):
    source_data = source_module("data")
    source_inference = source_module("inference")
    cache = ensure_output_path(ARTIFACT_DIR / "features" / f"{name}_seed42.pt")
    expected = {
        "manifest_hash": manifest_hash,
        "checkpoint_hash": checkpoint_hash,
        "text_feature_hash": sha256_file(TEXT_FEATURE_CACHE),
        "preprocessing": PREPROCESSING_ID,
    }
    if reuse and cache.is_file():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        if any(payload.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Refusing incompatible feature cache: {cache}")
        batch = source_inference.FeatureBatch(
            features=payload["features"],
            sample_ids=tuple(payload["sample_ids"]),
            supercat_ids=tuple(payload["supercat_ids"]),
            elapsed_seconds=float(payload["elapsed_seconds"]),
            logits=None,
        )
        if payload.get("feature_hash") != _feature_fingerprint(batch.features):
            raise RuntimeError(f"Feature cache tensor hash mismatch: {cache}")
        return batch, cache
    unlabeled = [
        source_data.UnlabeledRecord(row.sample_id, row.path, row.supercat_id)
        for row in records
    ]
    batch = source_inference.extract_features(
        model, unlabeled, text_features, device, batch_size, workers
    )
    payload = {
        **expected,
        "features": batch.features,
        "sample_ids": batch.sample_ids,
        "supercat_ids": batch.supercat_ids,
        "elapsed_seconds": batch.elapsed_seconds,
        "feature_hash": _feature_fingerprint(batch.features),
    }
    _atomic_torch_save(cache, payload)
    return batch, cache


def _slice_batch(batch, allowed_ids: set[str]):
    source_inference = source_module("inference")
    positions = [index for index, sample_id in enumerate(batch.sample_ids) if sample_id in allowed_ids]
    index = torch.as_tensor(positions, dtype=torch.long)
    return source_inference.FeatureBatch(
        features=batch.features[index],
        sample_ids=tuple(batch.sample_ids[position] for position in positions),
        supercat_ids=tuple(batch.supercat_ids[position] for position in positions),
        elapsed_seconds=0.0,
        logits=None,
    )


def _adapt_batches(query, gallery, anchors, anchor_task_ids, config, device):
    source_inference = source_module("inference")
    source_stata = source_module("stata_tta")
    combined = torch.cat((query.features, gallery.features), dim=0).to(device)
    task_ids = torch.tensor(
        query.supercat_ids + gallery.supercat_ids, dtype=torch.long, device=device
    )
    start = time.perf_counter()
    result = source_stata.StatATTA(config).adapt(
        combined, anchors.to(device), task_ids, anchor_task_ids.to(device)
    )
    elapsed = time.perf_counter() - start
    split = len(query.sample_ids)
    refined_query = source_inference.FeatureBatch(
        result.refined_features[:split].cpu(),
        query.sample_ids,
        query.supercat_ids,
        elapsed,
        None,
    )
    refined_gallery = source_inference.FeatureBatch(
        result.refined_features[split:].cpu(),
        gallery.sample_ids,
        gallery.supercat_ids,
        elapsed,
        None,
    )
    return refined_query, refined_gallery, elapsed


def _score_blocks(query, gallery):
    blocks = {}
    for task_id, _, _ in SUPER_CATEGORIES:
        qpos = [index for index, value in enumerate(query.supercat_ids) if value == task_id]
        gpos = [index for index, value in enumerate(gallery.supercat_ids) if value == task_id]
        if not qpos or not gpos:
            continue
        qindex = torch.as_tensor(qpos, dtype=torch.long)
        gindex = torch.as_tensor(gpos, dtype=torch.long)
        scores = F.normalize(query.features[qindex], dim=1) @ F.normalize(
            gallery.features[gindex], dim=1
        ).T
        blocks[str(task_id)] = {
            "scores": scores.float().cpu().contiguous(),
            "query_ids": tuple(query.sample_ids[index] for index in qpos),
            "gallery_ids": tuple(gallery.sample_ids[index] for index in gpos),
        }
    return blocks


def _score_hash(blocks: dict) -> str:
    digest = hashlib.sha256()
    for task_id in sorted(blocks, key=int):
        block = blocks[task_id]
        digest.update(task_id.encode("ascii"))
        for sample_id in block["query_ids"] + block["gallery_ids"]:
            digest.update(sample_id.encode("ascii"))
        digest.update(block["scores"].numpy().tobytes())
    return digest.hexdigest()


def _save_scores(scope: str, variant: str, query, gallery, manifest_hash: str) -> tuple[Path, str]:
    blocks = _score_blocks(query, gallery)
    score_hash = _score_hash(blocks)
    path = ARTIFACT_DIR / "scores" / scope / f"{variant}.pt"
    _atomic_torch_save(
        path,
        {
            "scope": scope,
            "variant": variant,
            "manifest_hash": manifest_hash,
            "score_hash": score_hash,
            "blocks": blocks,
        },
    )
    return path, score_hash


def _write_metrics_csv(path: Path, metrics: dict) -> None:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variant", "scope", *PUBLIC_METRICS])
        writer.writeheader()
        for variant in VARIANTS:
            report = metrics[variant]
            writer.writerow({"variant": variant, "scope": "overall", **report["overall"]})
            for scope, values in report["per_supercategory"].items():
                writer.writerow({"variant": variant, "scope": scope, **values})
    temporary.replace(output)


def run_transfer(
    *, seed: int, device: torch.device, batch_size: int, workers: int, hash_workers: int, reuse: bool
) -> dict:
    if seed != 42:
        raise ValueError("The frozen transfer protocol supports seed 42 only")
    prepare_output_dirs()
    source_hashes_before = verify_source_assets()
    manifest = _load_or_build_target(seed, hash_workers)
    dataset_before = selected_dataset_digest(manifest.inference_records)

    source_data = source_module("data")
    source_inference = source_module("inference")
    source_config = source_module("config")
    source_manifest = source_data.load_manifest(SOURCE_MANIFEST)
    if source_manifest.manifest_hash != SOURCE_MANIFEST_HASH:
        raise RuntimeError("Loaded source manifest is not the frozen Core manifest")
    baseline_model, _, baseline_payload = source_inference.load_checkpoint(
        BASELINE_CHECKPOINT, source_manifest, device, with_proto=False
    )
    proto_model, proto_head, proto_payload = source_inference.load_checkpoint(
        PROTO_CHECKPOINT, source_manifest, device, with_proto=True
    )
    baseline_hash = sha256_file(BASELINE_CHECKPOINT)
    proto_hash = sha256_file(PROTO_CHECKPOINT)
    baseline_config = source_config.StatAConfig(
        **_load_selection(BASELINE_SELECTION, baseline_hash)
    )
    proto_config = source_config.StatAConfig(
        **_load_selection(PROTO_SELECTION, proto_hash)
    )
    text_features = torch.load(TEXT_FEATURE_CACHE, map_location="cpu", weights_only=True)
    if set(map(int, text_features)) != set(range(6)):
        raise RuntimeError("Frozen task prompt cache does not contain exactly six tasks")

    anchor_payload = torch.load(BASELINE_ANCHOR_CACHE, map_location="cpu", weights_only=True)
    if (
        anchor_payload["manifest_hash"] != SOURCE_MANIFEST_HASH
        or anchor_payload["checkpoint_hash"] != baseline_hash
    ):
        raise RuntimeError("Frozen baseline anchor cache identity mismatch")
    baseline_anchors = anchor_payload["anchors"].float()
    baseline_class_ids = anchor_payload["class_ids"].long()
    baseline_anchor_tasks = source_inference.anchor_class_to_task(
        source_manifest, baseline_class_ids.tolist()
    )
    training_class_ids = torch.tensor(source_manifest.training_class_ids, dtype=torch.long)
    proto_anchors = proto_head.normalized_prototypes().detach().cpu()[training_class_ids]
    proto_anchor_tasks = source_inference.anchor_class_to_task(
        source_manifest, training_class_ids.tolist()
    )

    records = list(manifest.inference_records)
    baseline_features, baseline_cache = _extract_or_load_features(
        name="baseline",
        model=baseline_model,
        records=records,
        text_features=text_features,
        device=device,
        batch_size=batch_size,
        workers=workers,
        manifest_hash=manifest.manifest_hash,
        checkpoint_hash=baseline_hash,
        reuse=reuse,
    )
    proto_features, proto_cache = _extract_or_load_features(
        name="proto_cam",
        model=proto_model,
        records=records,
        text_features=text_features,
        device=device,
        batch_size=batch_size,
        workers=workers,
        manifest_hash=manifest.manifest_hash,
        checkpoint_hash=proto_hash,
        reuse=reuse,
    )

    score_paths: dict[str, dict[str, Path]] = {scope: {} for scope in SCOPES}
    score_hashes: dict[str, dict[str, str]] = {scope: {} for scope in SCOPES}
    adaptation_seconds = {}
    for scope in SCOPES:
        query_ids = {
            row.sample_id
            for row in records
            if row.scope == scope and row.retrieval_role == "query"
        }
        gallery_ids = {
            row.sample_id
            for row in records
            if row.scope == scope and row.retrieval_role == "gallery"
        }
        baseline_query = _slice_batch(baseline_features, query_ids)
        baseline_gallery = _slice_batch(baseline_features, gallery_ids)
        proto_query = _slice_batch(proto_features, query_ids)
        proto_gallery = _slice_batch(proto_features, gallery_ids)
        stata_query, stata_gallery, baseline_seconds = _adapt_batches(
            baseline_query,
            baseline_gallery,
            baseline_anchors,
            baseline_anchor_tasks,
            baseline_config,
            device,
        )
        full_query, full_gallery, proto_seconds = _adapt_batches(
            proto_query,
            proto_gallery,
            proto_anchors,
            proto_anchor_tasks,
            proto_config,
            device,
        )
        adaptation_seconds[scope] = {
            "stata": baseline_seconds,
            "proto_cam_stata": proto_seconds,
        }
        batches = {
            "baseline": (baseline_query, baseline_gallery),
            "proto_cam": (proto_query, proto_gallery),
            "stata": (stata_query, stata_gallery),
            "proto_cam_stata": (full_query, full_gallery),
        }
        for variant, (query, gallery) in batches.items():
            path, score_hash = _save_scores(
                scope, variant, query, gallery, manifest.manifest_hash
            )
            score_paths[scope][variant] = path
            score_hashes[scope][variant] = score_hash

    # The target label file is deliberately opened only after all eight label-free
    # score artifacts have been persisted and committed by SHA-256.
    labeled_manifest = load_target_manifest(seed, load_labels=True)
    if labeled_manifest.manifest_hash != manifest.manifest_hash:
        raise RuntimeError("Target labels do not match the inference manifest")
    labels_by_id = labeled_manifest.labels_by_id()
    metrics_by_scope = {}
    evaluator_diagnostics = {}
    for scope in SCOPES:
        metrics_by_scope[scope] = {}
        evaluator_diagnostics[scope] = {}
        for variant in VARIANTS:
            metrics, diagnostics = evaluate_score_artifact(
                score_paths[scope][variant], labels_by_id
            )
            metrics_by_scope[scope][variant] = metrics
            evaluator_diagnostics[scope][variant] = diagnostics

    dataset_after = selected_dataset_digest(manifest.inference_records)
    if dataset_before != dataset_after:
        raise RuntimeError("Selected target data changed during evaluation")
    source_hashes_after = verify_source_assets()
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("A frozen source asset changed during evaluation")

    result_dir = RESULT_DIR / f"seed_{seed}"
    _atomic_json(result_dir / "summary.json", metrics_by_scope["shared84"])
    _atomic_json(RESULT_DIR / "summary.json", metrics_by_scope["shared84"])
    _atomic_json(RESULT_DIR / "unseen_13_audit.json", metrics_by_scope["novel13"])
    _write_metrics_csv(result_dir / "metrics.csv", metrics_by_scope["shared84"])
    audit = {
        "seed": seed,
        "target_manifest_hash": manifest.manifest_hash,
        "target_dataset_digest_before_after": dataset_before,
        "source_assets": source_hashes_before,
        "source_checkpoint_protocol_hashes": {
            "baseline": baseline_payload["training_protocol_hash"],
            "proto_cam": proto_payload["training_protocol_hash"],
        },
        "frozen_stata_configs": {
            "baseline": baseline_config.to_dict(),
            "proto_cam": proto_config.to_dict(),
        },
        "feature_caches": {
            "baseline": str(baseline_cache),
            "proto_cam": str(proto_cache),
        },
        "score_hashes": score_hashes,
        "adaptation_seconds": adaptation_seconds,
        "evaluator": evaluator_diagnostics,
        "training_performed": False,
        "target_labels_loaded_after_score_commitments": True,
    }
    _atomic_json(result_dir / "protocol_audit.json", audit)
    return {
        "summary": str(RESULT_DIR / "summary.json"),
        "unseen_audit": str(RESULT_DIR / "unseen_13_audit.json"),
        "manifest_hash": manifest.manifest_hash,
    }

