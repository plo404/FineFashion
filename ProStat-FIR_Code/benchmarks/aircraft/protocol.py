#!/usr/bin/env python3
"""Official FGVC-Aircraft classification protocol with retrieval diagnostics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from advanced_core.config import (
    CHECKPOINT_DIR, DATASET_NAME, DATASET_ROOT, LOG_DIR, MANIFEST_DIR,
    RESULT_DIR, StatAConfig, TrainConfig, ensure_output_path,
)
from advanced_core.data import Manifest, build_manifest, load_manifest, save_manifest, split_summary
from advanced_core.inference import (
    FeatureBatch, LAYER3_ARCHITECTURE, anchor_class_to_task,
    cache_training_anchors, checkpoint_fingerprint, cosine_scores,
    evaluate_scores, extract_features, extract_training_features,
    load_checkpoint, load_or_build_text_features,
)
from advanced_core.proto_cam import ProtoCAMHead
from advanced_core.retrieval_metrics import evaluate_classification, paired_classification_statistics
from advanced_core.stata_tta import StatATTA
from advanced_core.train_engine import run_training


PROTOCOL_NAME = "public_fgic_448_classification_v1"
VARIANTS = ("baseline", "proto_cam")


def logger() -> logging.Logger:
    path = ensure_output_path(LOG_DIR / f"run_standard_{time.strftime('%Y%m%d_%H%M%S')}.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    output = logging.getLogger(f"fgvc_standard_{id(path)}")
    output.setLevel(logging.INFO)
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


def dataset_digest(manifest: Manifest) -> str:
    digest = hashlib.sha256()
    for row in sorted(manifest.records, key=lambda item: item.sample_id):
        actual = sha256_file(Path(row.path))
        if actual != row.content_hash:
            raise RuntimeError(f"Dataset image changed: {row.path}")
        digest.update(row.sample_id.encode())
        digest.update(actual.encode())
    for relative, expected in manifest.annotation_hashes:
        path = Path(manifest.dataset_root) / relative
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Official annotation changed: {path}")
        digest.update(actual.encode())
    return digest.hexdigest()


def manifest_for(protocol: str) -> Manifest:
    path = MANIFEST_DIR / f"{protocol}_seed42.json"
    if not path.exists():
        save_manifest(build_manifest(DATASET_ROOT, 42, protocol), path)
    manifest = load_manifest(path)
    if manifest.protocol != protocol:
        raise ValueError(f"Wrong manifest protocol: {path}")
    return manifest


def checkpoint_for(variant, phase, manifest, config, device, reuse) -> Path:
    path = CHECKPOINT_DIR / "classification_standard" / phase / variant / "seed_42" / "model_best.pth.tar"
    if reuse and path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        expected = {
            "variant": variant, "manifest_hash": manifest.manifest_hash,
            "manifest_protocol": manifest.protocol, "train_config": config.to_dict(),
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Refusing incompatible checkpoint: {path}")
        if payload.get("training_protocol", {}).get("name") != PROTOCOL_NAME:
            raise ValueError(f"Refusing legacy checkpoint: {path}")
        return path
    return run_training(
        manifest, config, device, variant=variant, run_name="seed_42",
        checkpoint_namespace=f"classification_standard/{phase}", checkpoint_mode="final_epoch",
    )


def head_logits(head, features, tasks, device):
    with torch.inference_mode():
        values = features.to(device)
        if isinstance(head, ProtoCAMHead):
            output = head(values, torch.as_tensor(tasks, dtype=torch.long, device=device))
        else:
            output = head(values)
    return output.cpu()


def anchors_for(model, head, manifest, checkpoint, text, config, device):
    if isinstance(head, ProtoCAMHead):
        ids = torch.tensor(manifest.training_class_ids, dtype=torch.long)
        return head.normalized_prototypes().detach().cpu()[ids], anchor_class_to_task(manifest, ids.tolist()), None
    training = extract_training_features(
        model, manifest.select("train"), text, device, config.batch_size, config.num_workers,
    )
    anchors, ids, cache = cache_training_anchors(training, manifest, checkpoint)
    return anchors, anchor_class_to_task(manifest, ids.tolist()), cache


def select_rho(model, head, manifest, checkpoint, text, config, device):
    validation = extract_features(
        model, manifest.inference_select("val"), text, device,
        config.batch_size, config.num_workers, head,
    )
    anchors, anchor_tasks, cache = anchors_for(model, head, manifest, checkpoint, text, config, device)
    base = StatAConfig(refinement_weight=0.0)
    tasks = torch.tensor(validation.supercat_ids, dtype=torch.long, device=device)
    state = StatATTA(base).adapt(validation.features.to(device), anchors.to(device), tasks, anchor_tasks.to(device))
    centers = state.posteriors @ state.adapted_means
    by_id = manifest.by_id()
    targets = [by_id[item].class_id for item in validation.sample_ids]
    trials = []
    for rho in (0.0, 0.05, 0.1, 0.2):
        refined = F.normalize((1.0 - rho) * validation.features.to(device) + rho * centers, dim=1)
        logits = head_logits(head, refined.cpu(), validation.supercat_ids, device)
        report = evaluate_classification(logits.numpy(), targets, manifest.class_names)
        trials.append({
            "rho": rho,
            "validation_mean_per_class_accuracy": report["mean_per_class_accuracy"],
            "validation_top1_accuracy": report["top1_accuracy"],
        })
    chosen = max(trials, key=lambda row: (row["validation_mean_per_class_accuracy"], row["validation_top1_accuracy"], -row["rho"]))
    return replace(base, refinement_weight=chosen["rho"]), trials, cache


def slice_batch(batch, indices):
    positions = torch.as_tensor(indices, dtype=torch.long)
    return FeatureBatch(
        batch.features[positions], tuple(batch.sample_ids[i] for i in indices),
        tuple(batch.supercat_ids[i] for i in indices), 0.0,
        batch.logits[positions] if batch.logits is not None else None,
    )


def retrieval_report(features, ids, tasks, manifest):
    by_id = manifest.by_id()
    query_indices = [i for i, item in enumerate(ids) if by_id[item].retrieval_role == "query"]
    gallery_indices = [i for i, item in enumerate(ids) if by_id[item].retrieval_role == "gallery"]
    batch = FeatureBatch(features.cpu(), tuple(ids), tuple(tasks), 0.0, None)
    query, gallery = slice_batch(batch, query_indices), slice_batch(batch, gallery_indices)
    return cosine_scores(query.features, gallery.features), query, gallery


def save_artifact(path, batch, refined, logits, scores, query, gallery, manifest):
    path = ensure_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_ids": batch.sample_ids, "supercategory_ids": batch.supercat_ids,
        "features": batch.features.float().cpu(), "refined_features": refined.float().cpu(),
        "logits": logits.float().cpu(), "retrieval_scores": scores.float().cpu(),
        "query_ids": query.sample_ids, "gallery_ids": gallery.sample_ids,
        "manifest_hash": manifest.manifest_hash,
    }
    tensor_bytes = b"".join(payload[key].contiguous().numpy().tobytes() for key in ("features", "refined_features", "logits", "retrieval_scores"))
    payload["tensor_sha256"] = hashlib.sha256(tensor_bytes).hexdigest()
    torch.save(payload, path)
    return {"path": str(path), "sha256": sha256_file(path), "tensor_sha256": payload["tensor_sha256"]}


def save_csv(path, classification, retrieval):
    fields = ["variant", "scope", "top1_accuracy", "top5_accuracy", "mean_per_class_accuracy", "mAP", "macro_mAP", "recall_at_1", "recall_at_5", "recall_at_10"]
    with ensure_output_path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, report in classification.items():
            class_row = {key: value for key, value in report.items() if key in fields}
            sections = [("overall", retrieval[name]["overall"]), *retrieval[name].get("per_supercategory", {}).items()]
            for scope, section in sections:
                retrieval_row = {key: value for key, value in section.items() if key in fields}
                writer.writerow({"variant": name, "scope": scope, **class_row, **retrieval_row})




def run(args):
    log = logger()
    device = torch.device(args.device)
    development = manifest_for("classification_development")
    final = manifest_for("classification_final")
    before = dataset_digest(final)
    config = TrainConfig(
        seed=42, epochs=20, batch_size=32, micro_batch_size=args.micro_batch_size,
        num_workers=args.num_workers, num_triplets=5000, negative_scope="global",
        learning_rate=1e-4, classifier_learning_rate=1e-3, temperature=0.1,
        classification_loss_weight=1.0, proto_compact_weight=0.05,
        proto_label_smoothing=0.1, pretrained_backbone=not args.no_pretrained,
    )
    text = load_or_build_text_features(device)
    from release_runtime import atomic_json, require_file
    from advanced_core.config import config_hash
    development_checkpoints = {
        name: CHECKPOINT_DIR / "classification_standard/development" / name / "seed_42/model_best.pth.tar"
        for name in VARIANTS
    }
    result_dir = ensure_output_path(RESULT_DIR / "classification_standard/seed_42")
    artifact_dir = result_dir / "artifacts"
    result_dir.mkdir(parents=True, exist_ok=True)
    selection_path = result_dir / "frozen_validation_selection.json"
    if args.stage in ("all", "train"):
        selections = {}
        for name in VARIANTS:
            checkpoint = checkpoint_for(name, "development", development, config, device, args.reuse)
            model, head, _ = load_checkpoint(checkpoint, development, device, with_head=True)
            selected, trials, _ = select_rho(model, head, development, checkpoint, text, config, device)
            selections[name] = {"config": selected, "trials": trials}
            del model, head
        selection_payload = {
            "selection_source": "official_validation_only", "test_accessed": False,
            "development_manifest_hash": development.manifest_hash,
            "development_checkpoints": {name: sha256_file(file) for name, file in development_checkpoints.items()},
            "train_config": config.to_dict(),
            **{name: {"selected": item["config"].to_dict(), "trials": item["trials"]} for name, item in selections.items()},
        }
        selection_payload["selection_hash"] = config_hash(selection_payload)
        atomic_json(selection_path, selection_payload)
    else:
        frozen = json.loads(require_file(selection_path).read_text())
        fingerprint = frozen.pop("selection_hash", None)
        if (config_hash(frozen) != fingerprint or frozen.get("test_accessed") is not False
                or frozen.get("selection_source") != "official_validation_only"
                or frozen.get("development_manifest_hash") != development.manifest_hash
                or frozen.get("train_config") != config.to_dict()
                or frozen.get("development_checkpoints") != {name:sha256_file(require_file(file)) for name,file in development_checkpoints.items()}):
            raise ValueError("Validation selection has changed or belongs to a different run.")
        selections = {name: {"config": StatAConfig(**frozen[name]["selected"])} for name in VARIANTS}
    final_checkpoints = {}
    for name in VARIANTS:
        if args.stage == "evaluate":
            require_file(CHECKPOINT_DIR / "classification_standard/final" / name / "seed_42/model_best.pth.tar")
        final_checkpoints[name] = checkpoint_for(name, "final", final, config, device,
                                               args.reuse or args.stage == "evaluate")
    if args.stage == "train":
        return {"checkpoints": {name:str(path) for name,path in final_checkpoints.items()}}
    loaded = {name: load_checkpoint(path, final, device, with_head=True) for name, path in final_checkpoints.items()}
    initial_hashes = {payload["initial_model_hash"] for _, _, payload in loaded.values()}
    plan_hashes = {tuple(payload["triplet_plan_hashes"]) for _, _, payload in loaded.values()}
    if len(initial_hashes) != 1 or len(plan_hashes) != 1:
        raise RuntimeError("Paired variants did not share initialization and triplet plans")
    records = final.inference_select("test")
    batches = {name: extract_features(model, records, text, device, 32, args.num_workers, head) for name, (model, head, _) in loaded.items()}
    refined = {name: batch.features for name, batch in batches.items()}
    for source in ("baseline", "proto_cam"):
        model, head, _ = loaded[source]
        anchors, anchor_tasks, _ = anchors_for(model, head, final, final_checkpoints[source], text, config, device)
        tasks = torch.tensor(batches[source].supercat_ids, dtype=torch.long, device=device)
        state = StatATTA(selections[source]["config"]).adapt(batches[source].features.to(device), anchors.to(device), tasks, anchor_tasks.to(device))
        refined["stata" if source == "baseline" else "proto_cam_stata"] = state.refined_features.cpu()
    outputs = {
        "baseline": (batches["baseline"], refined["baseline"], loaded["baseline"][1]),
        "proto_cam": (batches["proto_cam"], refined["proto_cam"], loaded["proto_cam"][1]),
        "stata": (batches["baseline"], refined["stata"], loaded["baseline"][1]),
        "proto_cam_stata": (batches["proto_cam"], refined["proto_cam_stata"], loaded["proto_cam"][1]),
    }
    artifacts, logits_by_name, retrieval_specs = {}, {}, {}
    for name, (batch, features, head) in outputs.items():
        logits = head_logits(head, features, batch.supercat_ids, device)
        scores, query, gallery = retrieval_report(features, batch.sample_ids, batch.supercat_ids, final)
        artifacts[name] = save_artifact(artifact_dir / f"{name}.pt", batch, features, logits, scores, query, gallery, final)
        logits_by_name[name] = logits.numpy()
        retrieval_specs[name] = (scores, query, gallery)

    # Test truth is loaded only after all score-producing artifacts are frozen.
    by_id = final.by_id()
    targets = [by_id[item].class_id for item in batches["baseline"].sample_ids]
    classification = {name: evaluate_classification(values, targets, final.class_names) for name, values in logits_by_name.items()}
    retrieval = {name: evaluate_scores(scores, query, gallery, final) for name, (scores, query, gallery) in retrieval_specs.items()}
    comparisons = {
        "proto_cam_minus_baseline": ("baseline", "proto_cam"),
        "stata_minus_baseline": ("baseline", "stata"),
        "full_minus_proto_cam": ("proto_cam", "proto_cam_stata"),
    }
    statistics = {name: paired_classification_statistics(logits_by_name[ref], logits_by_name[cand], targets) for name, (ref, cand) in comparisons.items()}
    payload = {
        "protocol": "classification_standard", "dataset": split_summary(final),
        "development_manifest_hash": development.manifest_hash, "seed": 42,
        "primary_metric": "mean_per_class_accuracy",
        "secondary_classification_metrics": ["top1_accuracy", "top5_accuracy"],
        "architecture": LAYER3_ARCHITECTURE, "training": config.to_dict(),
        "classification": classification, "retrieval_secondary": retrieval,
        "paired_statistics": statistics,
        "stata_configs": {name: selections[name]["config"].to_dict() for name in selections},
        "checkpoints": {name: {"path": str(path), "sha256": checkpoint_fingerprint(path)} for name, path in final_checkpoints.items()},
        "artifacts_created_before_test_labels": artifacts,
        "paired_training_audit": {"initial_model_hash": next(iter(initial_hashes)), "triplet_plans_identical": True},
        "single_seed_limitation": True,
    }
    (result_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    save_csv(result_dir / "metrics.csv", classification, retrieval)
    root = {"dataset": DATASET_NAME, "standard_classification": payload}
    (RESULT_DIR / "summary.json").write_text(json.dumps(root, ensure_ascii=False, indent=2), encoding="utf-8")
    if before != dataset_digest(final):
        raise RuntimeError("Dataset changed during experiment")
    log.info("complete result=%s", result_dir / "summary.json")
    return root




