"""Six task networks, train-only prototype initialization, global validation epoch."""
from backend_common import start


def assemble_epoch(folder, epoch, source_hash):
    """A candidate may be selected only after ALL six tasks finish 20 epochs."""
    import torch
    from advanced_core.train_engine import _atomic_torch_save
    keys = ("task_model_states", "task_head_states", "task_auxiliary_states", "task_training_states",
            "task_head_types", "task_triplet_plan_hashes", "task_initial_model_hashes",
            "task_initial_head_hashes", "task_diagnostics")
    payload = None
    for task in range(6):
        final = torch.load(folder / f"epoch_20/task_{task}.pt", map_location="cpu", weights_only=False)
        part = final if epoch == 20 else torch.load(folder / f"epoch_{epoch}/task_{task}.pt", map_location="cpu", weights_only=False)
        if final["epoch"] != 20 or final.get("training_incomplete"):
            raise ValueError("The full training budget must finish before checkpoint selection.")
        if part["source_checkpoint_sha256"] != source_hash or part["epoch"] != epoch:
            raise ValueError("Fine-tuning snapshot identity mismatch.")
        if payload is None:
            payload = {key: value for key, value in part.items() if key not in keys}
            payload.update({key: {} for key in keys})
        if payload["training_protocol_hash"] != part["training_protocol_hash"]:
            raise ValueError("Task protocols disagree.")
        for key in keys:
            payload[key].update(part[key])
        payload["task_triplet_plan_hashes"][str(task)] = final["task_triplet_plan_hashes"][str(task)]
    payload.update(ensemble_size=6, training_incomplete=False)
    return _atomic_torch_save(payload, folder / f"candidate_epoch_{epoch}.pth.tar")


def validation_metrics(ensemble, manifest, text, device, workers):
    from advanced_core.inference import extract_features, evaluate_frozen_outputs, build_score_matrices
    batch = extract_features(ensemble, manifest.inference_images("val"), text, device, 32, workers)
    return evaluate_frozen_outputs(batch, batch.logits, build_score_matrices(batch, batch.features), manifest)


def train_proto(manifest, args, device):
    from dataclasses import replace
    import shutil
    import torch
    from advanced_core.config import ARTIFACT_DIR, TrainConfig
    from advanced_core.experiment import checkpoint_path
    from advanced_core.inference import load_checkpoint, load_or_build_text_features, cache_training_anchors, checkpoint_fingerprint
    from advanced_core.train_engine import run_training, validate_final_epoch
    from release_runtime import atomic_json
    source = checkpoint_path("baseline")
    target = checkpoint_path("proto_cam")
    cfg = replace(TrainConfig(), learning_rate=1e-5, backbone_learning_rate=1e-5,
                  head_learning_rate=2e-5, prototype_learning_rate=1e-3,
                  prototype_loss_weight=0.025, prototype_margin=0., num_workers=args.workers,
                  activation_checkpointing=args.low_memory, pretrained_backbone=not args.no_pretrained)
    source_hash = checkpoint_fingerprint(source)
    if args.reuse and target.exists():
        payload = torch.load(target, map_location="cpu", weights_only=False)
        if (payload.get("train_config") != cfg.to_dict() or payload.get("source_checkpoint_sha256") != source_hash
                or payload.get("manifest_hash") != manifest.manifest_hash or not validate_final_epoch(payload)
                or payload.get("training_incomplete") or payload.get("ensemble_size") != 6):
            raise ValueError("Refusing incompatible CAP Proto reuse.")
        return target
    ensemble, _ = load_checkpoint(source, manifest, device)
    text = load_or_build_text_features(device)
    # Arithmetic training means initialize one direction per supervised class.
    # Neither validation labels nor target descriptors initialize the prototypes.
    anchors, _, _, _ = cache_training_anchors(ensemble, manifest, source, text, cfg, device)
    baseline = validation_metrics(ensemble, manifest, text, device, args.workers)
    del ensemble
    snapshots = ARTIFACT_DIR / "proto_training"
    snapshots.mkdir(parents=True, exist_ok=True)
    run_training(manifest, cfg, device, variant="proto_cam", warm_start=source,
                 initial_prototypes=anchors, snapshot_dir=snapshots,
                 output_path=snapshots / "completed_epoch20.pth.tar")
    rows, candidates = {}, {}
    for epoch in (5, 10, 15, 20):
        candidate = assemble_epoch(snapshots, epoch, source_hash)
        candidates[epoch] = candidate
        ensemble, _ = load_checkpoint(candidate, manifest, device)
        rows[epoch] = validation_metrics(ensemble, manifest, text, device, args.workers)
        del ensemble
    eligible = [(epoch, metrics) for epoch, metrics in rows.items()
                if metrics["average_macro_accuracy"] >= baseline["average_macro_accuracy"] - .002
                and metrics["mAP"] >= baseline["mAP"] - .002]
    epoch, _ = max(eligible or list(rows.items()), key=lambda pair: (
        pair[1]["average_top1_accuracy"], pair[1]["average_macro_accuracy"], pair[1]["mAP"], -pair[0]))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    shutil.copyfile(candidates[epoch], temporary)
    temporary.replace(target)
    atomic_json(ARTIFACT_DIR / "proto_epoch_selection.json", {
        "selection_source": "official_validation_only", "test_accessed": False,
        "selected_epoch": epoch, "epochs_trained": 20, "constraints_passed": bool(eligible),
        "validation": rows, "source_checkpoint_sha256": source_hash})
    return target


def main():
    if not start():
        return
    import torch
    from dataclasses import replace
    from backend_common import assert_device
    from release_runtime import worker_args, require_file
    from advanced_core.config import TrainConfig
    from advanced_core.data import verify_dataset_unchanged
    from advanced_core.experiment import (ensure_manifest, train_source, select_stata, checkpoint_path,
                                          evaluate_experiment, aggregate_results, EXPERIMENTS, load_selection)
    args = worker_args()
    manifest = ensure_manifest()
    if args.stage == "prepare":
        return
    device = torch.device(args.device)
    assert_device(device)
    verify_dataset_unchanged(manifest)
    if args.stage in ("all", "train"):
        cfg = replace(TrainConfig(), num_workers=args.workers, activation_checkpointing=args.low_memory,
                      pretrained_backbone=not args.no_pretrained)
        train_source("baseline", device, cfg, reuse=args.reuse)
        train_proto(manifest, args, device)
        # No historical candidate archive is read. Only this run's official
        # validation features/labels select the fixed feature-residual settings.
        for name in ("baseline", "proto_cam"):
            select_stata(name, device)
    if args.stage in ("all", "evaluate"):
        for name in ("baseline", "proto_cam"):
            require_file(checkpoint_path(name))
            load_selection(name, checkpoint_path(name), manifest)
        for variant in EXPERIMENTS:
            evaluate_experiment(variant, device)
        aggregate_results()
    verify_dataset_unchanged(manifest)


if __name__ == "__main__":
    main()
