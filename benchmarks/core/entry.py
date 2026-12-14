"""FineFashion-Core: independent 20-epoch training, validation-only StatA selection."""
from backend_common import start


def main():
    if not start():
        return
    import torch
    from backend_common import assert_device
    from release_runtime import worker_args, require_file, atomic_json, sha256_file
    import protocol as p
    from advanced_core.config import TrainConfig, MANIFEST_DIR, CHECKPOINT_DIR, RESULT_DIR, PROJECT_DIR, ARTIFACT_DIR
    from advanced_core.inference import save_json_result
    args = worker_args()
    device = torch.device(args.device)
    path = MANIFEST_DIR / "strict_split_seed42.json"
    manifest = p._load_or_create_manifest(path)
    if args.stage == "prepare":
        return
    assert_device(device)
    config = TrainConfig(seed=42, temperature=0.1, num_workers=args.workers,
                         pretrained_backbone=not args.no_pretrained)
    checkpoints = {name: CHECKPOINT_DIR / name / "seed_42/model_best.pth.tar"
                   for name in ("baseline", "proto_cam")}
    before = p.verify_dataset(manifest)
    if args.stage in ("all", "train"):
        for name in checkpoints:
            checkpoints[name] = p._checkpoint_for(name, 42, manifest, config, device, args.reuse)
    if args.stage in ("all", "evaluate"):
        for checkpoint in checkpoints.values():
            require_file(checkpoint)
            p._require_completed_training(checkpoint, manifest, config)
        # This routine selects rho using validation ONLY, then freezes all four
        # label-free test score matrices before the evaluator accesses test truth.
        result = p.evaluate_seed(42, manifest, checkpoints["baseline"], checkpoints["proto_cam"],
                                 device, 32, args.workers)
        save_json_result(RESULT_DIR / "summary.json", p._aggregate([result], before))
        assets = {"manifest": path, "baseline": checkpoints["baseline"],
                  "proto_cam": checkpoints["proto_cam"],
                  "text": ARTIFACT_DIR / "clip_text_features.pt",
                  "baseline_anchors": __import__("pathlib").Path(result["baseline_anchor_cache"]),
                  "baseline_selection": RESULT_DIR / "seed_42/selection_baseline_stata.json",
                  "proto_selection": RESULT_DIR / "seed_42/selection_proto_cam_stata.json"}
        # Transfer consumes this run-specific receipt; no author's private hashes
        # or historical test-selected settings are embedded in released sources.
        atomic_json(PROJECT_DIR / "core_transfer_assets.json", {
            "version": 1, "manifest_hash": manifest.manifest_hash,
            "assets": {name: {"relative_path": str(file.relative_to(PROJECT_DIR)),
                              "sha256": sha256_file(require_file(file))}
                       for name, file in assets.items()}})
    if p.verify_dataset(manifest) != before:
        raise RuntimeError("Read-only dataset integrity check failed.")


if __name__ == "__main__":
    main()
