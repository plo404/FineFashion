"""Unseen-item retrieval; no test-item classifier or target-label optimization."""
from backend_common import start


def main():
    if not start():
        return
    from dataclasses import replace
    import torch
    from backend_common import assert_device
    from release_runtime import worker_args, require_file
    from inshop_core.config import ADAPTER_ROOT, Config
    from inshop_core.data import load_manifest
    from inshop_core.train_engine import train_model
    from inshop_core.workflow import run, _validated_existing
    args = worker_args()
    manifest = load_manifest()
    if args.stage == "prepare":
        return
    device = torch.device(args.device)
    assert_device(device)
    cfg = replace(Config(), num_workers=args.workers, micro_batch_size=args.micro_batch_size)
    # In-Shop has a closed-set TRAINING auxiliary head, but retrieval test IDs are
    # disjoint. Statistical anchors use unlabeled training clusters (128), never
    # the unseen test identities. rho and clustering settings are fixed a priori.
    if args.no_pretrained:
        raise ValueError("--no-pretrained is a synthetic-test option; In-Shop formal training requires ImageNet initialization.")
    if args.stage in ("all", "train"):
        baseline = ADAPTER_ROOT / "checkpoints/baseline/seed_42/model_final.pth.tar"
        for name in ("baseline", "proto_cam"):
            checkpoint = ADAPTER_ROOT / f"checkpoints/{name}/seed_42/model_final.pth.tar"
            if args.reuse and _validated_existing(checkpoint, manifest, cfg, name) is not None:
                continue
            train_model(manifest, cfg, device, variant=name, stage_path=checkpoint,
                        **({"baseline_path": baseline} if name == "proto_cam" else {}))
    if args.stage in ("all", "evaluate"):
        for name in ("baseline", "proto_cam"):
            require_file(ADAPTER_ROOT / f"checkpoints/{name}/seed_42/model_final.pth.tar")
        # reuse=True here is deliberate: evaluation may not start training.
        run(cfg, device, reuse=True)


if __name__ == "__main__":
    main()
