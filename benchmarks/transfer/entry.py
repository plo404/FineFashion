"""Content-exclusive cross-scale evaluation; deliberately has no training branch."""
from backend_common import start


def main():
    if not start():
        return
    import torch
    from backend_common import assert_device
    from release_runtime import worker_args
    from advanced_core.config import verify_source_assets, prepare_output_dirs
    from advanced_core.runner import _load_or_build_target, run_transfer
    args = worker_args()
    if args.stage == "train":
        raise ValueError("The transfer backend cannot construct an optimizer or train on target data.")
    verify_source_assets()
    prepare_output_dirs()
    if args.stage == "prepare":
        _load_or_build_target(42, max(1, args.workers))
        return
    device = torch.device(args.device)
    assert_device(device)
    print(run_transfer(seed=42, device=device, batch_size=32, workers=args.workers,
                       hash_workers=max(1, args.workers), reuse=args.reuse))


if __name__ == "__main__":
    main()
