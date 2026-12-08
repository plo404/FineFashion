"""CUB: separate development models freeze StatA before final-test evaluation."""
from backend_common import start


def main():
    if not start():
        return
    import torch
    import protocol as p
    from backend_common import assert_device
    from release_runtime import worker_args, require_file
    args = worker_args()
    device = torch.device(args.device)
    assert_device(device)
    # Both phases preserve the official held-out test split. Only the development
    # model's source-training subset is reduced to create a validation partition.
    for phase in ("development", "final"):
        p.manifest_for(phase)
    if args.stage == "prepare":
        return
    log = p.logger()
    if args.stage in ("all", "train"):
        for phase in ("development", "final"):
            p.train_baseline(phase, args, device, log)
            p.train_proto(phase, args, device, log)
        p.select_both(args, device, log)
    if args.stage in ("all", "evaluate"):
        for name in ("baseline", "proto_cam"):
            require_file(p.selection_path(name))
            require_file(p.checkpoint_path("final", name))
        p.evaluate(args, device, log)


if __name__ == "__main__":
    main()
