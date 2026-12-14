"""Official train/validation development, frozen selection, train+val final fit."""
from backend_common import start


def main():
    if not start():
        return
    from release_runtime import worker_args
    import protocol as p
    args = worker_args()
    for phase in ("classification_development", "classification_final"):
        p.manifest_for(phase)
    if args.stage != "prepare":
        p.run(args)


if __name__ == "__main__":
    main()
