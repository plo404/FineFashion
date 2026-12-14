#!/usr/bin/env python3
"""One CLI, six isolated backends; never import competing advanced_core packages."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from release_runtime import DATASETS, RELEASE_ROOT, validate_paths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--core-root", type=Path, help="Read-only Core images, transfer only")
    parser.add_argument("--source-run", type=Path, help="Completed release Core run, transfer only")
    parser.add_argument("--stage", choices=("prepare", "train", "evaluate", "all"), default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=None,
                        help="Preserve each backend's normal physical batch unless explicitly changed")
    parser.add_argument("--low-memory", action="store_true",
                        help="Enable the existing CUB/CAP activation checkpoint implementation")
    parser.add_argument("--reuse", action="store_true", help="Reuse only identity-compatible assets")
    parser.add_argument("--no-pretrained", action="store_true", help="Synthetic/debug initialization only")
    parser.add_argument("--check-only", action="store_true", help="Validate paths/layout without scanning images or training")
    args = parser.parse_args(argv)
    if args.dataset == "transfer":
        if args.stage == "train":
            parser.error("Transfer never trains: choose prepare, evaluate or all.")
        if args.core_root is None or args.source_run is None:
            parser.error("Transfer requires --core-root and --source-run.")
    elif args.core_root is not None or args.source_run is not None:
        parser.error("--core-root and --source-run are transfer-only arguments.")
    if args.workers < 0 or (args.micro_batch_size is not None and args.micro_batch_size < 1):
        parser.error("Worker count and physical batch must be non-negative/positive.")
    if args.dataset in ("core", "cap") and args.micro_batch_size is not None:
        parser.error("Core/CAP use the original physical batch 32; no CLI microbatch substitution.")
    if args.low_memory and args.dataset not in ("cap", "cub"):
        parser.error("--low-memory is implemented only by CAP/CUB; no silent changes to other recipes.")
    return args


def configuration(args):
    cfg = vars(args).copy()
    for key in ("data_root", "output_dir", "core_root", "source_run"):
        cfg[key] = str(cfg[key].expanduser().resolve()) if cfg[key] is not None else None
    if cfg["micro_batch_size"] is None:
        cfg["micro_batch_size"] = {"inshop": 8, "aircraft": 4, "cub": 4}.get(args.dataset, 32)
    validate_paths(cfg)
    for key in ("data_root", "core_root", "source_run"):
        if cfg[key] is not None and not Path(cfg[key]).is_dir():
            raise FileNotFoundError(f"{key} directory does not exist: {cfg[key]}")
    return cfg


def main(argv=None):
    args = parse_args(argv)
    cfg = configuration(args)
    env = os.environ.copy()
    env["PROSTAT_SETTINGS"] = json.dumps(cfg)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(RELEASE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # Downloaded initialization assets are run-owned and are not released here.
    env["HF_HOME"] = str(Path(cfg["output_dir"]) / "cache" / "huggingface")
    env["TORCH_HOME"] = str(Path(cfg["output_dir"]) / "cache" / "torch")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["MPLCONFIGDIR"] = str(Path(cfg["output_dir"]) / "cache" / "unused_matplotlib")
    command = [sys.executable, str(RELEASE_ROOT / "benchmarks" / args.dataset / "entry.py")]
    return subprocess.run(command, cwd=RELEASE_ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
