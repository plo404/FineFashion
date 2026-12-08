"""Portable paths and integrity checks shared by the isolated dataset workers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

RELEASE_ROOT = Path(__file__).resolve().parent
DATASETS = ("core", "cap", "inshop", "aircraft", "cub", "transfer")


def settings() -> dict:
    value = os.environ.get("PROSTAT_SETTINGS")
    if not value:
        raise RuntimeError("Use the release run.py entry point; runtime paths are required.")
    return json.loads(value)


def output_root(dataset: str) -> Path:
    cfg = settings()
    # Transfer imports the bundled Core code under an isolated package name.
    if dataset == "core" and cfg["dataset"] == "transfer":
        return Path(cfg["source_run"])
    return Path(cfg["output_dir"])


def data_root(dataset: str) -> Path:
    cfg = settings()
    if dataset == "core" and cfg["dataset"] == "transfer":
        return Path(cfg["core_root"])
    return Path(cfg["data_root"])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def contained_file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing asset or path escapes its run directory: {relative}")
    return path


def validate_paths(cfg: dict) -> None:
    """Reject overlap in either direction; all inputs are read-only assets."""
    output = Path(cfg["output_dir"])
    readonly = [Path(cfg["data_root"]), RELEASE_ROOT]
    if cfg["dataset"] == "transfer":
        readonly.extend((Path(cfg["source_run"]), Path(cfg["core_root"])))
    for root in readonly:
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError(f"Output and read-only input/source must be disjoint: {output}, {root}")


def bind_run(cfg: dict) -> None:
    """Refuse reuse after changing datasets, code, or execution-relevant settings.

    Per-backend manifests bind individual images and annotations; checkpoint
    loaders additionally bind architecture, training recipe and source weights.
    This outer receipt protects against accidentally mixing unrelated runs.
    """
    files = sorted(RELEASE_ROOT.rglob("*.py"))
    code = hashlib.sha256()
    for path in files:
        if "__pycache__" not in path.parts:
            code.update(str(path.relative_to(RELEASE_ROOT)).encode())
            code.update(path.read_bytes())
    identity = {key: cfg[key] for key in ("dataset", "data_root", "core_root", "source_run",
                 "workers", "micro_batch_size", "low_memory", "no_pretrained")}
    identity.update(release="0.1.0-local-preparation", seed=42, code_sha256=code.hexdigest())
    path = Path(cfg["output_dir"]) / "run_identity.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Run identity changed. Use a new output directory; incompatible reuse is forbidden.")
    else:
        if any(Path(cfg["output_dir"]).glob("checkpoints/**/*.tar")):
            raise ValueError("Existing checkpoints have no release identity receipt.")
        atomic_json(path, identity)


def worker_args():
    from types import SimpleNamespace
    cfg = settings()
    return SimpleNamespace(**cfg, seed=42, num_workers=cfg["workers"],
                           inference_batch_size=32)


def require_file(path: Path) -> Path:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Required run asset is missing: {path}. Run the train stage first.")
    return Path(path)
