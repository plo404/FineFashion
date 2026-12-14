from __future__ import annotations

import hashlib
from pathlib import Path


import json
from release_runtime import RELEASE_ROOT, output_root, data_root, settings, contained_file, sha256_file as _receipt_sha256

PROJECT_DIR = output_root("transfer")
TARGET_DATASET_ROOT = data_root("transfer")
CORE_DATASET_ROOT = data_root("core")
SOURCE_ADAPTER = RELEASE_ROOT / "benchmarks/core"
SOURCE_RUN = Path(settings()["source_run"])
MANIFEST_DIR = PROJECT_DIR / "manifests"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
RESULT_DIR = PROJECT_DIR / "results"
LOG_DIR = PROJECT_DIR / "logs"
_receipt_path = contained_file(SOURCE_RUN, "core_transfer_assets.json")
_receipt = json.loads(_receipt_path.read_text(encoding="utf8"))
_identity = json.loads(contained_file(SOURCE_RUN, "run_identity.json").read_text())
if _receipt.get("version") != 1 or _identity.get("dataset") != "core" or Path(_identity["data_root"]) != CORE_DATASET_ROOT:
    raise ValueError("Transfer requires a compatible release Core run and its original read-only data root.")
_assets = _receipt["assets"]
def _asset(name):
    return contained_file(SOURCE_RUN, _assets[name]["relative_path"])
SOURCE_MANIFEST = _asset("manifest")
BASELINE_CHECKPOINT = _asset("baseline")
PROTO_CHECKPOINT = _asset("proto_cam")
TEXT_FEATURE_CACHE = _asset("text")
BASELINE_ANCHOR_CACHE = _asset("baseline_anchors")
BASELINE_SELECTION = _asset("baseline_selection")
PROTO_SELECTION = _asset("proto_selection")
EXPECTED_SOURCE_HASHES = {_asset(name): item["sha256"] for name,item in _assets.items()}
EXPECTED_SOURCE_HASHES[_receipt_path] = _receipt_sha256(_receipt_path)
_identity_path = SOURCE_RUN / "run_identity.json"
EXPECTED_SOURCE_HASHES[_identity_path] = _receipt_sha256(_identity_path)
SOURCE_MANIFEST_HASH = _receipt["manifest_hash"]

PROTOCOL_VERSION = "finefashion130k_transfer_v1"
PREPROCESSING_ID = "resize224_centercrop224_imagenet_norm_source_clip_prompts"

SUPER_CATEGORIES = (
    (0, "上衣超类", ("品类", "上衣超类")),
    (1, "裤子超类", ("品类", "裤子超类")),
    (2, "裙子超类", ("品类", "裙子超类")),
    (3, "领型", ("属性", "领型(Collar_Type)")),
    (4, "肩袖型", ("属性", "肩袖型")),
    (5, "袖口型", ("属性", "袖口型")),
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

EXPECTED_COUNTS = {
    "raw_six_task_records": 101590,
    "raw_classes": 97,
    "core_unique_contents": 5153,
    "core_overlap_records": 5452,
    "conflicting_content_groups": 596,
    "candidate_records": 94433,
    "candidate_content_groups": 94272,
    "test_records": 18865,
    "test_content_groups": 18831,
    "shared_query": 3267,
    "shared_gallery": 13205,
    "novel_query": 448,
    "novel_gallery": 1945,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_output_path(path: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    try:
        resolved.relative_to(PROJECT_DIR)
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside transfer adapter: {resolved}") from exc
    for readonly in (TARGET_DATASET_ROOT, CORE_DATASET_ROOT, SOURCE_ADAPTER, SOURCE_RUN):
        try:
            resolved.relative_to(readonly)
        except ValueError:
            continue
        raise ValueError(f"Refusing to write inside read-only source: {resolved}")
    return resolved


def prepare_output_dirs() -> None:
    for path in (MANIFEST_DIR, ARTIFACT_DIR, RESULT_DIR, LOG_DIR):
        ensure_output_path(path).mkdir(parents=True, exist_ok=True)


def verify_source_assets() -> dict[str, str]:
    actual = {}
    for path, expected in EXPECTED_SOURCE_HASHES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen source asset is missing: {path}")
        value = sha256_file(path)
        if value != expected:
            raise RuntimeError(
                f"Frozen source asset changed: {path}\nexpected={expected}\nactual={value}"
            )
        actual[str(path)] = value
    return actual
