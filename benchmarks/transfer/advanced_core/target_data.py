from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from PIL import Image

from .config import (
    EXPECTED_COUNTS,
    IMAGE_EXTENSIONS,
    MANIFEST_DIR,
    PROTOCOL_VERSION,
    SOURCE_MANIFEST,
    SOURCE_MANIFEST_HASH,
    SUPER_CATEGORIES,
    TARGET_DATASET_ROOT,
    ensure_output_path,
    sha256_file,
)


@dataclass(frozen=True)
class InferenceRecord:
    sample_id: str
    path: str
    content_hash: str
    supercat_id: int
    supercat_name: str
    scope: str
    retrieval_role: str


@dataclass(frozen=True)
class LabelRecord:
    sample_id: str
    class_id: int
    class_name: str
    supercat_id: int
    supercat_name: str


@dataclass(frozen=True)
class TargetManifest:
    seed: int
    manifest_hash: str
    inference_records: tuple[InferenceRecord, ...]
    labels: tuple[LabelRecord, ...]
    audit: dict

    def inference_select(self, scope: str, role: str) -> list[InferenceRecord]:
        return [
            row
            for row in self.inference_records
            if row.scope == scope and row.retrieval_role == role
        ]

    def labels_by_id(self) -> dict[str, LabelRecord]:
        return {row.sample_id: row for row in self.labels}


def _canonical_json(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _stable_fraction(seed: int, namespace: str, value: str) -> float:
    raw = hashlib.sha256(f"{seed}|{namespace}|{value}".encode("utf-8")).digest()[:8]
    return int.from_bytes(raw, "big") / float(2**64)


def _source_taxonomy() -> tuple[dict[tuple[int, str], int], set[str]]:
    payload = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    if payload.get("manifest_hash") != SOURCE_MANIFEST_HASH:
        raise RuntimeError("Frozen source manifest hash field changed")
    mapping: dict[tuple[int, str], int] = {}
    core_hashes = set()
    for row in payload["records"]:
        key = (int(row["supercat_id"]), row["class_name"])
        previous = mapping.setdefault(key, int(row["class_id"]))
        if previous != int(row["class_id"]):
            raise RuntimeError(f"Inconsistent source class mapping: {key}")
        core_hashes.add(row["content_hash"])
    if len(mapping) != 84 or len(core_hashes) != EXPECTED_COUNTS["core_unique_contents"]:
        raise RuntimeError("Frozen Core taxonomy/content count is not the audited version")
    return mapping, core_hashes


def _scan_paths(root: Path) -> list[tuple[Path, int, str, str]]:
    rows = []
    for task_id, task_name, path_parts in SUPER_CATEGORIES:
        task_root = root.joinpath(*path_parts)
        if not task_root.is_dir():
            raise FileNotFoundError(f"Missing target task directory: {task_root}")
        for path in sorted(task_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append((path.resolve(), task_id, task_name, path.parent.name))
    return rows


def _hash_paths(
    rows: Sequence[tuple[Path, int, str, str]], workers: int
) -> list[tuple[str, Path, int, str, str]]:
    paths = [row[0] for row in rows]
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        hashes = list(pool.map(sha256_file, paths))
    return [
        (digest, path, task_id, task_name, class_name)
        for digest, (path, task_id, task_name, class_name) in zip(hashes, rows)
    ]


def _verify_readable(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            raise RuntimeError(f"Unreadable target image: {path}") from exc


def build_target_manifest(
    *, seed: int = 42, dataset_root: Path = TARGET_DATASET_ROOT, hash_workers: int = 8
) -> TargetManifest:
    if seed != 42:
        raise ValueError("This pre-registered transfer protocol is fixed to seed 42")
    root = Path(dataset_root).expanduser().resolve()
    if root != TARGET_DATASET_ROOT:
        raise ValueError(f"Expected audited target root {TARGET_DATASET_ROOT}, received {root}")
    source_mapping, core_hashes = _source_taxonomy()
    scanned = _hash_paths(_scan_paths(root), hash_workers)
    raw_classes = {(row[2], row[4]) for row in scanned}
    overlap_records = sum(row[0] in core_hashes for row in scanned)

    remaining = [row for row in scanned if row[0] not in core_hashes]
    group_task_labels: dict[str, dict[int, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for digest, _, task_id, _, class_name in remaining:
        group_task_labels[digest][task_id].add(class_name)
    conflicting_hashes = {
        digest
        for digest, task_labels in group_task_labels.items()
        if any(len(names) > 1 for names in task_labels.values())
    }

    canonical = {}
    for row in remaining:
        digest, path, task_id, task_name, class_name = row
        if digest in conflicting_hashes:
            continue
        key = (digest, task_id, class_name)
        if key not in canonical or str(path) < str(canonical[key][1]):
            canonical[key] = row
    candidates = sorted(canonical.values(), key=lambda row: (row[0], row[2], row[4], str(row[1])))

    novel_keys = sorted(
        {(row[2], row[4]) for row in candidates if (row[2], row[4]) not in source_mapping}
    )
    class_mapping = dict(source_mapping)
    for offset, key in enumerate(novel_keys, start=len(source_mapping)):
        class_mapping[key] = offset

    selected = [
        row
        for row in candidates
        if _stable_fraction(seed, "main-split", row[0]) >= 0.80
    ]
    inference_rows = []
    label_rows = []
    seen_ids = set()
    for digest, path, task_id, task_name, class_name in selected:
        relative = path.relative_to(root).as_posix()
        sample_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:24]
        if sample_id in seen_ids:
            raise RuntimeError(f"sample_id collision: {sample_id}")
        seen_ids.add(sample_id)
        scope = "shared84" if (task_id, class_name) in source_mapping else "novel13"
        role = (
            "query"
            if _stable_fraction(seed, "query-gallery", digest) < 0.20
            else "gallery"
        )
        inference_rows.append(
            InferenceRecord(
                sample_id=sample_id,
                path=str(path),
                content_hash=digest,
                supercat_id=task_id,
                supercat_name=task_name,
                scope=scope,
                retrieval_role=role,
            )
        )
        label_rows.append(
            LabelRecord(
                sample_id=sample_id,
                class_id=class_mapping[(task_id, class_name)],
                class_name=class_name,
                supercat_id=task_id,
                supercat_name=task_name,
            )
        )
    inference_rows.sort(key=lambda row: row.sample_id)
    label_rows.sort(key=lambda row: row.sample_id)
    _verify_readable(Path(row.path) for row in inference_rows)

    by_id = {row.sample_id: row for row in label_rows}
    for scope in ("shared84", "novel13"):
        query_classes = {
            by_id[row.sample_id].class_id
            for row in inference_rows
            if row.scope == scope and row.retrieval_role == "query"
        }
        gallery_classes = {
            by_id[row.sample_id].class_id
            for row in inference_rows
            if row.scope == scope and row.retrieval_role == "gallery"
        }
        expected_classes = 84 if scope == "shared84" else 13
        if len(query_classes & gallery_classes) != expected_classes:
            raise RuntimeError(f"Every {scope} class must occur in both query and gallery")

    counts = {
        "raw_six_task_records": len(scanned),
        "raw_classes": len(raw_classes),
        "core_unique_contents": len(core_hashes),
        "core_overlap_records": overlap_records,
        "conflicting_content_groups": len(conflicting_hashes),
        "candidate_records": len(candidates),
        "candidate_content_groups": len({row[0] for row in candidates}),
        "test_records": len(inference_rows),
        "test_content_groups": len({row.content_hash for row in inference_rows}),
        "shared_query": sum(row.scope == "shared84" and row.retrieval_role == "query" for row in inference_rows),
        "shared_gallery": sum(row.scope == "shared84" and row.retrieval_role == "gallery" for row in inference_rows),
        "novel_query": sum(row.scope == "novel13" and row.retrieval_role == "query" for row in inference_rows),
        "novel_gallery": sum(row.scope == "novel13" and row.retrieval_role == "gallery" for row in inference_rows),
    }
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Target dataset differs from audited counts:\n{counts}\n!=\n{EXPECTED_COUNTS}")
    if {row.content_hash for row in inference_rows} & core_hashes:
        raise RuntimeError("Core content leaked into target test manifest")
    roles_by_hash: dict[str, set[str]] = defaultdict(set)
    for row in inference_rows:
        roles_by_hash[row.content_hash].add(row.retrieval_role)
    if any(len(roles) != 1 for roles in roles_by_hash.values()):
        raise RuntimeError("A content group crossed query/gallery roles")

    pool_digest = hashlib.sha256(
        _canonical_json(
            [(row[0], row[1].relative_to(root).as_posix(), row[2], row[4]) for row in candidates]
        )
    ).hexdigest()
    audit = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_root": str(root),
        "source_manifest_hash": SOURCE_MANIFEST_HASH,
        "counts": counts,
        "candidate_pool_digest": pool_digest,
        "excluded": {
            "core_content_records": overlap_records,
            "same_task_conflicting_content_groups": len(conflicting_hashes),
        },
        "class_counts": {"shared": len(source_mapping), "novel": len(novel_keys)},
        "novel_classes": [
            {"supercat_id": task_id, "class_name": class_name}
            for task_id, class_name in novel_keys
        ],
    }
    digest_payload = {
        "seed": seed,
        "audit": audit,
        "inference": [asdict(row) for row in inference_rows],
        "labels": [asdict(row) for row in label_rows],
    }
    manifest_hash = hashlib.sha256(_canonical_json(digest_payload)).hexdigest()
    return TargetManifest(
        seed=seed,
        manifest_hash=manifest_hash,
        inference_records=tuple(inference_rows),
        labels=tuple(label_rows),
        audit=audit,
    )


def _atomic_json(path: Path, value) -> Path:
    output = ensure_output_path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
    return output


def save_target_manifest(manifest: TargetManifest) -> tuple[Path, Path, Path]:
    inference_path = MANIFEST_DIR / f"target_inference_seed{manifest.seed}.json"
    labels_path = MANIFEST_DIR / f"target_labels_seed{manifest.seed}.json"
    audit_path = MANIFEST_DIR / f"target_audit_seed{manifest.seed}.json"
    common = {
        "protocol_version": PROTOCOL_VERSION,
        "seed": manifest.seed,
        "manifest_hash": manifest.manifest_hash,
    }
    _atomic_json(
        inference_path,
        {**common, "records": [asdict(row) for row in manifest.inference_records]},
    )
    _atomic_json(labels_path, {**common, "records": [asdict(row) for row in manifest.labels]})
    _atomic_json(audit_path, {**common, **manifest.audit})
    return inference_path, labels_path, audit_path


def load_target_manifest(seed: int = 42, *, load_labels: bool = True) -> TargetManifest:
    inference_payload = json.loads(
        (MANIFEST_DIR / f"target_inference_seed{seed}.json").read_text(encoding="utf-8")
    )
    audit_payload = json.loads(
        (MANIFEST_DIR / f"target_audit_seed{seed}.json").read_text(encoding="utf-8")
    )
    labels = ()
    if load_labels:
        label_payload = json.loads(
            (MANIFEST_DIR / f"target_labels_seed{seed}.json").read_text(encoding="utf-8")
        )
        if label_payload["manifest_hash"] != inference_payload["manifest_hash"]:
            raise RuntimeError("Target inference/label manifest hash mismatch")
        labels = tuple(LabelRecord(**row) for row in label_payload["records"])
    if audit_payload["manifest_hash"] != inference_payload["manifest_hash"]:
        raise RuntimeError("Target inference/audit manifest hash mismatch")
    return TargetManifest(
        seed=int(inference_payload["seed"]),
        manifest_hash=inference_payload["manifest_hash"],
        inference_records=tuple(InferenceRecord(**row) for row in inference_payload["records"]),
        labels=labels,
        audit={key: value for key, value in audit_payload.items() if key not in {"seed", "manifest_hash"}},
    )


def selected_dataset_digest(records: Sequence[InferenceRecord]) -> str:
    digest = hashlib.sha256()
    for row in sorted(records, key=lambda item: item.sample_id):
        actual = sha256_file(Path(row.path))
        if actual != row.content_hash:
            raise RuntimeError(f"Selected target image changed: {row.path}")
        digest.update(row.sample_id.encode("ascii"))
        digest.update(actual.encode("ascii"))
    return digest.hexdigest()

