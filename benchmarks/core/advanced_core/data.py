from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import DATASET_ROOT, MANIFEST_DIR, SUPER_CATEGORIES, SuperCategory, ensure_output_path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
MANIFEST_VERSION = 2


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    path: str
    content_hash: str
    class_id: int
    class_name: str
    supercat_id: int
    supercat_name: str
    split: str = ""
    retrieval_role: Optional[str] = None


@dataclass(frozen=True)
class UnlabeledRecord:
    sample_id: str
    path: str
    supercat_id: int


@dataclass(frozen=True)
class Manifest:
    version: int
    dataset_root: str
    seed: int
    manifest_hash: str
    class_names: Tuple[str, ...]
    records: Tuple[SampleRecord, ...]
    protocol: str = "closed_set"

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def training_class_ids(self) -> Tuple[int, ...]:
        return tuple(sorted({row.class_id for row in self.records if row.split == "train"}))

    def select(self, split: str, retrieval_role: Optional[str] = None) -> List[SampleRecord]:
        rows = [row for row in self.records if row.split == split]
        if retrieval_role is not None:
            rows = [row for row in rows if row.retrieval_role == retrieval_role]
        return rows

    def inference_select(self, split: str, retrieval_role: Optional[str] = None) -> List[UnlabeledRecord]:
        return [
            UnlabeledRecord(row.sample_id, row.path, row.supercat_id)
            for row in self.select(split, retrieval_role)
        ]

    def by_id(self) -> Dict[str, SampleRecord]:
        return {row.sample_id: row for row in self.records}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_fraction(seed: int, namespace: str, value: str) -> float:
    raw = hashlib.sha256(f"{seed}|{namespace}|{value}".encode("utf-8")).digest()[:8]
    return int.from_bytes(raw, "big") / float(2**64)


def _scan_records(dataset_root: Path, super_categories: Sequence[SuperCategory]) -> List[SampleRecord]:
    dataset_root = dataset_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    raw_rows: List[Tuple[Path, str, SuperCategory]] = []
    class_keys = []
    for supercat in super_categories:
        task_root = dataset_root.joinpath(*supercat.path_parts)
        if not task_root.is_dir():
            raise FileNotFoundError(f"Missing configured super-category: {task_root}")
        leaf_dirs = sorted(
            directory for directory in task_root.rglob("*")
            if directory.is_dir()
            and any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in directory.iterdir())
        )
        for leaf_dir in leaf_dirs:
            class_key = (supercat.index, leaf_dir.name)
            class_keys.append(class_key)
            for path in sorted(leaf_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    raw_rows.append((path.resolve(), leaf_dir.name, supercat))

    unique_keys = sorted(set(class_keys), key=lambda item: (item[0], item[1]))
    class_to_id = {key: index for index, key in enumerate(unique_keys)}
    records = []
    for path, class_name, supercat in raw_rows:
        relative = path.relative_to(dataset_root).as_posix()
        sample_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:24]
        records.append(
            SampleRecord(
                sample_id=sample_id,
                path=str(path),
                content_hash=_sha256_file(path),
                class_id=class_to_id[(supercat.index, class_name)],
                class_name=class_name,
                supercat_id=supercat.index,
                supercat_name=supercat.name_cn,
            )
        )
    if len({row.sample_id for row in records}) != len(records):
        raise RuntimeError("sample_id collision detected")
    return records


def _group_records(records: Sequence[SampleRecord]) -> Dict[str, List[SampleRecord]]:
    groups: Dict[str, List[SampleRecord]] = defaultdict(list)
    for row in records:
        groups[row.content_hash].append(row)
    return dict(groups)


def _group_class_sets(groups: Mapping[str, Sequence[SampleRecord]]) -> Dict[str, set]:
    return {group_id: {row.class_id for row in rows} for group_id, rows in groups.items()}


def _class_group_counts(assignments: Mapping[str, str], group_classes: Mapping[str, set]) -> Dict[int, Counter]:
    counts: Dict[int, Counter] = defaultdict(Counter)
    for group_id, destination in assignments.items():
        for class_id in group_classes[group_id]:
            counts[class_id][destination] += 1
    return counts


def _repair_minimums(
    assignments: Dict[str, str],
    group_classes: Mapping[str, set],
    minimums: Mapping[str, int],
    seed: int,
    namespace: str,
) -> None:
    """Move whole content groups until every class satisfies every minimum."""
    classes = sorted({c for values in group_classes.values() for c in values})
    max_passes = max(1, len(assignments) * len(minimums))
    for _ in range(max_passes):
        counts = _class_group_counts(assignments, group_classes)
        deficit = next(
            ((class_id, destination) for class_id in classes for destination, minimum in minimums.items()
             if counts[class_id][destination] < minimum),
            None,
        )
        if deficit is None:
            return
        class_id, destination = deficit
        candidates = []
        for group_id, source in assignments.items():
            if source == destination or class_id not in group_classes[group_id]:
                continue
            safe = all(
                counts[affected][source] - 1 >= minimums[source]
                for affected in group_classes[group_id]
            )
            if safe:
                candidates.append(group_id)
        if not candidates:
            raise RuntimeError(
                f"Cannot satisfy split minimum for class={class_id}, destination={destination}. "
                "The dataset does not have enough independent content groups."
            )
        candidates.sort(key=lambda gid: _stable_fraction(seed, namespace, gid))
        assignments[candidates[0]] = destination
    raise RuntimeError("Split repair did not converge")


def _assign_closed_set_splits(records: Sequence[SampleRecord], seed: int) -> List[SampleRecord]:
    groups = _group_records(records)
    group_classes = _group_class_sets(groups)
    assignments = {}
    for group_id in groups:
        value = _stable_fraction(seed, "main-split", group_id)
        assignments[group_id] = "train" if value < 0.70 else ("val" if value < 0.80 else "test")
    _repair_minimums(
        assignments,
        group_classes,
        minimums={"train": 2, "val": 1, "test": 2},
        seed=seed,
        namespace="main-repair",
    )

    test_groups = {gid: rows for gid, rows in groups.items() if assignments[gid] == "test"}
    test_classes = _group_class_sets(test_groups)
    roles = {
        group_id: ("query" if _stable_fraction(seed, "query-gallery", group_id) < 0.20 else "gallery")
        for group_id in test_groups
    }
    _repair_minimums(
        roles,
        test_classes,
        minimums={"query": 1, "gallery": 1},
        seed=seed,
        namespace="query-gallery-repair",
    )

    assigned = []
    for row in records:
        split = assignments[row.content_hash]
        role = roles[row.content_hash] if split == "test" else None
        assigned.append(replace(row, split=split, retrieval_role=role))
    return sorted(assigned, key=lambda row: row.sample_id)




def _manifest_digest(dataset_root: Path, seed: int, records: Sequence[SampleRecord], protocol: str) -> str:
    payload = {
        "version": MANIFEST_VERSION,
        "dataset_root": str(dataset_root.resolve()),
        "seed": seed,
        "protocol": protocol,
        "records": [asdict(row) for row in records],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _legacy_manifest_digest(dataset_root: Path, seed: int, records: Sequence[SampleRecord]) -> str:
    payload = {
        "version": 1,
        "dataset_root": str(dataset_root.resolve()),
        "seed": seed,
        "records": [asdict(row) for row in records],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(
    dataset_root: Path = DATASET_ROOT,
    seed: int = 42,
    protocol: str = "closed_set",
) -> Manifest:
    if protocol != "closed_set":
        raise ValueError("Only the strict closed-set protocol is supported")
    root = Path(dataset_root).expanduser().resolve()
    scanned = _scan_records(root, SUPER_CATEGORIES)
    records = _assign_closed_set_splits(scanned, seed)
    class_names_by_id = {}
    for row in records:
        class_names_by_id[row.class_id] = f"{row.supercat_name}/{row.class_name}"
    class_names = tuple(class_names_by_id[index] for index in range(len(class_names_by_id)))
    return Manifest(
        version=MANIFEST_VERSION,
        dataset_root=str(root),
        seed=seed,
        manifest_hash=_manifest_digest(root, seed, records, protocol),
        class_names=class_names,
        records=tuple(records),
        protocol=protocol,
    )


def save_manifest(manifest: Manifest, path: Optional[Path] = None) -> Path:
    output = path or MANIFEST_DIR / f"strict_split_seed{manifest.seed}.json"
    output = ensure_output_path(Path(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": manifest.version,
        "dataset_root": manifest.dataset_root,
        "seed": manifest.seed,
        "protocol": manifest.protocol,
        "manifest_hash": manifest.manifest_hash,
        "class_names": list(manifest.class_names),
        "records": [asdict(row) for row in manifest.records],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def load_manifest(path: Optional[Path] = None) -> Manifest:
    source = Path(path or MANIFEST_DIR / "strict_split_seed42.json").expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    records = tuple(SampleRecord(**row) for row in payload["records"])
    protocol = payload.get("protocol", "closed_set")
    if protocol != "closed_set":
        raise ValueError("Only the strict closed-set protocol is supported")
    if int(payload["version"]) == 1:
        expected = _legacy_manifest_digest(Path(payload["dataset_root"]), int(payload["seed"]), records)
    else:
        expected = _manifest_digest(Path(payload["dataset_root"]), int(payload["seed"]), records, protocol)
    if expected != payload["manifest_hash"]:
        raise ValueError(f"Manifest integrity check failed: {source}")
    if Path(payload["dataset_root"]).resolve() != DATASET_ROOT:
        raise ValueError("Manifest dataset root does not match the explicitly configured read-only data root")
    return Manifest(
        version=int(payload["version"]),
        dataset_root=payload["dataset_root"],
        seed=int(payload["seed"]),
        manifest_hash=payload["manifest_hash"],
        class_names=tuple(payload["class_names"]),
        records=records,
        protocol=protocol,
    )


def split_summary(manifest: Manifest) -> Dict[str, object]:
    counts = Counter(row.split for row in manifest.records)
    roles = Counter(row.retrieval_role for row in manifest.records if row.split == "test")
    groups = _group_records(manifest.records)
    duplicate_groups = sum(len(rows) > 1 for rows in groups.values())
    per_supercat = defaultdict(Counter)
    for row in manifest.records:
        per_supercat[row.supercat_name][row.split] += 1
        if row.retrieval_role:
            per_supercat[row.supercat_name][row.retrieval_role] += 1
    return {
        "manifest_hash": manifest.manifest_hash,
        "protocol": manifest.protocol,
        "num_records": len(manifest.records),
        "num_classes": manifest.num_classes,
        "content_groups": len(groups),
        "duplicate_content_groups": duplicate_groups,
        "splits": dict(counts),
        "test_roles": dict(roles),
        "per_supercategory": {name: dict(value) for name, value in per_supercat.items()},
    }


def default_transforms(train: bool):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    operations = [transforms.Resize(224), transforms.CenterCrop(224)]
    if train:
        operations.append(transforms.RandomHorizontalFlip())
    operations.extend([transforms.ToTensor(), normalize])
    return transforms.Compose(operations)


def augmented_transform():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize(224),
        transforms.RandomPerspective(distortion_scale=0.4, p=1.0),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])


def load_rgb(path: str):
    with Image.open(path) as image:
        return image.convert("RGB")


class ExplicitTripletDataset(Dataset):
    """Deterministic MCL-FIR triplets shared exactly by all training variants.

    The known prompt is selected from the anchor task and applied to all three
    branches, matching the upstream MCL-FIR training contract. Fine-grained
    labels are returned only for the supervised anchor/positive auxiliary loss.
    """

    def __init__(
        self,
        records: Sequence[SampleRecord],
        text_features: Mapping[int, Tuple[torch.Tensor, torch.Tensor]],
        *,
        num_triplets: int = 5000,
        seed: int = 42,
        negative_scope: str = "global",
    ):
        if not records or any(row.split != "train" for row in records):
            raise ValueError("ExplicitTripletDataset accepts training records only")
        if negative_scope not in {"global", "within_task"}:
            raise ValueError("negative_scope must be 'global' or 'within_task'")
        self.records = list(records)
        self.text_features = text_features
        self.num_triplets = int(num_triplets)
        self.seed = int(seed)
        self.negative_scope = negative_scope
        self.base_transform = default_transforms(train=True)
        self.aug_transform = augmented_transform()
        self.by_class: Dict[int, List[int]] = defaultdict(list)
        self.class_to_task: Dict[int, int] = {}
        for index, row in enumerate(self.records):
            self.by_class[row.class_id].append(index)
            self.class_to_task[row.class_id] = row.supercat_id
        self.valid_anchor_classes = sorted(
            class_id for class_id, indices in self.by_class.items() if len(indices) >= 2
        )
        if len(self.valid_anchor_classes) < 2:
            raise ValueError("Triplet training requires at least two classes with positives")
        self.epoch = 0
        self.triplet_plan: Tuple[Tuple[int, int, int], ...] = ()
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007)
        plan = []
        all_classes = sorted(self.by_class)
        for _ in range(self.num_triplets):
            anchor_class = rng.choice(self.valid_anchor_classes)
            anchor_index, positive_index = rng.sample(self.by_class[anchor_class], 2)
            if self.negative_scope == "within_task":
                negative_classes = [
                    class_id for class_id in all_classes
                    if class_id != anchor_class
                    and self.class_to_task[class_id] == self.class_to_task[anchor_class]
                ]
            else:
                negative_classes = [class_id for class_id in all_classes if class_id != anchor_class]
            if not negative_classes:
                raise ValueError(f"No legal negative class for anchor class {anchor_class}")
            negative_class = rng.choice(negative_classes)
            negative_index = rng.choice(self.by_class[negative_class])
            plan.append((anchor_index, negative_index, positive_index))
        self.triplet_plan = tuple(plan)

    def __len__(self) -> int:
        return len(self.triplet_plan)

    def _views(self, row: SampleRecord):
        image = load_rgb(row.path)
        return self.base_transform(image), self.aug_transform(image)

    def __getitem__(self, index: int):
        anchor_index, negative_index, positive_index = self.triplet_plan[index]
        anchor = self.records[anchor_index]
        negative = self.records[negative_index]
        positive = self.records[positive_index]
        anchor_image, anchor_aug = self._views(anchor)
        negative_image, negative_aug = self._views(negative)
        positive_image, positive_aug = self._views(positive)
        text0, text1 = self.text_features[anchor.supercat_id]
        return (
            anchor_image, negative_image, positive_image,
            anchor_aug, negative_aug, positive_aug,
            anchor.supercat_id, text0, text1, anchor.class_id,
        )


class InferenceDataset(Dataset):
    """Label-free inference surface: returns no fine-grained target."""

    def __init__(self, records: Sequence[UnlabeledRecord], text_features: Mapping[int, Tuple[torch.Tensor, torch.Tensor]]):
        self.records = list(records)
        self.text_features = text_features
        self.transform = default_transforms(train=False)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = self.transform(load_rgb(row.path))
        text0, text1 = self.text_features[row.supercat_id]
        return image, row.supercat_id, text0, text1, row.sample_id


class TrainingFeatureDataset(Dataset):
    """Training-only feature extraction used to build legal StatA anchors."""

    def __init__(self, records: Sequence[SampleRecord], text_features: Mapping[int, Tuple[torch.Tensor, torch.Tensor]]):
        if any(row.split != "train" for row in records):
            raise ValueError("TrainingFeatureDataset refuses non-training records")
        self.records = list(records)
        self.text_features = text_features
        self.transform = default_transforms(train=False)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = self.transform(load_rgb(row.path))
        text0, text1 = self.text_features[row.supercat_id]
        return image, row.supercat_id, text0, text1, row.sample_id, row.class_id


def build_clip_text_features(device: torch.device) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    from transformers import CLIPModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device)
    model.eval()
    output = {}
    for supercat in SUPER_CATEGORIES:
        words = supercat.text_name.split()
        first, second = words[0], words[-1]
        with torch.inference_mode():
            inputs0 = tokenizer([first], padding="max_length", truncation=True, return_tensors="pt")
            inputs1 = tokenizer([second], padding="max_length", truncation=True, return_tensors="pt")
            inputs0 = {key: value.to(device) for key, value in inputs0.items()}
            inputs1 = {key: value.to(device) for key, value in inputs1.items()}
            feature0 = model.get_text_features(**inputs0)
            feature1 = model.get_text_features(**inputs1)
        output[supercat.index] = (feature0.squeeze(0).cpu(), feature1.squeeze(0).cpu())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return output
