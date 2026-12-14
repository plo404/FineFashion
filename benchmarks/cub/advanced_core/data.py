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

from .config import (
    DATASET_KIND, DATASET_NAME, DATASET_ROOT, DEVELOPMENT_SPLIT_POLICY,
    EXPECTED_CLASSES, EXPECTED_OFFICIAL_TEST, EXPECTED_OFFICIAL_TRAIN, EXPECTED_RECORDS,
    EXPECTED_CLASSIFICATION_DEVELOPMENT_HASH, EXPECTED_CLASSIFICATION_FINAL_HASH,
    FINAL_SPLIT_POLICY, MANIFEST_DIR, PREPROCESSING_POLICY, SUPPORTED_PROTOCOLS,
    SUPER_CATEGORIES, ensure_output_path,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
MANIFEST_VERSION = 5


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
    protocol: str = "classification_development"
    dataset_kind: str = DATASET_KIND
    dataset_name: str = DATASET_NAME
    split_policy: str = DEVELOPMENT_SPLIT_POLICY
    preprocessing_policy: str = PREPROCESSING_POLICY
    annotation_hashes: Tuple[Tuple[str, str], ...] = ()
    task_prompts: Tuple[str, ...] = tuple(value.text_name for value in SUPER_CATEGORIES)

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


def _indexed_file(path: Path) -> Dict[int, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(maxsplit=1)
        values[int(key)] = value
    return values


def _named_file(path: Path) -> Dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(maxsplit=1)
        values[key] = value
    return values


def _annotation_digest(root: Path, paths: Sequence[Path]) -> Tuple[Tuple[str, str], ...]:
    return tuple(
        (path.relative_to(root).as_posix(), _sha256_file(path)) for path in paths
    )


def _scan_cub(root: Path):
    annotation_paths = [
        root / "images.txt", root / "image_class_labels.txt",
        root / "train_test_split.txt", root / "classes.txt",
    ]
    images = _indexed_file(annotation_paths[0])
    labels = {key: int(value) for key, value in _indexed_file(annotation_paths[1]).items()}
    official = {
        key: "official_train" if value == "1" else "official_test"
        for key, value in _indexed_file(annotation_paths[2]).items()
    }
    classes = _indexed_file(annotation_paths[3])
    if set(images) != set(labels) or set(images) != set(official):
        raise ValueError("CUB annotation IDs do not agree")
    if sorted(classes) != list(range(1, len(classes) + 1)):
        raise ValueError("CUB class IDs must be contiguous and one-indexed")
    records = []
    for image_id in sorted(images):
        class_id = labels[image_id] - 1
        path = (root / "images" / images[image_id]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(SampleRecord(
            sample_id=f"cub-{image_id:05d}", path=str(path),
            content_hash=_sha256_file(path), class_id=class_id,
            class_name=classes[class_id + 1], supercat_id=0,
            supercat_name=SUPER_CATEGORIES[0].name_cn, split=official[image_id],
        ))
    return records, tuple(classes[index] for index in sorted(classes)), _annotation_digest(root, annotation_paths)


def _scan_fgvc(root: Path):
    data = root / "data"
    variant_path = data / "variants.txt"
    class_names = tuple(variant_path.read_text(encoding="utf-8").splitlines())
    class_to_id = {name: index for index, name in enumerate(class_names)}
    annotation_paths = [variant_path]
    records = []
    seen = set()
    for split in ("train", "val", "test"):
        ids_path = data / f"images_{split}.txt"
        labels_path = data / f"images_variant_{split}.txt"
        annotation_paths.extend((ids_path, labels_path))
        identifiers = ids_path.read_text(encoding="utf-8").splitlines()
        labels = _named_file(labels_path)
        if set(identifiers) != set(labels):
            raise ValueError(f"FGVC-Aircraft {split} IDs and variant labels disagree")
        if seen.intersection(identifiers):
            raise ValueError("FGVC-Aircraft official splits overlap")
        seen.update(identifiers)
        for image_id in identifiers:
            class_name = labels[image_id]
            if class_name not in class_to_id:
                raise ValueError(f"Unknown aircraft variant: {class_name}")
            path = (data / "images" / f"{image_id}.jpg").resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            records.append(SampleRecord(
                sample_id=f"fgvc-{image_id}", path=str(path),
                content_hash=_sha256_file(path), class_id=class_to_id[class_name],
                class_name=class_name, supercat_id=0,
                supercat_name=SUPER_CATEGORIES[0].name_cn,
                split=f"official_{split}",
            ))
    return records, class_names, _annotation_digest(root, annotation_paths)


def _scan_records(dataset_root: Path):
    root = dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if DATASET_KIND == "cub":
        return _scan_cub(root)
    if DATASET_KIND == "fgvc_aircraft":
        return _scan_fgvc(root)
    raise ValueError(f"Unsupported public dataset kind: {DATASET_KIND}")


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


def _assign_test_roles(records: Sequence[SampleRecord], seed: int) -> Dict[str, str]:
    groups = _group_records(records)
    group_classes = _group_class_sets(groups)
    roles = {
        group_id: ("query" if _stable_fraction(seed, "query-gallery", group_id) < 0.20 else "gallery")
        for group_id in groups
    }
    _repair_minimums(
        roles,
        group_classes,
        minimums={"query": 1, "gallery": 1},
        seed=seed,
        namespace="query-gallery-repair",
    )
    return roles


def _assign_classification_splits(
    records: Sequence[SampleRecord], seed: int, protocol: str
) -> List[SampleRecord]:
    """Create the official FGIC development/final split without touching test truth."""
    groups = _group_records(records)
    if any(len({row.class_id for row in rows}) != 1 for rows in groups.values()):
        raise ValueError("Identical image content has conflicting class labels")
    if any(len({row.split for row in rows}) != 1 for rows in groups.values()):
        raise ValueError("Identical image content crosses an official split")
    official_train_count = sum(row.split == "official_train" for row in records)
    official_test_count = sum(row.split == "official_test" for row in records)
    if (official_train_count, official_test_count) != (
        EXPECTED_OFFICIAL_TRAIN, EXPECTED_OFFICIAL_TEST
    ):
        raise ValueError("CUB official train/test counts differ from 5994/5794")
    if protocol == "classification_development":
        official_train = [row for row in records if row.split == "official_train"]
        train_groups = _group_records(official_train)
        group_classes = _group_class_sets(train_groups)
        assignments = {
            group_id: ("val" if _stable_fraction(seed, "cub-classification-dev", group_id) < 0.125 else "train")
            for group_id in train_groups
        }
        _repair_minimums(
            assignments, group_classes, {"train": 2, "val": 2}, seed,
            "cub-classification-dev-repair",
        )
    elif protocol == "classification_final":
        assignments = {
            group_id: "train"
            for group_id, rows in groups.items()
            if rows[0].split == "official_train"
        }
    else:
        raise ValueError(f"Unsupported classification protocol: {protocol}")
    output = []
    for row in records:
        if row.split == "official_test":
            output.append(replace(row, split="test", retrieval_role=None))
        else:
            output.append(replace(row, split=assignments[row.content_hash], retrieval_role=None))
    return sorted(output, key=lambda row: row.sample_id)




def _protocol_split_policy(protocol: str) -> str:
    if protocol == "classification_development":
        return DEVELOPMENT_SPLIT_POLICY
    if protocol == "classification_final":
        return FINAL_SPLIT_POLICY
    raise ValueError(f"Unsupported protocol: {protocol}")


def _manifest_digest(dataset_root: Path, seed: int, records: Sequence[SampleRecord], protocol: str,
                     annotation_hashes: Sequence[Tuple[str, str]], split_policy: str) -> str:
    payload = {
        "version": MANIFEST_VERSION,
        "dataset_root": str(dataset_root.resolve()),
        "seed": seed,
        "protocol": protocol,
        "dataset_kind": DATASET_KIND,
        "dataset_name": DATASET_NAME,
        "split_policy": split_policy,
        "preprocessing_policy": PREPROCESSING_POLICY,
        "annotation_hashes": list(annotation_hashes),
        "task_prompts": [value.text_name for value in SUPER_CATEGORIES],
        "records": [asdict(row) for row in records],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(
    dataset_root: Path = DATASET_ROOT,
    seed: int = 42,
    protocol: str = "classification_development",
) -> Manifest:
    if protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"Unsupported protocol: {protocol}")
    root = Path(dataset_root).expanduser().resolve()
    scanned, class_names, annotation_hashes = _scan_records(root)
    if len(scanned) != EXPECTED_RECORDS or len(class_names) != EXPECTED_CLASSES:
        raise RuntimeError(
            f"Unexpected {DATASET_NAME} release: records={len(scanned)}, classes={len(class_names)}"
        )
    records = _assign_classification_splits(scanned, seed, protocol)
    split_policy = _protocol_split_policy(protocol)
    return Manifest(
        version=MANIFEST_VERSION,
        dataset_root=str(root),
        seed=seed,
        manifest_hash=_manifest_digest(
            root, seed, records, protocol, annotation_hashes, split_policy
        ),
        class_names=class_names,
        records=tuple(records),
        protocol=protocol,
        split_policy=split_policy,
        annotation_hashes=annotation_hashes,
    )


def save_manifest(manifest: Manifest, path: Optional[Path] = None) -> Path:
    default_names = {
        "classification_development": f"official_development_seed{manifest.seed}.json",
        "classification_final": f"official_final_seed{manifest.seed}.json",
    }
    output = path or MANIFEST_DIR / default_names[manifest.protocol]
    output = ensure_output_path(Path(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": manifest.version,
        "dataset_root": manifest.dataset_root,
        "seed": manifest.seed,
        "protocol": manifest.protocol,
        "dataset_kind": manifest.dataset_kind,
        "dataset_name": manifest.dataset_name,
        "split_policy": manifest.split_policy,
        "preprocessing_policy": manifest.preprocessing_policy,
        "annotation_hashes": [list(value) for value in manifest.annotation_hashes],
        "task_prompts": list(manifest.task_prompts),
        "manifest_hash": manifest.manifest_hash,
        "class_names": list(manifest.class_names),
        "records": [asdict(row) for row in manifest.records],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def load_manifest(path: Optional[Path] = None) -> Manifest:
    source = Path(path or MANIFEST_DIR / "official_development_seed42.json").expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    records = tuple(SampleRecord(**row) for row in payload["records"])
    protocol = payload.get("protocol")
    if int(payload["version"]) != MANIFEST_VERSION:
        raise ValueError(f"Unsupported public-dataset manifest version: {payload['version']}")
    expected_prompts = tuple(value.text_name for value in SUPER_CATEGORIES)
    if (protocol not in SUPPORTED_PROTOCOLS or payload.get("dataset_kind") != DATASET_KIND
            or tuple(payload.get("task_prompts", ())) != expected_prompts):
        raise ValueError("Manifest uses an unsupported dataset protocol")
    annotation_hashes = tuple(tuple(value) for value in payload["annotation_hashes"])
    expected = _manifest_digest(
        Path(payload["dataset_root"]), int(payload["seed"]), records, protocol,
        annotation_hashes, payload["split_policy"],
    )
    if expected != payload["manifest_hash"]:
        raise ValueError(f"Manifest integrity check failed: {source}")
    frozen_hashes = {
        "classification_development": EXPECTED_CLASSIFICATION_DEVELOPMENT_HASH,
        "classification_final": EXPECTED_CLASSIFICATION_FINAL_HASH,
    }
    if frozen_hashes[protocol] and payload["manifest_hash"] != frozen_hashes[protocol]:
        raise ValueError(
            f"Manifest is not the frozen seed-42 {DATASET_NAME} {protocol} protocol: {source}"
        )
    dataset_root = Path(payload["dataset_root"]).expanduser().resolve()
    if dataset_root != DATASET_ROOT:
        raise ValueError(f"Manifest points to an unexpected dataset root: {dataset_root}")
    actual_annotations = tuple(
        (relative, _sha256_file(dataset_root / relative))
        for relative, _ in annotation_hashes
    )
    if actual_annotations != annotation_hashes:
        raise ValueError("An official annotation file changed after manifest creation")
    return Manifest(
        version=int(payload["version"]),
        dataset_root=payload["dataset_root"],
        seed=int(payload["seed"]),
        manifest_hash=payload["manifest_hash"],
        class_names=tuple(payload["class_names"]),
        records=records,
        protocol=protocol,
        dataset_kind=payload["dataset_kind"],
        dataset_name=payload["dataset_name"],
        split_policy=payload["split_policy"],
        preprocessing_policy=payload["preprocessing_policy"],
        annotation_hashes=annotation_hashes,
        task_prompts=tuple(payload["task_prompts"]),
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
        "dataset_name": manifest.dataset_name,
        "split_policy": manifest.split_policy,
        "preprocessing_policy": manifest.preprocessing_policy,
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
    operations = [transforms.Resize(512)]
    if train:
        operations.extend([transforms.RandomCrop(448), transforms.RandomHorizontalFlip()])
    else:
        operations.append(transforms.CenterCrop(448))
    operations.extend([transforms.ToTensor(), normalize])
    return transforms.Compose(operations)


def augmented_transform():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize(512),
        transforms.RandomPerspective(distortion_scale=0.4, p=1.0),
        transforms.RandomCrop(448),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])


def load_rgb(path: str):
    with Image.open(path) as image:
        if DATASET_KIND == "fgvc_aircraft":
            if image.height <= 20:
                raise ValueError(f"Aircraft image is too short to remove copyright strip: {path}")
            image = image.crop((0, 0, image.width, image.height - 20))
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

    def _deterministic_transform(self, image, transform, token: str):
        digest = hashlib.sha256(
            f"{self.seed}|{self.epoch}|{token}".encode("utf-8")
        ).digest()
        seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
        # Isolate augmentation RNG from model construction and CUDA training.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return transform(image)

    def _views(self, row: SampleRecord, token: str):
        image = load_rgb(row.path)
        return (
            self._deterministic_transform(image, self.base_transform, token + "|base"),
            self._deterministic_transform(image, self.aug_transform, token + "|aug"),
        )

    def __getitem__(self, index: int):
        anchor_index, negative_index, positive_index = self.triplet_plan[index]
        anchor = self.records[anchor_index]
        negative = self.records[negative_index]
        positive = self.records[positive_index]
        anchor_image, anchor_aug = self._views(anchor, f"{index}|anchor")
        negative_image, negative_aug = self._views(negative, f"{index}|negative")
        positive_image, positive_aug = self._views(positive, f"{index}|positive")
        text0, text1 = self.text_features[anchor.supercat_id]
        return (
            anchor_image, negative_image, positive_image,
            anchor_aug, negative_aug, positive_aug,
            anchor.supercat_id, text0, text1,
            anchor.class_id, negative.class_id, positive.class_id,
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
