from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import DATASET_NAME, DATASET_ROOT, MANIFEST_DIR, TASKS, ensure_output_path


MANIFEST_VERSION = 1
EXPECTED_SPLITS = {"train": 14000, "val": 2000, "test": 4000}


@dataclass(frozen=True)
class ImageRecord:
    sample_id: str
    path: str
    relative_path: str
    content_hash: str
    split: str
    targets: Tuple[int, ...]


@dataclass(frozen=True)
class UnlabeledImageRecord:
    sample_id: str
    path: str
    content_hash: str


@dataclass(frozen=True)
class Manifest:
    version: int
    dataset_root: str
    seed: int
    manifest_hash: str
    class_names: Tuple[str, ...]
    records: Tuple[ImageRecord, ...]
    annotation_hashes: Tuple[Tuple[str, str], ...]
    protocol: str = "official_anno_fine_14000_2000_4000_v1"

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def training_class_ids(self) -> Tuple[int, ...]:
        return tuple(range(self.num_classes))

    def images(self, split: str) -> list[ImageRecord]:
        return [row for row in self.records if row.split == split]

    def inference_images(self, split: str, image_ids: Optional[set[str]] = None) -> list[UnlabeledImageRecord]:
        return [
            UnlabeledImageRecord(row.sample_id, row.path, row.content_hash)
            for row in self.images(split)
            if image_ids is None or row.sample_id in image_ids
        ]

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_attribute_names(path: Path) -> Tuple[str, ...]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or int(lines[0].strip()) != 26:
        raise ValueError("Anno_fine must declare exactly 26 attributes")
    names = tuple(line.split()[0] for line in lines[2:] if line.strip())
    if len(names) != 26:
        raise ValueError(f"Expected 26 attribute names, found {len(names)}")
    return names


def _target_from_vector(values: Sequence[int]) -> Tuple[int, ...]:
    if len(values) != 26 or any(value not in (0, 1) for value in values):
        raise ValueError("Every Anno_fine row must contain 26 binary values")
    targets = []
    for task in TASKS:
        positive = [index for index in range(task.start, task.stop) if values[index] == 1]
        if len(positive) != 1:
            raise ValueError(f"Task {task.key} is not one-hot: {values}")
        targets.append(positive[0])
    return tuple(targets)


def _manifest_digest(root: Path, records, class_names, annotation_hashes) -> str:
    payload = {
        "version": MANIFEST_VERSION,
        "dataset_root": str(root),
        "seed": 42,
        "protocol": "official_anno_fine_14000_2000_4000_v1",
        "dataset_name": DATASET_NAME,
        "class_names": class_names,
        "tasks": [asdict(task) for task in TASKS],
        "annotation_hashes": annotation_hashes,
        "records": [asdict(row) for row in records],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(dataset_root: Path = DATASET_ROOT, seed: int = 42) -> Manifest:
    if seed != 42:
        raise ValueError("The formal manifest is fixed to seed 42")
    root = Path(dataset_root).expanduser().resolve()
    anno = root / "Anno_fine"
    image_root = root / "Img"
    if not anno.is_dir() or not image_root.is_dir():
        raise FileNotFoundError("DeepFashion Anno_fine or Img directory is missing")
    attr_names_path = anno / "list_attr_cloth.txt"
    class_names = _read_attribute_names(attr_names_path)
    annotation_paths = [attr_names_path]
    records = []
    for split, expected in EXPECTED_SPLITS.items():
        paths_file = anno / f"{split}.txt"
        attrs_file = anno / f"{split}_attr.txt"
        annotation_paths.extend((paths_file, attrs_file))
        relative_paths = paths_file.read_text(encoding="utf-8").splitlines()
        attribute_rows = attrs_file.read_text(encoding="utf-8").splitlines()
        if len(relative_paths) != expected or len(attribute_rows) != expected:
            raise RuntimeError(
                f"Official {split} count mismatch: paths={len(relative_paths)}, labels={len(attribute_rows)}"
            )
        for index, (relative, attribute_line) in enumerate(zip(relative_paths, attribute_rows)):
            path = (image_root / relative).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            values = tuple(int(value) for value in attribute_line.split())
            records.append(ImageRecord(
                sample_id=f"dfch-{split}-{index:05d}", path=str(path),
                relative_path=relative, content_hash=_sha256_file(path), split=split,
                targets=_target_from_vector(values),
            ))
    annotation_hashes = tuple(
        (path.relative_to(root).as_posix(), _sha256_file(path)) for path in annotation_paths
    )
    records_tuple = tuple(records)
    digest = _manifest_digest(root, records_tuple, class_names, annotation_hashes)
    return Manifest(
        MANIFEST_VERSION, str(root), 42, digest, class_names, records_tuple,
        annotation_hashes,
    )


def save_manifest(manifest: Manifest, path: Optional[Path] = None) -> Path:
    output = ensure_output_path(path or MANIFEST_DIR / "official_anno_fine_seed42.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": manifest.version, "dataset_root": manifest.dataset_root,
        "seed": manifest.seed, "manifest_hash": manifest.manifest_hash,
        "protocol": manifest.protocol, "class_names": list(manifest.class_names),
        "tasks": [asdict(task) for task in TASKS],
        "annotation_hashes": [list(item) for item in manifest.annotation_hashes],
        "records": [asdict(row) for row in manifest.records],
    }
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
    return output


def load_manifest(path: Optional[Path] = None) -> Manifest:
    source = Path(path or MANIFEST_DIR / "official_anno_fine_seed42.json").resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    records = tuple(ImageRecord(
        sample_id=row["sample_id"], path=row["path"], relative_path=row["relative_path"],
        content_hash=row["content_hash"], split=row["split"], targets=tuple(row["targets"]),
    ) for row in payload["records"])
    annotation_hashes = tuple(tuple(item) for item in payload["annotation_hashes"])
    if int(payload["version"]) != MANIFEST_VERSION or int(payload["seed"]) != 42:
        raise ValueError("Unsupported manifest version or seed")
    expected = _manifest_digest(
        Path(payload["dataset_root"]), records, tuple(payload["class_names"]), annotation_hashes
    )
    if expected != payload["manifest_hash"]:
        raise ValueError("Manifest integrity check failed")
    root = Path(payload["dataset_root"]).resolve()
    if root != DATASET_ROOT:
        raise ValueError(f"Unexpected dataset root: {root}")
    for relative, expected_hash in annotation_hashes:
        if _sha256_file(root / relative) != expected_hash:
            raise ValueError(f"Official annotation changed: {relative}")
    return Manifest(
        MANIFEST_VERSION, str(root), 42, expected, tuple(payload["class_names"]),
        records, annotation_hashes, payload["protocol"],
    )


def duplicate_audit(manifest: Manifest) -> dict:
    groups: Dict[str, list[ImageRecord]] = defaultdict(list)
    for row in manifest.records:
        groups[row.content_hash].append(row)
    duplicates = [rows for rows in groups.values() if len(rows) > 1]
    cross = [rows for rows in duplicates if len({row.split for row in rows}) > 1]
    conflicts = [rows for rows in duplicates if len({row.targets for row in rows}) > 1]
    clean_test_ids = set()
    for rows in groups.values():
        if any(row.split in {"train", "val"} for row in rows):
            continue
        test_rows = sorted((row for row in rows if row.split == "test"), key=lambda row: row.sample_id)
        if test_rows:
            clean_test_ids.add(test_rows[0].sample_id)
    return {
        "records": len(manifest.records),
        "unique_content_hashes": len(groups),
        "duplicate_groups": len(duplicates),
        "cross_split_duplicate_groups": len(cross),
        "label_conflict_groups": len(conflicts),
        "clean_test_count": len(clean_test_ids),
        "clean_test_ids": clean_test_ids,
    }


def split_summary(manifest: Manifest) -> dict:
    audit = duplicate_audit(manifest)
    return {
        "manifest_hash": manifest.manifest_hash,
        "splits": dict(Counter(row.split for row in manifest.records)),
        **{key: value for key, value in audit.items() if key != "clean_test_ids"},
    }


def verify_dataset_unchanged(manifest: Manifest) -> None:
    """Re-hash source annotations and images without writing to the dataset."""
    root = Path(manifest.dataset_root)
    for relative, expected_hash in manifest.annotation_hashes:
        if _sha256_file(root / relative) != expected_hash:
            raise RuntimeError(f"Source annotation changed during the experiment: {relative}")
    for row in manifest.records:
        if _sha256_file(Path(row.path)) != row.content_hash:
            raise RuntimeError(f"Source image changed during the experiment: {row.path}")


def dataset_inventory_hash(manifest: Manifest) -> str:
    """Read-only file-list audit, including files outside the selected images."""
    root = Path(manifest.dataset_root)
    digest = hashlib.sha256()
    for directory, subdirs, files in os.walk(root):
        subdirs.sort()
        for name in sorted(files):
            relative = str((Path(directory) / name).relative_to(root))
            digest.update(relative.encode("utf-8") + b"\0")
    return digest.hexdigest()


def default_transforms(train: bool):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    operations = [transforms.Resize(224), transforms.CenterCrop(224)]
    if train:
        operations.append(transforms.RandomHorizontalFlip())
    return transforms.Compose([*operations, transforms.ToTensor(), normalize])


def augmented_transform():
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize(224), transforms.RandomPerspective(distortion_scale=0.4, p=1.0),
        transforms.CenterCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize,
    ])


def load_rgb(path: str):
    with Image.open(path) as image:
        return image.convert("RGB")


class ExplicitTripletDataset(Dataset):
    """Task/value-balanced anchors with full-pool, task-valid negatives."""

    def __init__(
        self,
        images: Sequence[ImageRecord],
        text_features: Mapping[int, Tuple[torch.Tensor, torch.Tensor]],
        *,
        num_triplets=5000,
        seed=42,
        task_id: Optional[int] = None,
    ):
        if not images or any(row.split != "train" for row in images):
            raise ValueError("Triplet dataset accepts official training images only")
        self.images = list(images)
        self.text_features = text_features
        self.num_triplets = int(num_triplets)
        self.seed = int(seed)
        if task_id is not None and task_id not in range(len(TASKS)):
            raise ValueError(f"Unknown task_id: {task_id}")
        self.task_id = task_id
        self.base_transform = default_transforms(True)
        self.aug_transform = augmented_transform()
        self.by_task_class = {}
        self.negative_pool = {}
        for task in TASKS:
            mapping = defaultdict(list)
            for index, row in enumerate(self.images):
                mapping[row.targets[task.index]].append(index)
            self.by_task_class[task.index] = dict(mapping)
            self.negative_pool[task.index] = {
                class_id: tuple(
                    index for other_class, indices in mapping.items()
                    if other_class != class_id for index in indices
                )
                for class_id in mapping
            }
        self.epoch = 0
        self.triplet_plan = ()
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007)
        plan = []
        for position in range(self.num_triplets):
            task = TASKS[self.task_id] if self.task_id is not None else TASKS[position % len(TASKS)]
            classes = list(range(task.start, task.stop))
            anchor_class = rng.choice(classes)
            candidates = self.by_task_class[task.index][anchor_class]
            anchor = rng.choice(candidates)
            positive_pool = [index for index in candidates if self.images[index].content_hash != self.images[anchor].content_hash]
            if not positive_pool:
                raise RuntimeError(f"No distinct positive content for class {anchor_class}")
            positive = rng.choice(positive_pool)
            # Unlike anchor values (balanced deliberately), negatives are drawn
            # from the complete official-train image pool subject only to having
            # a different value for the selected task.
            negative = rng.choice(self.negative_pool[task.index][anchor_class])
            negative_class = self.images[negative].targets[task.index]
            plan.append((anchor, negative, positive, task.index, anchor_class, negative_class))
        rng.shuffle(plan)
        self.triplet_plan = tuple(plan)

    def __len__(self):
        return len(self.triplet_plan)

    def _view(self, image: Image.Image, transform, salt: str):
        seed_bytes = hashlib.sha256(
            f"{self.seed}|{self.epoch}|{salt}".encode("utf-8")
        ).digest()[:8]
        with torch.random.fork_rng(devices=[]):
            # These transforms draw on CPU only. torch.manual_seed would also
            # reset CUDA RNGs in the training process when num_workers=0.
            torch.random.default_generator.manual_seed(int.from_bytes(seed_bytes, "big") % (2**63 - 1))
            return transform(image)

    def _views(self, row: ImageRecord, salt: str):
        image = load_rgb(row.path)
        return self._view(image, self.base_transform, salt + "|base"), self._view(image, self.aug_transform, salt + "|aug")

    def __getitem__(self, index):
        anchor_idx, negative_idx, positive_idx, task_id, anchor_class, negative_class = self.triplet_plan[index]
        anchor, negative, positive = self.images[anchor_idx], self.images[negative_idx], self.images[positive_idx]
        anchor_image, anchor_aug = self._views(anchor, f"{index}|anchor")
        negative_image, negative_aug = self._views(negative, f"{index}|negative")
        positive_image, positive_aug = self._views(positive, f"{index}|positive")
        text0, text1 = self.text_features[task_id]
        return (
            anchor_image, negative_image, positive_image,
            anchor_aug, negative_aug, positive_aug,
            task_id, text0, text1, anchor_class, negative_class, anchor_class,
        )


class ImageInferenceDataset(Dataset):
    """One image per item; no task targets are exposed to feature extraction."""

    def __init__(self, records: Sequence[UnlabeledImageRecord]):
        self.records = list(records)
        self.transform = default_transforms(False)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        return self.transform(load_rgb(row.path)), row.sample_id, row.content_hash


class TrainingImageDataset(Dataset):
    def __init__(self, records: Sequence[ImageRecord]):
        if not records or any(row.split != "train" for row in records):
            raise ValueError("Training feature extraction accepts train images only")
        self.records = list(records)
        self.transform = default_transforms(False)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        return self.transform(load_rgb(row.path)), row.sample_id, row.content_hash, torch.tensor(row.targets)


def task_prompt_pairs() -> Tuple[Tuple[str, str], ...]:
    """Two fixed, value-free descriptions for each known retrieval task."""
    return tuple(
        (
            f"a fashion image focusing on the garment's {task.text_name}",
            f"visual details that describe the clothing {task.text_name}",
        )
        for task in TASKS
    )


def build_clip_text_features(device: torch.device):
    from transformers import CLIPModel, CLIPTokenizer

    model_id = "openai/clip-vit-base-patch16"
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    output = {}
    for task, prompts in zip(TASKS, task_prompt_pairs()):
        vectors = []
        for prompt in prompts:
            inputs = tokenizer([prompt], padding="max_length", truncation=True, return_tensors="pt")
            with torch.inference_mode():
                vectors.append(model.get_text_features(**{k: v.to(device) for k, v in inputs.items()}).squeeze(0).cpu())
        output[task.index] = tuple(vectors)
    return output
