from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .config import ADAPTER_ROOT, DATASET_ROOT, Config, digest_json, output_path

PARTITION = DATASET_ROOT / 'Eval/list_eval_partition.txt'
BBOX = DATASET_ROOT / 'Anno/list_bbox_inshop.txt'
TYPE_NAMES = {1: 'upper_body', 2: 'lower_body', 3: 'full_body'}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Record:
    sample_id: str
    path: str
    content_sha256: str
    split: str
    item_id: str
    clothes_type: int

    def unlabeled(self) -> 'UnlabeledRecord':
        return UnlabeledRecord(self.sample_id, self.path)


@dataclass(frozen=True)
class UnlabeledRecord:
    sample_id: str
    path: str


@dataclass
class Manifest:
    records: list[Record]
    manifest_hash: str
    source_hashes: dict[str, str]
    audit: dict

    def role(self, name: str) -> list[Record]:
        return [r for r in self.records if r.split == name]

    def truth_by_id(self) -> dict[str, Record]:
        return {r.sample_id: r for r in self.records}


def _parse_annotations() -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    lines = PARTITION.read_text().splitlines()
    if lines[0].strip() != '52712' or len(lines) - 2 != 52712:
        raise ValueError('Official partition count must be 52,712')
    rows = []
    for line in lines[2:]:
        path, item, role = line.split()
        if role not in ('train', 'query', 'gallery') or not path.startswith('img/'):
            raise ValueError(f'Invalid official partition: {line}')
        rows.append((path, item, role))
    bbox_lines = BBOX.read_text().splitlines()
    if bbox_lines[0].strip() != '52712':
        raise ValueError('Official clothes-type annotation count must be 52,712')
    types = {}
    for line in bbox_lines[2:]:
        words = line.split()
        if int(words[1]) not in TYPE_NAMES:
            raise ValueError('Unknown clothes type')
        types[words[0]] = int(words[1])
    return rows, types


def prepare_manifest(*, verify_files: bool = True) -> Manifest:
    rows, clothes_types = _parse_annotations()
    if len(set(path for path, _, _ in rows)) != len(rows) or len(clothes_types) != 52712:
        raise ValueError('Duplicate or missing annotation paths')
    counts = Counter(role for _, _, role in rows)
    if counts != {'train': 25882, 'query': 14218, 'gallery': 12612}:
        raise ValueError(f'Official role counts changed: {counts}')
    ids = {role: {item for _, item, assigned in rows if assigned == role} for role in counts}
    if len(ids['train']) != 3997 or len(ids['query']) != 3985 or ids['query'] != ids['gallery'] or ids['train'] & ids['query']:
        raise ValueError('Train/test product ID protocol is broken')
    source_hashes = {'partition': sha256_file(PARTITION), 'clothes_type': sha256_file(BBOX)}
    records = []
    image_inventory = hashlib.sha256()
    for relative, item, role in rows:
        path = (DATASET_ROOT / 'Img' / relative).resolve()
        if not path.is_relative_to(DATASET_ROOT) or not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path) if verify_files else ''
        image_inventory.update(relative.encode() + b'\0' + digest.encode() + b'\n')
        records.append(Record(relative, str(path), digest, role, item, clothes_types[relative]))
    source_hashes['images'] = image_inventory.hexdigest()
    positives = Counter(r.item_id for r in records if r.split == 'gallery')
    if any(positives[r.item_id] == 0 for r in records if r.split == 'query'):
        raise ValueError('Some official queries have no positive gallery item')
    groups = defaultdict(list)
    for r in records:
        groups[r.content_sha256].append(r)
    repeats = [group for group in groups.values() if len(group) > 1]
    cross_roles = [group for group in repeats if len({r.split for r in group}) > 1]
    cross_train_test = [group for group in cross_roles if 'train' in {r.split for r in group}]
    audit = {'records': len(records), 'roles': dict(counts), 'train_items': len(ids['train']),
             'test_items': len(ids['query']), 'duplicate_content_groups': len(repeats),
             'cross_role_duplicate_groups': len(cross_roles),
             'train_test_duplicate_groups': len(cross_train_test)}
    payload = {'dataset': 'DeepFashion-InShop', 'source_hashes': source_hashes,
               'records': [r.__dict__ for r in records], 'audit': audit}
    manifest_hash = digest_json(payload)
    target = output_path(ADAPTER_ROOT / 'manifests/inshop_official_seed42.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({**payload, 'manifest_hash': manifest_hash}, ensure_ascii=False))
    temporary.replace(target)
    return Manifest(records, manifest_hash, source_hashes, audit)


def load_manifest() -> Manifest:
    target = ADAPTER_ROOT / 'manifests/inshop_official_seed42.json'
    if not target.is_file():
        return prepare_manifest()
    payload = json.loads(target.read_text())
    records = [Record(**r) for r in payload['records']]
    expected = digest_json({key: payload[key] for key in ('dataset', 'source_hashes', 'records', 'audit')})
    if expected != payload['manifest_hash']:
        raise ValueError('Manifest content hash mismatch')
    if Counter(r.split for r in records) != {'train': 25882, 'query': 14218, 'gallery': 12612}:
        raise ValueError('Manifest role count mismatch')
    if sha256_file(PARTITION) != payload['source_hashes']['partition'] or sha256_file(BBOX) != payload['source_hashes']['clothes_type']:
        raise ValueError('Official annotation source changed')
    official_rows, official_types = _parse_annotations()
    for record, (relative, item, role) in zip(records, official_rows):
        if (record.sample_id != relative or record.item_id != item or record.split != role
                or record.clothes_type != official_types[relative]
                or record.path != str((DATASET_ROOT / 'Img' / relative).resolve())):
            raise ValueError(f'Manifest record diverges from the official annotation: {relative}')
    if any(not Path(r.path).is_file() for r in records):
        raise FileNotFoundError('A manifest image is missing')
    return Manifest(records, expected, payload['source_hashes'], payload['audit'])


def source_inventory(manifest: Manifest) -> str:
    digest = hashlib.sha256()
    for r in manifest.records:
        current = sha256_file(Path(r.path))
        digest.update(r.sample_id.encode() + b'\0' + current.encode() + b'\n')
        if current != r.content_sha256:
            raise ValueError(f'Dataset image changed: {r.sample_id}')
    value = digest.hexdigest()
    if value != manifest.source_hashes['images']:
        raise ValueError('Dataset inventory digest changed')
    return value


def train_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize((224, 224)), transforms.CenterCrop(224),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                               transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def inference_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize((224, 224)), transforms.CenterCrop(224),
                               transforms.ToTensor(),
                               transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def aug_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize((224, 224)),
                               transforms.RandomPerspective(distortion_scale=0.4, p=1),
                               transforms.CenterCrop(224), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(),
                               transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def _view(path: str, transform: transforms.Compose, seed: int) -> torch.Tensor:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        with Image.open(path) as image:
            return transform(image.convert('RGB'))


def triplet_plan(records: list[Record], seed: int, epoch: int, count: int = 5000) -> list[tuple[int, int, int]]:
    by_item = defaultdict(list)
    for index, record in enumerate(records):
        by_item[record.item_id].append(index)
    eligible = []
    for item, positions in by_item.items():
        if len({records[i].content_sha256 for i in positions}) >= 2:
            eligible.append(item)
    if not eligible:
        raise ValueError('No training product has two distinct-content images')
    rng = random.Random(int(hashlib.sha256(f'{seed}:{epoch}:inshop_triplets'.encode()).hexdigest()[:16], 16))
    plan = []
    for _ in range(count):
        item = eligible[rng.randrange(len(eligible))]
        positions = by_item[item]
        a = positions[rng.randrange(len(positions))]
        positive_choices = [i for i in positions if records[i].content_sha256 != records[a].content_sha256]
        p = positive_choices[rng.randrange(len(positive_choices))]
        n = rng.randrange(len(records))
        while records[n].item_id == item:
            n = rng.randrange(len(records))
        plan.append((a, p, n))
    return plan


class TripletDataset(Dataset):
    def __init__(self, records: list[Record], seed: int, epoch: int, item_index: dict[str, int], count: int):
        self.records = records
        self.seed = seed
        self.epoch = epoch
        self.item_index = item_index
        self.plan = triplet_plan(records, seed, epoch, count)
        self.primary = train_transform()
        self.augment = aug_transform()

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, index: int):
        indices = self.plan[index]
        images = []
        labels = []
        for slot, record_index in enumerate(indices):
            record = self.records[record_index]
            salt = f'{self.seed}:{self.epoch}:{index}:{slot}:{record.sample_id}'
            decision = int(hashlib.sha256(salt.encode()).hexdigest()[:16], 16)
            images.append(_view(record.path, self.primary, decision))
            labels.append(self.item_index[record.item_id])
        augmented = []
        for slot, record_index in enumerate(indices):
            record = self.records[record_index]
            aug_seed = int(hashlib.sha256(
                f'{self.seed}:{self.epoch}:{index}:{slot}:aug:{record.sample_id}'.encode()
            ).hexdigest()[:16], 16)
            augmented.append(_view(record.path, self.augment, aug_seed))
        return (*images, *augmented, torch.tensor(labels, dtype=torch.long))


class InferenceDataset(Dataset):
    def __init__(self, records: list[UnlabeledRecord]):
        self.records = records
        self.transform = inference_transform()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record.path) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, record.sample_id
