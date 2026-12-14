from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from release_runtime import output_root, data_root, RELEASE_ROOT
import hashlib
import json

ADAPTER_ROOT = output_root("inshop")
DATASET_ROOT = data_root("inshop")
CATEGORY_CORE = RELEASE_ROOT / 'benchmarks' / 'cap'
PROTOCOL = 'inshop_official_item_retrieval_v2_native_cosine_margin_triplet_3view_kd'
PROMPTS = ('a photo of a clothing item', 'visual details of a clothing item')


def output_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ADAPTER_ROOT):
        raise ValueError(f'All outputs must stay within {ADAPTER_ROOT}: {path}')
    if resolved.is_relative_to(DATASET_ROOT):
        raise ValueError('Dataset writes are forbidden')
    return resolved


def digest_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    seed: int = 42
    epochs: int = 20
    num_triplets: int = 5000
    batch_size: int = 32
    micro_batch_size: int = 8
    num_workers: int = 2
    image_size: int = 224
    margin: float = 0.2
    temperature: float = 0.07
    contrastive_temperature: float = 0.3
    ema_decay: float = 0.99
    baseline_lr: float = 1e-4
    baseline_head_lr: float = 2e-4
    proto_base_lr: float = 1e-5
    proto_head_lr: float = 2e-5
    proto_lr: float = 1e-3
    cls_weight: float = 0.25
    kd_weight: float = 1e-4
    proto_weight: float = 0.025
    rho: float = 0.025
    stata_anchors: int = 128
    stata_neighbors: int = 3
    stata_outer_iter: int = 10
    stata_inner_iter: int = 5
    stata_likelihood_temperature: float = 50.0
    stata_prior_weight: float = 1.0
    stata_anchor_ratio: float = 0.05
    stata_laplacian: float = 0.1
    stata_covariance_floor: float = 1e-4

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def hash(self) -> str:
        return digest_json({'protocol': PROTOCOL, 'config': self.to_dict(), 'prompts': PROMPTS})
