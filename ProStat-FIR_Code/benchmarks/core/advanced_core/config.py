from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from release_runtime import output_root, data_root
from typing import Tuple
import hashlib
import json


PROJECT_DIR = output_root("core")
DATASET_ROOT = data_root("core")

MANIFEST_DIR = PROJECT_DIR / "manifests"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
LOG_DIR = PROJECT_DIR / "logs"
RESULT_DIR = PROJECT_DIR / "results"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
REFINEMENT_GRID = (0.0, 0.05, 0.1, 0.2)


@dataclass(frozen=True)
class SuperCategory:
    index: int
    name_cn: str
    path_parts: Tuple[str, ...]
    text_name: str


SUPER_CATEGORIES = (
    SuperCategory(0, "上衣超类", ("品类", "上衣超类"), "top category"),
    SuperCategory(1, "裤子超类", ("品类", "裤子超类"), "pants category"),
    SuperCategory(2, "裙子超类", ("品类", "裙子超类"), "skirt category"),
    SuperCategory(3, "领型", ("属性", "领型(Collar_Type)"), "collar type"),
    SuperCategory(4, "肩袖型", ("属性", "肩袖型"), "sleeve type"),
    SuperCategory(5, "袖口型", ("属性", "袖口型"), "cuff type"),
)


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-4
    prototype_learning_rate: float = 2e-4
    margin: float = 0.2
    embedding_dim: int = 128
    ema_decay: float = 0.99
    temperature: float = 0.07
    num_workers: int = 2
    num_triplets: int = 5000
    negative_scope: str = "global"
    seed: int = 42
    log_interval: int = 50
    step_size: int = 5
    decay_rate: float = 0.9
    pretrained_backbone: bool = True
    proto_loss_weight: float = 0.25
    proto_compact_weight: float = 0.05
    proto_label_smoothing: float = 0.1

    def __post_init__(self):
        if self.num_triplets <= 0:
            raise ValueError("num_triplets must be positive")
        if self.negative_scope not in {"global", "within_task"}:
            raise ValueError("negative_scope must be 'global' or 'within_task'")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class StatAConfig:
    alpha: float = 1.0
    n_neighbors: int = 3
    max_iter: int = 10
    temperature: float = 0.07
    lambda_laplacian: float = 1.0
    refinement_weight: float = 0.1
    covariance_epsilon: float = 1e-4
    graph_temperature: float = 0.1

    def __post_init__(self):
        if self.refinement_weight not in REFINEMENT_GRID:
            raise ValueError(
                f"refinement_weight must be one of {REFINEMENT_GRID}; "
                "StatA must retain the instance embedding"
            )

    def to_dict(self):
        return asdict(self)


def config_hash(payload) -> str:
    """Stable protocol fingerprint used to reject incompatible checkpoints."""
    if hasattr(payload, "to_dict"):
        payload = payload.to_dict()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ensure_output_path(path: Path) -> Path:
    """Reject every write target outside the new adapter directory."""
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(PROJECT_DIR)
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside {PROJECT_DIR}: {resolved}") from exc
    try:
        resolved.relative_to(DATASET_ROOT)
    except ValueError:
        pass
    else:
        raise ValueError(f"Refusing to write inside the read-only dataset: {resolved}")
    return resolved


def prepare_output_dirs() -> None:
    for path in (MANIFEST_DIR, CHECKPOINT_DIR, LOG_DIR, RESULT_DIR, ARTIFACT_DIR):
        ensure_output_path(path).mkdir(parents=True, exist_ok=True)
