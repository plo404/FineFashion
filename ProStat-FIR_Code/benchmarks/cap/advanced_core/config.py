from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from release_runtime import output_root, data_root
import hashlib
import json


PROJECT_DIR = output_root("cap")
DATASET_ROOT = data_root("cap")
DATASET_NAME = "DeepFashion-C-H Anno_fine"
MANIFEST_DIR = PROJECT_DIR / "manifests"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
LOG_DIR = PROJECT_DIR / "logs"
RESULT_DIR = PROJECT_DIR / "results"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
RESIDUAL_STRENGTH_GRID = (0.0, 0.025, 0.05, 0.1)
ARCHITECTURE = "resnet50_layer3_1024x14x14_asa_aca_128"
TRAINING_PROTOCOL = "deepfashion_anno_fine_v1_rebuilt_supcon_drift_v6"


@dataclass(frozen=True)
class TaskSpec:
    index: int
    key: str
    display_name: str
    text_name: str
    start: int
    stop: int


TASKS = (
    TaskSpec(0, "texture", "Texture", "texture pattern", 0, 7),
    TaskSpec(1, "sleeve", "Sleeve", "sleeve style", 7, 10),
    TaskSpec(2, "dress_length", "Dress Length", "dress length", 10, 13),
    TaskSpec(3, "neckline", "Neckline", "neckline style", 13, 17),
    TaskSpec(4, "fabric", "Fabric", "fabric type", 17, 23),
    TaskSpec(5, "style_fit", "Style/Fit", "fit style", 23, 26),
)


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-4
    backbone_learning_rate: float = 1e-4
    head_learning_rate: float = 2e-4
    prototype_learning_rate: float = 1e-3
    prototype_loss_weight: float = 0.1
    prototype_margin: float = 0.05
    weight_decay: float = 0.0
    margin: float = 0.2
    embedding_dim: int = 128
    ema_decay: float = 0.99
    temperature: float = 0.07
    num_workers: int = 2
    num_triplets: int = 5000
    seed: int = 42
    log_interval: int = 50
    step_size: int = 5
    decay_rate: float = 0.9
    pretrained_backbone: bool = True
    classification_loss_weight: float = 0.25
    label_smoothing: float = 0.1
    contrastive_temperature: float = 0.3
    kd_weight: float = 1e-4
    activation_checkpointing: bool = False

    def __post_init__(self):
        if self.seed != 42 or self.epochs != 20 or self.num_triplets != 5000:
            raise ValueError("The formal protocol is fixed to seed=42, epochs=20, triplets=5000")
        if self.batch_size <= 0 or self.num_workers < 0:
            raise ValueError("Invalid batch size or worker count")
        if not 0 <= self.prototype_margin < 1 or self.weight_decay < 0 or self.prototype_loss_weight < 0:
            raise ValueError("Invalid prototype margin, weight decay or auxiliary weight")

    def to_dict(self):
        return asdict(self)

    def auxiliary_weight(self, epoch: int) -> float:
        return self.prototype_loss_weight * min(1.0, max(0.0, (epoch - 1) / 4.0))

    def auxiliary_margin(self, epoch: int) -> float:
        return self.prototype_margin * min(1.0, max(0.0, (epoch - 1) / 4.0))


@dataclass(frozen=True)
class StatAConfig:
    anchor_ratio: float = 0.01
    n_neighbors: int = 3
    max_iter: int = 10
    inner_iter: int = 5
    likelihood_temperature: float = 50.0
    lambda_y_hat: float = 1.0
    lambda_laplacian: float = 1.0
    covariance_epsilon: float = 1e-4

    def __post_init__(self):
        if self.anchor_ratio <= 0 or self.n_neighbors <= 0:
            raise ValueError("StatA anchor ratio and neighbor count must be positive")
        if self.max_iter <= 0 or self.inner_iter <= 0:
            raise ValueError("StatA iteration counts must be positive")
        if self.likelihood_temperature <= 0 or self.covariance_epsilon <= 0:
            raise ValueError("StatA temperatures and covariance floor must be positive")

    def to_dict(self):
        return asdict(self)


def config_hash(payload) -> str:
    if hasattr(payload, "to_dict"):
        payload = payload.to_dict()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ensure_output_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(PROJECT_DIR)
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside {PROJECT_DIR}: {resolved}") from exc
    try:
        resolved.relative_to(DATASET_ROOT)
    except ValueError:
        return resolved
    raise ValueError(f"Refusing to write inside read-only dataset: {resolved}")


def prepare_output_dirs() -> None:
    for path in (MANIFEST_DIR, CHECKPOINT_DIR, LOG_DIR, RESULT_DIR, ARTIFACT_DIR):
        ensure_output_path(path).mkdir(parents=True, exist_ok=True)
