from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from release_runtime import output_root, data_root
import hashlib
import json


PROJECT_DIR = output_root("cub")
DATASET_ROOT = data_root("cub")
DATASET_KIND = "cub"
DATASET_NAME = "CUB-200-2011"
EXPECTED_RECORDS = 11_788
EXPECTED_CLASSES = 200
EXPECTED_OFFICIAL_TRAIN = 5_994
EXPECTED_OFFICIAL_TEST = 5_794
PREPROCESSING_POLICY = (
    "full_image_rgb_no_bbox_parts_attributes;"
    "train_resize512_randomcrop448_hflip;eval_resize512_centercrop448;imagenet_norm"
)
SUPPORTED_PROTOCOLS = ("classification_development", "classification_final")
DEVELOPMENT_SPLIT_POLICY = (
    "official_train_content_group_stratified_7_to_1;official_test_excluded"
)
FINAL_SPLIT_POLICY = "official_train_5994;official_test_5794"

# The record manifests stay frozen. Protocol v2 changes model training and
# evaluation, not the official image allocation.
EXPECTED_CLASSIFICATION_DEVELOPMENT_HASH = ""  # Recomputed on this user-owned dataset root.
EXPECTED_CLASSIFICATION_FINAL_HASH = ""  # Recomputed on this user-owned dataset root.

MANIFEST_DIR = PROJECT_DIR / "manifests"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
LOG_DIR = PROJECT_DIR / "logs"
RESULT_DIR = PROJECT_DIR / "results"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

ARCHITECTURE = "resnet50_layer3_1024x28x28_asa_aca_128"
TRAINING_PROTOCOL = "cub_official_fgic_proto_finetune_stata_drift_v2"
RESIDUAL_STRENGTH_GRID = (0.0, 0.025, 0.05, 0.1)


@dataclass(frozen=True)
class SuperCategory:
    index: int
    name_cn: str
    text_name: str


SUPER_CATEGORIES = (SuperCategory(0, "bird_species", "bird species"),)


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    micro_batch_size: int = 4
    epochs: int = 20
    learning_rate: float = 1e-4
    backbone_learning_rate: float = 1e-4
    head_learning_rate: float = 2e-4
    prototype_learning_rate: float = 1e-3
    prototype_loss_weight: float = 0.025
    margin: float = 0.2
    embedding_dim: int = 128
    ema_decay: float = 0.99
    temperature: float = 0.07
    contrastive_temperature: float = 0.3
    classification_loss_weight: float = 0.25
    label_smoothing: float = 0.1
    kd_weight: float = 1e-4
    num_workers: int = 2
    num_triplets: int = 5_000
    seed: int = 42
    log_interval: int = 50
    step_size: int = 5
    decay_rate: float = 0.9
    pretrained_backbone: bool = True
    activation_checkpointing: bool = False
    warm_start: bool = False

    def __post_init__(self):
        if self.seed != 42 or self.epochs != 20 or self.num_triplets != 5_000:
            raise ValueError("CUB protocol is fixed to seed=42, epochs=20, triplets=5000")
        if self.batch_size <= 0 or self.micro_batch_size <= 0:
            raise ValueError("Batch sizes must be positive")
        if self.batch_size % self.micro_batch_size:
            raise ValueError("Effective batch size must be divisible by micro batch size")
        if self.temperature <= 0 or self.contrastive_temperature <= 0:
            raise ValueError("Temperatures must be positive")

    def to_dict(self):
        return asdict(self)

    def auxiliary_weight(self, epoch: int) -> float:
        return self.prototype_loss_weight * min(1.0, max(0.0, (epoch - 1) / 4.0))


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
