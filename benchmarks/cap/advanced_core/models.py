from __future__ import annotations

import copy
import os
from contextlib import contextmanager, nullcontext

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50
from torch.utils.checkpoint import checkpoint


@contextmanager
def preserve_bn_recompute_statistics(module: nn.Module):
    """Recomputation must not count as another BatchNorm training batch."""
    buffers = [(buffer, buffer.detach().clone())
               for layer in module.modules() if isinstance(layer, nn.modules.batchnorm._BatchNorm)
               for buffer in (layer.running_mean, layer.running_var, layer.num_batches_tracked)
               if buffer is not None]
    try:
        yield
    finally:
        for buffer, saved in buffers:
            # Non-differentiable buffers: keep versions stable because BN
            # backward may retain aliases to running statistics.
            buffer.data.copy_(saved)


class ResNet50Layer3(nn.Module):
    """ResNet-50 truncated after layer3, as used by the original MCL-FIR run.

    The unused ``avgpool`` and ``fc`` modules are retained so historical
    checkpoints have exactly the same backbone state keys.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        source = resnet50(weights=weights)
        self.conv1 = source.conv1
        self.bn1 = source.bn1
        self.relu = source.relu
        self.maxpool = source.maxpool
        self.layer1 = source.layer1
        self.layer2 = source.layer2
        self.layer3 = source.layer3
        self.avgpool = source.avgpool
        self.fc = source.fc
        self.activation_checkpointing = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward_impl, images, use_reentrant=False,
                              preserve_rng_state=True,
                              context_fn=lambda: (nullcontext(), preserve_bn_recompute_statistics(self)))
        return self._forward_impl(images)

    def _forward_impl(self, images: torch.Tensor) -> torch.Tensor:
        features = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        features = self.layer1(features)
        features = self.layer2(features)
        return self.layer3(features)


class EMATeacher(nn.Module):
    """Device-safe equivalent of the EMA wrapper in the original model."""

    def __init__(self, student: nn.Module, decay: float):
        super().__init__()
        self.decay = float(decay)
        # Keep the historical alias so old state_dict keys load strictly.
        self.model = student
        self.ema_model = copy.deepcopy(student)
        self.ema_model.requires_grad_(False)
        self.ema_model.eval()

    @torch.no_grad()
    def update(self) -> None:
        for ema_parameter, parameter in zip(
            self.ema_model.parameters(), self.model.parameters()
        ):
            ema_parameter.mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)
        for ema_buffer, buffer in zip(self.ema_model.buffers(), self.model.buffers()):
            ema_buffer.copy_(buffer)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.ema_model.eval()
        return self.ema_model(images)


class ASENetV2Advanced(nn.Module):
    """Task-conditioned image encoder; no test fine-class labels enter forward.
    Input: images [N,3,H,W] and two frozen CLIP task vectors [N,512].
    ResNet layer3 produces [N,1024,H/16,W/16]. A 1x1 projection, ASA
    (spatial softmax), and ACA (channel sigmoid) produce unit [N,128]
    descriptors. Training additionally returns pooled student/EMA features
    for the existing teacher constraint; inference returns descriptors only.
    The teacher receives no direct gradient and is updated explicitly by EMA."""

    def __init__(self, backbone: nn.Module, embedding_dim: int = 128, ema_decay: float = 0.99):
        super().__init__()
        if embedding_dim != 128:
            raise ValueError("The reproduced MCL-FIR ASENet_V2 requires embedding_dim=128")
        self.backbonenet = backbone
        self.embedding_dim = int(embedding_dim)
        self.teacher = EMATeacher(self.backbonenet, ema_decay)
        self.attr_transform1 = nn.Linear(512, 128)
        self.conv1 = nn.Conv2d(1024, 128, kernel_size=1, stride=1)
        self.img_bn1 = nn.BatchNorm2d(128)
        # Retained for strict compatibility with the historical checkpoint.
        self.attr_transform2 = nn.Linear(512, 128)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 128)

    def spatial_attention(
        self, features: torch.Tensor, text0: torch.Tensor, text1: torch.Tensor
    ) -> torch.Tensor:
        image = torch.tanh(self.img_bn1(features))
        attribute = self.attr_transform1(text0 + text1).unsqueeze(-1).unsqueeze(-1)
        attribute = attribute.expand(-1, -1, features.shape[-2], features.shape[-1])
        attention = (attribute * image).sum(dim=1, keepdim=True) / (128.0**0.5)
        return F.softmax(attention.flatten(2), dim=2).view_as(attention)

    def channel_attention(
        self, pooled: torch.Tensor, text0: torch.Tensor, text1: torch.Tensor
    ) -> torch.Tensor:
        attribute = self.attr_transform1(text0 + text1)
        mask = torch.cat((pooled, attribute), dim=1)
        return torch.sigmoid(self.fc2(F.relu(self.fc1(mask), inplace=True)))

    def encode_student(
        self, images: torch.Tensor, text0: torch.Tensor, text1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_features = self.backbonenet(images)
        if raw_features.ndim != 4 or raw_features.shape[1] != 1024:
            raise RuntimeError(
                "MCL-FIR backbone contract violated: expected NCHW with 1024 channels, "
                f"received {tuple(raw_features.shape[1:])}"
            )
        return self.encode_from_raw(raw_features, text0, text1), raw_features

    def encode_from_raw(
        self, raw_features: torch.Tensor, text0: torch.Tensor, text1: torch.Tensor
    ) -> torch.Tensor:
        """Apply task-conditioned ASA/ACA while reusing one image backbone pass."""
        if raw_features.ndim != 4 or raw_features.shape[1] != 1024:
            raise RuntimeError("Expected layer3 NCHW features with 1024 channels")
        features = self.conv1(raw_features)
        features = features * self.spatial_attention(features, text0, text1)
        pooled = features.flatten(2).sum(dim=2)
        embedding = pooled * self.channel_attention(pooled, text0, text1)
        return F.normalize(embedding, p=2, dim=1)

    def forward(
        self,
        images: torch.Tensor,
        text0: torch.Tensor,
        text1: torch.Tensor,
        *,
        inference: bool = False,
        augmented_images: torch.Tensor | None = None,
    ):
        embedding, raw_features = self.encode_student(images, text0, text1)
        if inference:
            return embedding
        teacher_images = images if augmented_images is None else augmented_images
        teacher_features = self.teacher(teacher_images)
        student_vector = raw_features.flatten(2).mean(dim=2)
        teacher_vector = teacher_features.flatten(2).mean(dim=2)
        return embedding, student_vector, teacher_vector

    @torch.no_grad()
    def update_teacher(self) -> None:
        self.teacher.update()

    @torch.no_grad()
    def get_heatmaps(
        self, images: torch.Tensor, text0: torch.Tensor, text1: torch.Tensor
    ) -> torch.Tensor:
        features = self.conv1(self.backbonenet(images))
        return self.spatial_attention(features, text0, text1)


class TaskSupervisedContrastive(nn.Module):
    """Task-local SupCon: all other same-value samples are positives."""

    def __init__(self, temperature: float = 0.3):
        super().__init__()
        if temperature <= 0:
            raise ValueError("Contrastive temperature must be positive")
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or values.shape != (features.shape[0],):
            raise ValueError("Features must be [N,D], task values [N]")
        if features.shape[0] < 2:
            return features.sum() * 0
        z = F.normalize(features, dim=1)
        logits = z @ z.T / self.temperature
        nonself = ~torch.eye(len(z), dtype=torch.bool, device=z.device)
        positives = values.to(z.device)[:, None].eq(values.to(z.device)[None, :]) & nonself
        valid = positives.any(1)
        if not bool(valid.any()):
            return features.sum() * 0
        log_probs = logits - logits.masked_fill(~nonself, float("-inf")).logsumexp(1, keepdim=True)
        positive_log_probs = log_probs.masked_fill(~positives, 0).sum(1)
        return -(positive_log_probs[valid] / positives.sum(1)[valid]).mean()


class AutomaticWeightedLoss(nn.Module):
    """Bounded metric weighting: sum_j exp(-clip(s_j,-5,5))*L_j+clip(s_j,-5,5).
    Only the triplet and within-batch contrastive terms enter here.
    Classifier, teacher and prototype terms have separate coefficients."""

    def __init__(self, number_of_losses: int):
        super().__init__()
        self.number_of_losses = int(number_of_losses)
        self.params = nn.Parameter(torch.ones(number_of_losses))

    def forward(self, *losses: torch.Tensor) -> torch.Tensor:
        if len(losses) != self.number_of_losses:
            raise ValueError(f"Expected {self.number_of_losses} losses, received {len(losses)}")
        total = losses[0].new_zeros(())
        for parameter, loss in zip(self.params, losses):
            bounded = parameter.clamp(-5.0, 5.0)
            total = total + torch.exp(-bounded) * loss + bounded
        return total


class TaskMaskedLinearHead(nn.Module):
    """Scale-matched linear classifier restricted to the known task.

    The fixed temperature matches Proto-CAM's logit scale while deliberately
    retaining the conventional affine hyperplane (unnormalized weights+bias).
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        class_to_task: torch.Tensor,
        temperature: float = 0.07,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        mapping = torch.as_tensor(class_to_task, dtype=torch.long)
        if mapping.shape != (num_classes,):
            raise ValueError("class_to_task must have one entry per class")
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.temperature = float(temperature)
        self.register_buffer("class_to_task", mapping, persistent=False)

    def forward(self, embeddings: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(embeddings) / self.temperature
        tasks = torch.as_tensor(task_ids, dtype=torch.long, device=logits.device)
        if tasks.shape != (logits.shape[0],):
            raise ValueError("task_ids must have one entry per embedding")
        allowed = tasks[:, None].eq(self.class_to_task[None, :])
        return logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)


def task_masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    task_ids: torch.Tensor,
    class_to_task: torch.Tensor,
    *,
    label_smoothing: float,
) -> torch.Tensor:
    """Label smoothing over legal values of the selected task only.

    ``torch.cross_entropy(..., label_smoothing=...)`` would spread smoothing
    mass onto the 20+ masked classes and turn their finite-min logits into a
    catastrophic loss. This is the exact matched counterpart of ProtoCAMHead.
    """
    mapping = class_to_task.to(logits.device)
    targets = targets.to(logits.device).long()
    task_ids = task_ids.to(logits.device).long()
    if not torch.equal(mapping[targets], task_ids):
        raise ValueError("A target was paired with the wrong DeepFashion task")
    allowed = task_ids[:, None].eq(mapping[None, :])
    log_probabilities = F.log_softmax(logits, dim=1)
    nll = -log_probabilities.gather(1, targets[:, None]).squeeze(1)
    smooth = -log_probabilities.masked_fill(~allowed, 0.0).sum(dim=1)
    smooth = smooth / allowed.sum(dim=1).clamp_min(1)
    return ((1.0 - label_smoothing) * nll + label_smoothing * smooth).mean()


def build_embedding_model(
    embedding_dim: int, ema_decay: float, pretrained: bool
) -> ASENetV2Advanced:
    return ASENetV2Advanced(
        ResNet50Layer3(pretrained=pretrained),
        embedding_dim=embedding_dim,
        ema_decay=ema_decay,
    )
