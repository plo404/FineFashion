from __future__ import annotations

import copy
import os
from contextlib import contextmanager, nullcontext

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import ResNet50_Weights, resnet50


@contextmanager
def preserve_bn_recompute_statistics(module: nn.Module):
    buffers = [
        (buffer, buffer.detach().clone())
        for layer in module.modules()
        if isinstance(layer, nn.modules.batchnorm._BatchNorm)
        for buffer in (layer.running_mean, layer.running_var, layer.num_batches_tracked)
        if buffer is not None
    ]
    try:
        yield
    finally:
        for buffer, saved in buffers:
            buffer.data.copy_(saved)


class ResNet50Layer3(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        source = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = (
            source.conv1, source.bn1, source.relu, source.maxpool
        )
        self.layer1, self.layer2, self.layer3 = source.layer1, source.layer2, source.layer3
        self.avgpool, self.fc = source.avgpool, source.fc
        self.activation_checkpointing = False

    def _forward_impl(self, images: torch.Tensor) -> torch.Tensor:
        value = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        return self.layer3(self.layer2(self.layer1(value)))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(
                self._forward_impl, images, use_reentrant=False, preserve_rng_state=True,
                context_fn=lambda: (nullcontext(), preserve_bn_recompute_statistics(self)),
            )
        return self._forward_impl(images)


class EMATeacher(nn.Module):
    def __init__(self, student: nn.Module, decay: float):
        super().__init__()
        self.decay = float(decay)
        self.model = student
        self.ema_model = copy.deepcopy(student)
        self.ema_model.requires_grad_(False).eval()

    @torch.no_grad()
    def update(self) -> None:
        for ema, source in zip(self.ema_model.parameters(), self.model.parameters()):
            ema.mul_(self.decay).add_(source.detach(), alpha=1.0 - self.decay)
        for ema, source in zip(self.ema_model.buffers(), self.model.buffers()):
            ema.copy_(source)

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
            raise ValueError("MCL-FIR requires a 128-dimensional embedding")
        self.backbonenet = backbone
        self.embedding_dim = embedding_dim
        self.teacher = EMATeacher(backbone, ema_decay)
        self.attr_transform1 = nn.Linear(512, 128)
        self.conv1 = nn.Conv2d(1024, 128, 1)
        self.img_bn1 = nn.BatchNorm2d(128)
        self.attr_transform2 = nn.Linear(512, 128)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 128)

    def spatial_attention(self, features, text0, text1):
        image = torch.tanh(self.img_bn1(features))
        attribute = self.attr_transform1(text0 + text1)[:, :, None, None]
        attribute = attribute.expand(-1, -1, features.shape[-2], features.shape[-1])
        attention = (attribute * image).sum(1, keepdim=True) / (128.0 ** 0.5)
        return F.softmax(attention.flatten(2), dim=2).view_as(attention)

    def channel_attention(self, pooled, text0, text1):
        attribute = self.attr_transform1(text0 + text1)
        return torch.sigmoid(self.fc2(F.relu(self.fc1(torch.cat((pooled, attribute), 1)), inplace=True)))

    def encode_student(self, images, text0, text1):
        raw = self.backbonenet(images)
        if raw.ndim != 4 or raw.shape[1] != 1024:
            raise RuntimeError(f"Expected layer3 [B,1024,H,W], got {tuple(raw.shape)}")
        features = self.conv1(raw)
        pooled = (features * self.spatial_attention(features, text0, text1)).flatten(2).sum(2)
        embedding = pooled * self.channel_attention(pooled, text0, text1)
        return F.normalize(embedding, dim=1), raw

    def forward(self, images, text0, text1, *, inference=False, augmented_images=None):
        embedding, raw = self.encode_student(images, text0, text1)
        if inference:
            return embedding
        teacher = self.teacher(images if augmented_images is None else augmented_images)
        return embedding, raw.flatten(2).mean(2), teacher.flatten(2).mean(2)

    @torch.no_grad()
    def update_teacher(self):
        self.teacher.update()


class TaskSupervisedContrastive(nn.Module):
    def __init__(self, temperature: float = 0.3):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or targets.shape != (len(features),):
            raise ValueError("SupCon expects [N,D] features and [N] targets")
        z = F.normalize(features, dim=1)
        nonself = ~torch.eye(len(z), dtype=torch.bool, device=z.device)
        positives = targets[:, None].eq(targets[None, :]) & nonself
        valid = positives.any(1)
        if not bool(valid.any()):
            return features.sum() * 0.0
        logits = z @ z.T / self.temperature
        log_prob = logits - logits.masked_fill(~nonself, float("-inf")).logsumexp(1, keepdim=True)
        return -(log_prob.masked_fill(~positives, 0).sum(1)[valid] / positives.sum(1)[valid]).mean()


class AutomaticWeightedLoss(nn.Module):
    """Bounded metric weighting: sum_j exp(-clip(s_j,-5,5))*L_j+clip(s_j,-5,5).
    Only the triplet and within-batch contrastive terms enter here.
    Classifier, teacher and prototype terms have separate coefficients."""
    def __init__(self, number_of_losses: int):
        super().__init__()
        self.number_of_losses = int(number_of_losses)
        self.params = nn.Parameter(torch.ones(number_of_losses))

    def forward(self, *losses):
        if len(losses) != self.number_of_losses:
            raise ValueError("Unexpected number of losses")
        total = losses[0].new_zeros(())
        for parameter, loss in zip(self.params, losses):
            bounded = parameter.clamp(-5.0, 5.0)
            total = total + torch.exp(-bounded) * loss + bounded
        return total


class LinearClassificationHead(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int, temperature: float = 0.07):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.temperature = float(temperature)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.classifier(embeddings) / self.temperature


def build_embedding_model(embedding_dim: int, ema_decay: float, pretrained: bool):
    return ASENetV2Advanced(ResNet50Layer3(pretrained), embedding_dim, ema_decay)
