from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProtoCAMHead(nn.Module):
    """Trainable class directions in descriptor space, not a spatial CAM.
    Normalize descriptors [B,128] and directions [C,128], then compute
    cosines / temperature. The known task masks unrelated classes;
    inactive/open-set class IDs cannot supervise the head. Label smoothing
    and optional alignment are applied by the dataset training recipe.
    Gradients reach both the student descriptor path and prototype vectors.
    At retrieval time only descriptor cosine is used, never these posteriors."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        temperature: float = 0.07,
        class_to_task: torch.Tensor | None = None,
        active_class_ids: torch.Tensor | None = None,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.embedding_dim = int(embedding_dim)
        self.num_classes = int(num_classes)
        self.temperature = float(temperature)
        self.prototypes = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.prototypes)
        if class_to_task is None:
            class_to_task = torch.zeros(num_classes, dtype=torch.long)
            self.has_task_mapping = False
        else:
            class_to_task = torch.as_tensor(class_to_task, dtype=torch.long)
            if class_to_task.shape != (num_classes,):
                raise ValueError("class_to_task must have one entry per prototype")
            self.has_task_mapping = True
        # The mapping is derived from the manifest and deliberately omitted from
        # state_dict, preserving compatibility with the already trained checkpoints.
        self.register_buffer("class_to_task", class_to_task, persistent=False)
        active_mask = torch.ones(num_classes, dtype=torch.bool)
        if active_class_ids is not None:
            active_mask.zero_()
            active_ids = torch.as_tensor(active_class_ids, dtype=torch.long)
            if active_ids.numel() == 0 or bool(((active_ids < 0) | (active_ids >= num_classes)).any()):
                raise ValueError("active_class_ids must contain legal prototype indices")
            active_mask[active_ids] = True
        self.register_buffer("active_class_mask", active_mask, persistent=False)

    def cosine_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        embeddings = F.normalize(embeddings, p=2, dim=1)
        prototypes = F.normalize(self.prototypes, p=2, dim=1)
        return embeddings @ prototypes.T

    def forward(
        self,
        embeddings: torch.Tensor,
        task_ids: torch.Tensor | None = None,
        *,
        temperature: float | None = None,
    ) -> torch.Tensor:
        logits = self.cosine_logits(embeddings) / float(temperature or self.temperature)
        if task_ids is not None:
            if not self.has_task_mapping:
                raise ValueError("task_ids were provided without a class_to_task mapping")
            task_ids = torch.as_tensor(task_ids, device=logits.device, dtype=torch.long)
            if task_ids.shape != (logits.shape[0],):
                raise ValueError("task_ids must have one entry per embedding")
            allowed = task_ids[:, None].eq(self.class_to_task[None, :])
            allowed = allowed & self.active_class_mask[None, :]
            if not bool(allowed.any(dim=1).all()):
                raise ValueError("At least one prototype is required for every task")
            logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
        return logits

    def posterior(self, embeddings: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        return F.softmax(self(embeddings, task_ids), dim=1)

    def loss_components(
        self,
        embeddings: torch.Tensor,
        class_ids: torch.Tensor,
        task_ids: torch.Tensor,
        *,
        label_smoothing: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        class_ids = class_ids.long()
        task_ids = task_ids.long()
        if not bool(self.active_class_mask[class_ids].all()):
            raise ValueError("Inactive/open-set classes cannot supervise the prototype head")
        if self.has_task_mapping and not torch.equal(
            self.class_to_task[class_ids], task_ids.to(self.class_to_task.device)
        ):
            raise ValueError("A fine-grained class was paired with the wrong known task")
        logits = self(embeddings, task_ids)
        log_probabilities = F.log_softmax(logits, dim=1)
        negative_log_likelihood = -log_probabilities.gather(1, class_ids[:, None]).squeeze(1)
        allowed = task_ids[:, None].eq(self.class_to_task[None, :])
        allowed = allowed & self.active_class_mask[None, :]
        smooth_loss = -log_probabilities.masked_fill(~allowed, 0.0).sum(dim=1)
        smooth_loss = smooth_loss / allowed.sum(dim=1).clamp_min(1)
        classification = (
            (1.0 - label_smoothing) * negative_log_likelihood
            + label_smoothing * smooth_loss
        ).mean()
        target_prototypes = F.normalize(self.prototypes[class_ids], p=2, dim=1)
        compactness = (1.0 - (F.normalize(embeddings, p=2, dim=1) * target_prototypes).sum(dim=1)).mean()
        return classification, compactness

    def loss(
        self,
        embeddings: torch.Tensor,
        class_ids: torch.Tensor,
        task_ids: torch.Tensor | None = None,
        *,
        label_smoothing: float = 0.0,
        compact_weight: float = 0.0,
    ) -> torch.Tensor:
        if task_ids is None:
            return F.cross_entropy(self(embeddings), class_ids, label_smoothing=label_smoothing)
        classification, compactness = self.loss_components(
            embeddings, class_ids, task_ids, label_smoothing=label_smoothing
        )
        return classification + compact_weight * compactness

    @torch.no_grad()
    def normalized_prototypes(self) -> torch.Tensor:
        return F.normalize(self.prototypes, p=2, dim=1)
