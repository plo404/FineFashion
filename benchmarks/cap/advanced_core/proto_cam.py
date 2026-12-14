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

    def training_logits(self, embeddings: torch.Tensor, task_ids: torch.Tensor,
                        training_targets: torch.Tensor, margin: float) -> torch.Tensor:
        """Additive cosine margin is used ONLY in supervised train loss."""
        if not 0 <= margin < 1:
            raise ValueError("The cosine margin must be in [0, 1)")
        tasks = torch.as_tensor(task_ids, dtype=torch.long, device=embeddings.device)
        truth = torch.as_tensor(training_targets, dtype=torch.long, device=embeddings.device)
        if truth.shape != (embeddings.shape[0],) or bool(((truth < 0) | (truth >= self.num_classes)).any()):
            raise ValueError("Invalid training prototype targets")
        if not torch.equal(self.class_to_task[truth], tasks) or not bool(self.active_class_mask[truth].all()):
            raise ValueError("Training target does not belong to the known task")
        logits = self(embeddings, tasks)
        penalty = torch.zeros_like(logits)
        penalty.scatter_(1, truth[:, None], float(margin) / self.temperature)
        return logits - penalty

    @torch.no_grad()
    def initialize_from_training_sums(self, sums: torch.Tensor, counts: torch.Tensor,
                                      active_ids: torch.Tensor) -> None:
        ids = active_ids.to(self.prototypes.device).long()
        if bool((counts[ids] <= 0).any()):
            raise ValueError("Cannot initialize an unobserved training value")
        directions = sums[ids] / counts[ids, None]
        if not bool(torch.isfinite(directions).all()) or bool((directions.norm(dim=1) < 1e-12).any()):
            raise ValueError("Training prototype directions must be finite and nonzero")
        self.prototypes[ids] = F.normalize(directions, dim=1)

    @torch.no_grad()
    def normalized_prototypes(self) -> torch.Tensor:
        return F.normalize(self.prototypes, p=2, dim=1)
