from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .config import StatAConfig


@dataclass(frozen=True)
class StatAResult:
    refined_features: torch.Tensor
    posteriors: torch.Tensor
    adapted_means: torch.Tensor
    covariance: torch.Tensor


class StatATTA:
    """Label-free task-block statistical refinement in a frozen feature space.
    features [N,D], anchors [C,D], and known task IDs define the full input.
    Source directions initialize soft assignments; mutual cosine-KNN gives
    a symmetric normalized graph. Gaussian diagonal evidence, graph messages
    and the source prior update assignments, means and floored variances.
    This recipe interpolates centers with unit descriptors. rho=0 preserves
    the original descriptor exactly; retrieval still scores descriptors.
    No fine-class truth or optimizer is accepted by the adaptation API."""

    def __init__(self, config: StatAConfig):
        self.config = config
        self.last_covariance: torch.Tensor | None = None

    def _affinity(self, features: torch.Tensor) -> torch.Tensor:
        count = features.shape[0]
        if count <= 1:
            return features.new_zeros((count, count))
        k = min(max(1, self.config.n_neighbors), count - 1)
        similarities = features @ features.T
        similarities.fill_diagonal_(float("-inf"))
        _, neighbors = similarities.topk(k, dim=1)
        directed = torch.zeros((count, count), dtype=torch.bool, device=features.device)
        directed.scatter_(1, neighbors, True)
        mutual = directed & directed.T
        positive = similarities.clamp_min(0.0)
        weights = torch.exp(
            (positive - 1.0) / max(self.config.graph_temperature, 1e-6)
        ) * mutual.to(features.dtype)
        weights.fill_diagonal_(0.0)
        degree = weights.sum(dim=1).clamp_min(1e-12)
        inverse_sqrt = degree.rsqrt()
        return inverse_sqrt[:, None] * weights * inverse_sqrt[None, :]

    def _adapt_block(self, features: torch.Tensor, anchors: torch.Tensor):
        logits = features @ anchors.T / self.config.temperature
        prior = F.softmax(logits, dim=1).clamp_min(1e-12)
        responsibilities = prior.clone()
        means = anchors.clone()

        squared = (features[:, None, :] - anchors[None, :, :]).square()
        shared_covariance = (responsibilities[:, :, None] * squared).sum(dim=(0, 1))
        shared_covariance /= responsibilities.sum().clamp_min(1e-12)
        covariance = shared_covariance.unsqueeze(0).expand(anchors.shape[0], -1).clone()
        covariance = covariance.clamp_min(self.config.covariance_epsilon)
        initial_covariance = covariance.clone()
        graph = self._affinity(features)

        for _ in range(self.config.max_iter):
            inverse_covariance = covariance.reciprocal()
            log_likelihood = -0.5 * (
                (features[:, None, :] - means[None, :, :]).square()
                * inverse_covariance[None, :, :]
            ).sum(dim=2)
            log_likelihood -= 0.5 * torch.log(covariance).sum(dim=1).unsqueeze(0)
            if bool(graph.count_nonzero()):
                log_likelihood += self.config.lambda_laplacian * (graph @ responsibilities)
            responsibilities = F.softmax(log_likelihood / 50.0 + prior.log(), dim=1)

            masses = responsibilities.sum(dim=0).clamp_min(1e-12)
            beta = masses / (self.config.alpha + masses)
            estimated_means = responsibilities.T @ features / masses.unsqueeze(1)
            estimated_means = F.normalize(estimated_means, p=2, dim=1)
            means = F.normalize(
                beta.unsqueeze(1) * estimated_means + (1.0 - beta).unsqueeze(1) * anchors,
                p=2,
                dim=1,
            )
            residual = (features[:, None, :] - means[None, :, :]).square()
            estimated_covariance = (
                responsibilities[:, :, None] * residual
            ).sum(dim=0) / masses.unsqueeze(1)
            anchor_delta = (anchors - means).square()
            covariance = (
                beta.unsqueeze(1) * estimated_covariance
                + (1.0 - beta).unsqueeze(1) * (initial_covariance + anchor_delta)
            ).clamp_min(self.config.covariance_epsilon)
        return responsibilities, means, covariance

    @torch.no_grad()
    def adapt(
        self,
        features: torch.Tensor,
        initial_anchors: torch.Tensor,
        task_ids: torch.Tensor,
        anchor_task_ids: torch.Tensor,
    ) -> StatAResult:
        if features.ndim != 2 or initial_anchors.ndim != 2:
            raise ValueError("features and initial_anchors must be rank-2 tensors")
        if features.shape[1] != initial_anchors.shape[1]:
            raise ValueError("Feature and anchor dimensions differ")
        if features.shape[0] == 0 or initial_anchors.shape[0] == 0:
            raise ValueError("features and initial_anchors must be non-empty")
        task_ids = torch.as_tensor(task_ids, dtype=torch.long, device=features.device)
        anchor_task_ids = torch.as_tensor(
            anchor_task_ids, dtype=torch.long, device=features.device
        )
        if task_ids.shape != (features.shape[0],):
            raise ValueError("task_ids must have one entry per feature")
        if anchor_task_ids.shape != (initial_anchors.shape[0],):
            raise ValueError("anchor_task_ids must have one entry per anchor")
        if not set(task_ids.tolist()).issubset(set(anchor_task_ids.tolist())):
            raise ValueError("Every feature task must have at least one anchor")
        original_features = features
        features = F.normalize(features.float(), p=2, dim=1)
        anchors = F.normalize(initial_anchors.to(features.device).float(), p=2, dim=1)
        posterior = features.new_zeros((features.shape[0], anchors.shape[0]))
        all_covariance = anchors.new_full(
            anchors.shape, self.config.covariance_epsilon
        )
        adapted_means = anchors.clone()
        for task_id in sorted(set(task_ids.tolist())):
            feature_mask = task_ids == task_id
            anchor_mask = anchor_task_ids == task_id
            block_posterior, block_means, block_covariance = self._adapt_block(
                features[feature_mask], anchors[anchor_mask]
            )
            feature_positions = torch.where(feature_mask)[0]
            anchor_positions = torch.where(anchor_mask)[0]
            posterior[feature_positions[:, None], anchor_positions[None, :]] = block_posterior
            adapted_means[anchor_positions] = block_means
            all_covariance[anchor_positions] = block_covariance
        if not bool(torch.isfinite(posterior).all()) or not bool(torch.isfinite(adapted_means).all()):
            raise FloatingPointError("StatA produced non-finite posterior values")
        row_sums = posterior.sum(dim=1)
        if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5):
            raise FloatingPointError("StatA posterior rows are not normalized")
        class_center = posterior @ adapted_means
        rho = self.config.refinement_weight
        # Preserve the original descriptor bit-for-bit when refinement is off.
        refined = original_features.clone() if rho == 0 else F.normalize(
            (1.0 - rho) * features + rho * class_center, p=2, dim=1)
        if not bool(torch.isfinite(refined).all()):
            raise FloatingPointError("StatA produced non-finite refined features")
        self.last_covariance = all_covariance.detach()
        return StatAResult(
            refined_features=refined,
            posteriors=posterior,
            adapted_means=adapted_means,
            covariance=all_covariance,
        )
