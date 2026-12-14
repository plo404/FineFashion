from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import StatAConfig


@dataclass(frozen=True)
class StatAResult:
    posteriors: torch.Tensor
    adapted_means: torch.Tensor
    covariance: torch.Tensor
    neighbor_posteriors: torch.Tensor


class StatATTA:
    """Label-free Gaussian/graph estimation, separate from residual gating.
    Inputs are descriptors, source posteriors, training means and positive
    diagonal variances. Directed KNN supplies neighborhood messages. Soft
    assignment mass determines the target/source anchoring ratio; covariance
    updates retain the source variance and mean-shift correction, floored
    for stability. The caller constructs a gated descriptor residual from
    this state. No test labels, backward pass, or encoder updates are used."""

    def __init__(self, config: StatAConfig):
        self.config = config
        self.call_count = 0

    def _affinity(self, features: torch.Tensor) -> tuple[torch.Tensor, int]:
        count = features.shape[0]
        if count <= 1:
            return features.new_zeros((count, count)), 1
        k = min(self.config.n_neighbors, count - 1)
        similarities = features @ features.T
        similarities.fill_diagonal_(float("-inf"))
        values, neighbors = similarities.topk(k, dim=1)
        affinity = features.new_zeros((count, count))
        affinity.scatter_(1, neighbors, values.clamp_min(0))
        return affinity, k

    def _adapt_block(
        self,
        features: torch.Tensor,
        anchors: torch.Tensor,
        initial_posteriors: torch.Tensor,
        initial_covariance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        epsilon = self.config.covariance_epsilon
        prior = initial_posteriors.clamp_min(1e-12)
        prior = prior / prior.sum(dim=1, keepdim=True).clamp_min(1e-12)
        responsibilities = prior.clone()
        means = anchors.clone()

        initial_covariance = initial_covariance.clamp_min(epsilon)
        covariance = initial_covariance.clone()
        affinity, k = self._affinity(features)
        positive_edges = affinity.clamp_min(0)
        row_mass = positive_edges.sum(1, keepdim=True)
        neighbor_prior = (positive_edges @ prior) / row_mass.clamp_min(1e-12)
        neighbor_prior = torch.where(row_mass > 0, neighbor_prior, prior)
        graph_scale = (
            self.config.lambda_laplacian
            * self.config.likelihood_temperature
            / (2.0 * float(k))
        )

        for outer_iteration in range(self.config.max_iter + 1):
            for _ in range(self.config.inner_iter):
                residual = features[:, None, :] - means[None, :, :]
                likelihood = -0.5 * (
                    residual.square() / covariance[None, :, :]
                ).sum(dim=2)
                likelihood -= 0.5 * torch.log(covariance).sum(dim=1)[None, :]
                graph_message = affinity.T @ responsibilities + affinity @ responsibilities
                intermediate = likelihood + graph_scale * graph_message
                log_responsibilities = (
                    self.config.lambda_y_hat * prior.log()
                    + intermediate / self.config.likelihood_temperature
                )
                responsibilities = F.softmax(log_responsibilities, dim=1)

            if outer_iteration == self.config.max_iter:
                break
            masses = responsibilities.sum(dim=0).clamp_min(1e-12)
            alpha = self.config.anchor_ratio * features.shape[0]
            beta = masses / (alpha + masses)
            estimated_means = responsibilities.T @ features / masses[:, None]
            means = beta[:, None] * estimated_means + (1.0 - beta)[:, None] * anchors
            residual = features[:, None, :] - means[None, :, :]
            estimated_covariance = (
                responsibilities[:, :, None] * residual.square()
            ).sum(dim=0) / masses[:, None]
            anchor_displacement = (anchors - means).square()
            covariance = (
                beta[:, None] * estimated_covariance
                + (1.0 - beta)[:, None]
                * (initial_covariance + anchor_displacement)
            ).clamp_min(epsilon)

        return responsibilities, means, covariance, neighbor_prior

    @torch.no_grad()
    def adapt(
        self,
        features: torch.Tensor,
        initial_posteriors: torch.Tensor,
        initial_anchors: torch.Tensor,
        task_ids: torch.Tensor,
        anchor_task_ids: torch.Tensor,
        *,
        initial_covariance: torch.Tensor,
    ) -> StatAResult:
        self.call_count += 1
        if features.ndim != 2 or initial_anchors.ndim != 2:
            raise ValueError("features and initial_anchors must be rank-2 tensors")
        if features.shape[1] != initial_anchors.shape[1]:
            raise ValueError("Feature and anchor dimensions differ")
        if features.shape[0] == 0 or initial_anchors.shape[0] == 0:
            raise ValueError("features and initial_anchors must be non-empty")
        if initial_posteriors.shape != (features.shape[0], initial_anchors.shape[0]):
            raise ValueError("initial_posteriors must have shape [samples, anchors]")
        if initial_covariance.shape != initial_anchors.shape:
            raise ValueError("initial_covariance must have shape [anchors, dimensions]")
        if not all(bool(torch.isfinite(value).all()) for value in (features, initial_anchors, initial_covariance)):
            raise ValueError("Features and training statistics must be finite")
        if bool((initial_covariance <= 0).any()):
            raise ValueError("Training covariance must be strictly positive")

        device = features.device
        task_ids = torch.as_tensor(task_ids, dtype=torch.long, device=device)
        anchor_task_ids = torch.as_tensor(anchor_task_ids, dtype=torch.long, device=device)
        if task_ids.shape != (features.shape[0],):
            raise ValueError("task_ids must have one entry per feature")
        if anchor_task_ids.shape != (initial_anchors.shape[0],):
            raise ValueError("anchor_task_ids must have one entry per anchor")
        if not set(task_ids.tolist()).issubset(set(anchor_task_ids.tolist())):
            raise ValueError("Every feature task must have at least one anchor")

        features = F.normalize(features.float(), dim=1)
        # Unit embeddings live in Euclidean feature space. Their arithmetic
        # class means generally lie INSIDE the sphere, not on its surface.
        anchors = initial_anchors.to(device).float()
        priors = initial_posteriors.to(device).float()
        if not bool(torch.isfinite(priors).all()) or bool((priors < 0).any()):
            raise ValueError("initial_posteriors must be finite and non-negative")

        posterior = features.new_zeros((features.shape[0], anchors.shape[0]))
        adapted_means = anchors.clone()
        covariance = anchors.new_full(anchors.shape, self.config.covariance_epsilon)
        neighbors = torch.zeros_like(posterior)
        for task_id in sorted(set(task_ids.tolist())):
            feature_positions = torch.where(task_ids == task_id)[0]
            anchor_positions = torch.where(anchor_task_ids == task_id)[0]
            block_prior = priors[feature_positions][:, anchor_positions]
            block_posterior, block_means, block_covariance, block_neighbors = self._adapt_block(
                features[feature_positions], anchors[anchor_positions], block_prior,
                initial_covariance.to(device).float()[anchor_positions],
            )
            posterior[feature_positions[:, None], anchor_positions[None, :]] = block_posterior
            adapted_means[anchor_positions] = block_means
            covariance[anchor_positions] = block_covariance
            neighbors[feature_positions[:, None], anchor_positions[None, :]] = block_neighbors

        if not bool(torch.isfinite(posterior).all()):
            raise FloatingPointError("StatA produced non-finite posterior values")
        if not bool(torch.isfinite(adapted_means).all()) or not bool(torch.isfinite(covariance).all()):
            raise FloatingPointError("StatA produced non-finite Gaussian statistics")
        if bool((covariance < self.config.covariance_epsilon).any()):
            raise FloatingPointError("StatA covariance fell below its numerical floor")
        if not torch.allclose(
            posterior.sum(dim=1), torch.ones(features.shape[0], device=device), atol=1e-5
        ):
            raise FloatingPointError("StatA posterior rows are not normalized")
        return StatAResult(posterior, adapted_means, covariance, neighbors)
