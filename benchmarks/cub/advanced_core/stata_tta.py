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

    def _affinity(self, features):
        count = len(features)
        if count <= 1:
            return features.new_zeros((count, count)), 1
        k = min(self.config.n_neighbors, count - 1)
        similarities = features @ features.T
        similarities.fill_diagonal_(float("-inf"))
        values, neighbors = similarities.topk(k, dim=1)
        affinity = features.new_zeros((count, count))
        affinity.scatter_(1, neighbors, values.clamp_min(0))
        return affinity, k

    def _adapt_block(self, features, anchors, prior, initial_covariance):
        prior = prior.clamp_min(1e-12)
        prior = prior / prior.sum(1, keepdim=True).clamp_min(1e-12)
        responsibilities = prior.clone()
        means = anchors.clone()
        covariance = initial_covariance.clamp_min(self.config.covariance_epsilon).clone()
        affinity, k = self._affinity(features)
        row_mass = affinity.sum(1, keepdim=True)
        neighbors = (affinity @ prior) / row_mass.clamp_min(1e-12)
        neighbors = torch.where(row_mass > 0, neighbors, prior)
        graph_scale = (
            self.config.lambda_laplacian * self.config.likelihood_temperature / (2.0 * k)
        )
        for outer in range(self.config.max_iter + 1):
            for _ in range(self.config.inner_iter):
                residual = features[:, None, :] - means[None, :, :]
                likelihood = -0.5 * (residual.square() / covariance[None]).sum(2)
                likelihood -= 0.5 * torch.log(covariance).sum(1)[None]
                graph = affinity.T @ responsibilities + affinity @ responsibilities
                logits = self.config.lambda_y_hat * prior.log()
                logits += (likelihood + graph_scale * graph) / self.config.likelihood_temperature
                responsibilities = F.softmax(logits, dim=1)
            if outer == self.config.max_iter:
                break
            masses = responsibilities.sum(0).clamp_min(1e-12)
            alpha = self.config.anchor_ratio * len(features)
            beta = masses / (alpha + masses)
            estimated = responsibilities.T @ features / masses[:, None]
            means = beta[:, None] * estimated + (1 - beta)[:, None] * anchors
            residual = features[:, None, :] - means[None, :, :]
            estimated_covariance = (
                responsibilities[:, :, None] * residual.square()
            ).sum(0) / masses[:, None]
            covariance = (
                beta[:, None] * estimated_covariance
                + (1 - beta)[:, None] * (initial_covariance + (anchors - means).square())
            ).clamp_min(self.config.covariance_epsilon)
        return responsibilities, means, covariance, neighbors

    @torch.no_grad()
    def adapt(
        self,
        features: torch.Tensor,
        initial_posteriors: torch.Tensor,
        initial_anchors: torch.Tensor,
        *,
        initial_covariance: torch.Tensor,
    ) -> StatAResult:
        self.call_count += 1
        if features.ndim != 2 or initial_anchors.ndim != 2:
            raise ValueError("Features and anchors must be matrices")
        if initial_posteriors.shape != (len(features), len(initial_anchors)):
            raise ValueError("Posterior shape mismatch")
        if initial_covariance.shape != initial_anchors.shape:
            raise ValueError("Covariance shape mismatch")
        if features.shape[1] != initial_anchors.shape[1]:
            raise ValueError("Feature dimension mismatch")
        if not all(bool(torch.isfinite(x).all()) for x in (
            features, initial_posteriors, initial_anchors, initial_covariance
        )):
            raise ValueError("StatA inputs must be finite")
        if bool((initial_covariance <= 0).any()):
            raise ValueError("Covariance must be positive")
        normalized = F.normalize(features.float(), dim=1)
        result = self._adapt_block(
            normalized, initial_anchors.to(features.device).float(),
            initial_posteriors.to(features.device).float(),
            initial_covariance.to(features.device).float(),
        )
        output = StatAResult(*result)
        if not all(bool(torch.isfinite(x).all()) for x in (
            output.posteriors, output.adapted_means, output.covariance, output.neighbor_posteriors
        )):
            raise FloatingPointError("StatA produced non-finite output")
        if not torch.allclose(
            output.posteriors.sum(1), torch.ones(len(features), device=features.device), atol=1e-5
        ):
            raise FloatingPointError("StatA posterior rows are not normalized")
        return output
