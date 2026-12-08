from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .config import Config


@dataclass(frozen=True)
class Adapted:
    refined_features: torch.Tensor
    posteriors: torch.Tensor
    adapted_means: torch.Tensor
    covariance: torch.Tensor
    neighbor_posteriors: torch.Tensor


def unlabeled_training_anchors(features: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic train-feature clustering; there is no label argument."""
    if features.ndim != 2 or features.shape[0] < cfg.stata_anchors:
        raise ValueError('Not enough unlabeled training features for open-set anchors')
    x = F.normalize(features.float(), dim=1)
    generator = torch.Generator(device=x.device)
    generator.manual_seed(cfg.seed + 14013)
    selected = torch.randperm(len(x), generator=generator, device=x.device)[:cfg.stata_anchors]
    centers = x[selected].clone()
    for _ in range(12):
        choices = (x @ F.normalize(centers, dim=1).T).argmax(1)
        mass = torch.bincount(choices, minlength=cfg.stata_anchors).float()
        sums = torch.zeros_like(centers)
        sums.index_add_(0, choices, x)
        populated = mass > 0
        centers[populated] = sums[populated] / mass[populated, None]
    choices = (x @ F.normalize(centers, dim=1).T).argmax(1)
    mass = torch.bincount(choices, minlength=cfg.stata_anchors).float().clamp_min(1)
    sums = torch.zeros_like(centers)
    squares = torch.zeros_like(centers)
    sums.index_add_(0, choices, x)
    squares.index_add_(0, choices, x.square())
    means = sums / mass[:, None]
    covariance = (squares / mass[:, None] - means.square()).clamp_min(cfg.stata_covariance_floor)
    if bool(((torch.bincount(choices, minlength=cfg.stata_anchors) == 0)).any()):
        # Empty centers retain a stable direction and pooled covariance.
        empty = torch.bincount(choices, minlength=cfg.stata_anchors) == 0
        means[empty] = centers[empty]
        covariance[empty] = x.var(dim=0, unbiased=False).clamp_min(cfg.stata_covariance_floor)
    return means, covariance


def source_assignments(features: torch.Tensor, anchors: torch.Tensor, temperature: float = .07) -> torch.Tensor:
    return F.softmax(F.normalize(features, dim=1) @ F.normalize(anchors, dim=1).T / temperature, dim=1)


@torch.inference_mode()
def refine_from_state(features: torch.Tensor, state: Adapted, training_anchors: torch.Tensor,
                      *, rho: float, confidence_threshold: float = .95,
                      neighbor_margin: float = .1) -> torch.Tensor:
    """Reuse one label-free StatA state for pre-registered residual/gate settings."""
    if rho == 0:
        return features.clone()
    if not 0 < rho <= .2 or not .5 <= confidence_threshold <= 1 or not 0 <= neighbor_margin <= .5:
        raise ValueError('Residual or unsupervised gate parameters are out of range')
    x = F.normalize(features.float(), dim=1)
    anchors = training_anchors.to(x.device).float()
    prior = source_assignments(x, anchors)
    neighbor = state.neighbor_posteriors.to(x.device)
    posterior = state.posteriors.to(x.device)
    means = state.adapted_means.to(x.device)
    drift = posterior @ means - prior @ anchors
    confidence = prior.max(1).values < confidence_threshold
    agreement = neighbor.argmax(1) == posterior.argmax(1)
    top2 = neighbor.topk(min(2, neighbor.shape[1]), dim=1).values
    margin = top2[:, 0] - top2[:, -1] if top2.shape[1] > 1 else top2[:, 0]
    gate = confidence & agreement & (margin >= neighbor_margin)
    refined = F.normalize(x + rho * drift * gate[:, None], dim=1)
    if not bool(torch.isfinite(refined).all()):
        raise FloatingPointError('Refined open-set features are non-finite')
    return refined


class OpenSetStatATTA:
    """Sparse whole-batch transductive StatA for unseen merchandise IDs.

    Neither adapt nor its private helpers receive any item IDs or test truth.
    Graph construction is exact cosine KNN in chunks and never allocates NxN.
    """
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.call_count = 0

    def _knn(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(x)
        k = min(self.cfg.stata_neighbors, max(n-1, 1))
        if n <= 1:
            return torch.zeros((n, 1), dtype=torch.long, device=x.device), x.new_zeros((n, 1))
        indices = torch.empty((n, k), dtype=torch.long, device=x.device)
        weights = x.new_empty((n, k))
        columns = x.T.contiguous()
        for left in range(0, n, 256):
            right = min(left + 256, n)
            cosine = x[left:right] @ columns
            rows = torch.arange(left, right, device=x.device)
            cosine[torch.arange(right-left, device=x.device), rows] = float('-inf')
            values, neighbors = cosine.topk(k, dim=1)
            indices[left:right] = neighbors
            weights[left:right] = values.clamp_min(0)
        # Mutual-KNN: every retained positive edge has its reverse.
        sources = torch.arange(n, device=x.device)[:, None].expand_as(indices)
        reverse = indices[indices].eq(sources[:, :, None]).any(-1)
        weights = weights * reverse.float()
        weights /= weights.sum(1, keepdim=True).clamp_min(1e-12)
        return indices, weights

    @staticmethod
    def _neighbor_message(assignments: torch.Tensor, neighbors: torch.Tensor, weights: torch.Tensor):
        local = (assignments[neighbors] * weights[:, :, None]).sum(1)
        has_neighbor = weights.sum(1) > 0
        return torch.where(has_neighbor[:, None], local, assignments)

    def _gaussian_log_likelihood(self, x: torch.Tensor, means: torch.Tensor, covariance: torch.Tensor):
        inverse = covariance.reciprocal()
        # Quadratic expansion avoids allocating [images, anchors, dimensions].
        return -.5 * (x.square() @ inverse.T - 2*x @ (means*inverse).T
                       + (means.square()*inverse).sum(1)[None, :]
                       + covariance.log().sum(1)[None, :])

    @torch.inference_mode()
    def adapt(self, *, features: torch.Tensor, initial_anchors: torch.Tensor,
              initial_covariance: torch.Tensor, rho: float | None = None) -> Adapted:
        self.call_count += 1
        cfg = self.cfg
        rho = cfg.rho if rho is None else float(rho)
        if rho < 0 or rho > .2:
            raise ValueError('StatA residual strength must be conservative')
        if features.ndim != 2 or initial_anchors.shape != initial_covariance.shape or features.shape[1] != initial_anchors.shape[1]:
            raise ValueError('Open-set feature/anchor/covariance shapes differ')
        if len(features) == 0 or len(initial_anchors) == 0:
            raise ValueError('Open-set adaptation needs features and anchors')
        if not all(bool(torch.isfinite(v).all()) for v in (features, initial_anchors, initial_covariance)):
            raise ValueError('Non-finite adaptation input')
        if bool((initial_covariance <= 0).any()):
            raise ValueError('Training covariance must be positive')
        x = F.normalize(features.float(), dim=1)
        anchors = initial_anchors.float()
        covariance = initial_covariance.float().clamp_min(cfg.stata_covariance_floor)
        prior = source_assignments(x, anchors)
        neighbors, weights = self._knn(x)
        neighbor_prior = self._neighbor_message(prior, neighbors, weights)
        responsibilities = prior.clone()
        means = anchors.clone()
        for outer in range(cfg.stata_outer_iter + 1):
            for _ in range(cfg.stata_inner_iter):
                likelihood = self._gaussian_log_likelihood(x, means, covariance)
                neighbor_message = self._neighbor_message(responsibilities, neighbors, weights)
                logits = (cfg.stata_prior_weight * prior.clamp_min(1e-12).log()
                          + likelihood / cfg.stata_likelihood_temperature
                          + cfg.stata_laplacian * neighbor_message)
                responsibilities = F.softmax(logits, dim=1)
            if outer == cfg.stata_outer_iter:
                break
            mass = responsibilities.sum(0).clamp_min(1e-12)
            alpha = cfg.stata_anchor_ratio * len(x)
            beta = mass / (mass + alpha)
            estimated = responsibilities.T @ x / mass[:, None]
            means = beta[:, None]*estimated + (1-beta[:, None])*anchors
            x2 = responsibilities.T @ x.square() / mass[:, None]
            variance = (x2 - 2*means*estimated + means.square()).clamp_min(cfg.stata_covariance_floor)
            covariance = (beta[:, None]*variance + (1-beta[:, None])*
                          (initial_covariance + (anchors-means).square())).clamp_min(cfg.stata_covariance_floor)
        if rho == 0:
            refined = features.clone()  # Exactly identical, even for non-unit synthetic input.
        else:
            provisional = Adapted(features, responsibilities, means, covariance, neighbor_prior)
            refined = refine_from_state(features, provisional, anchors, rho=rho)
        if not all(bool(torch.isfinite(v).all()) for v in (refined, responsibilities, means, covariance)):
            raise FloatingPointError('Open-set StatA produced non-finite state')
        if not bool(torch.allclose(responsibilities.sum(1), torch.ones(len(x), device=x.device), atol=1e-5)):
            raise FloatingPointError('Open-set posterior rows are not normalized')
        if bool((covariance < cfg.stata_covariance_floor).any()):
            raise FloatingPointError('Open-set covariance fell below its floor')
        return Adapted(refined, responsibilities, means, covariance, neighbor_prior)
