from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Dict, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class RetrievalMetrics:
    mAP: float
    macro_mAP: float
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    valid_queries: int
    skipped_queries: int
    gallery_size: int

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def evaluate_retrieval(
    scores: np.ndarray,
    query_targets: Sequence[int],
    gallery_targets: Sequence[int],
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
) -> RetrievalMetrics:
    scores = np.asarray(scores, dtype=np.float64).copy()
    query_targets = np.asarray(query_targets)
    gallery_targets = np.asarray(gallery_targets)
    if scores.shape != (len(query_targets), len(gallery_targets)):
        raise ValueError(
            f"Score shape {scores.shape} does not match "
            f"({len(query_targets)}, {len(gallery_targets)})"
        )
    if len(query_ids) != len(query_targets) or len(gallery_ids) != len(gallery_targets):
        raise ValueError("ID and target lengths differ")
    gallery_positions = defaultdict(list)
    for index, sample_id in enumerate(gallery_ids):
        gallery_positions[sample_id].append(index)
    for query_index, sample_id in enumerate(query_ids):
        for gallery_index in gallery_positions.get(sample_id, ()):
            scores[query_index, gallery_index] = -np.inf

    average_precisions = []
    class_average_precisions = defaultdict(list)
    hits = {1: 0, 5: 0, 10: 0}
    skipped = 0
    for query_index, target in enumerate(query_targets):
        relevant = gallery_targets == target
        if query_ids[query_index] in gallery_positions:
            for gallery_index in gallery_positions[query_ids[query_index]]:
                relevant[gallery_index] = False
        relevant_count = int(relevant.sum())
        if relevant_count == 0:
            skipped += 1
            continue
        ranking = np.argsort(-scores[query_index], kind="stable")
        ranked_relevant = relevant[ranking]
        cumulative = np.cumsum(ranked_relevant)
        relevant_ranks = np.flatnonzero(ranked_relevant)
        precision_at_relevant = cumulative[relevant_ranks] / (relevant_ranks + 1)
        average_precision = float(precision_at_relevant.sum() / relevant_count)
        average_precisions.append(average_precision)
        class_average_precisions[int(target)].append(average_precision)
        for k in hits:
            effective_k = min(k, len(ranked_relevant))
            hits[k] += int(bool(ranked_relevant[:effective_k].any()))

    valid = len(average_precisions)
    if valid == 0:
        return RetrievalMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0, skipped, len(gallery_targets))
    macro = np.mean([np.mean(values) for values in class_average_precisions.values()])
    return RetrievalMetrics(
        mAP=float(np.mean(average_precisions)),
        macro_mAP=float(macro),
        recall_at_1=hits[1] / valid,
        recall_at_5=hits[5] / valid,
        recall_at_10=hits[10] / valid,
        valid_queries=valid,
        skipped_queries=skipped,
        gallery_size=len(gallery_targets),
    )


def evaluate_with_supercategories(
    scores: np.ndarray,
    query_targets: Sequence[int],
    gallery_targets: Sequence[int],
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    query_supercats: Sequence[int],
    gallery_supercats: Sequence[int],
    supercat_names: Mapping[int, str],
) -> Dict[str, object]:
    output: Dict[str, object] = {
        "overall": evaluate_retrieval(scores, query_targets, gallery_targets, query_ids, gallery_ids).to_dict(),
        "per_supercategory": {},
    }
    query_supercats = np.asarray(query_supercats)
    gallery_supercats = np.asarray(gallery_supercats)
    for supercat_id in sorted(set(query_supercats.tolist())):
        query_indices = np.flatnonzero(query_supercats == supercat_id)
        gallery_indices = np.flatnonzero(gallery_supercats == supercat_id)
        subset = evaluate_retrieval(
            np.asarray(scores)[np.ix_(query_indices, gallery_indices)],
            np.asarray(query_targets)[query_indices],
            np.asarray(gallery_targets)[gallery_indices],
            [query_ids[index] for index in query_indices],
            [gallery_ids[index] for index in gallery_indices],
        )
        output["per_supercategory"][supercat_names[int(supercat_id)]] = subset.to_dict()
    return output


def classification_top1(logits: np.ndarray, targets: Sequence[int]) -> float:
    logits = np.asarray(logits)
    targets = np.asarray(targets)
    if logits.ndim != 2 or logits.shape[0] != len(targets):
        raise ValueError("Invalid logits/targets shape")
    if not len(targets):
        return 0.0
    return float(np.mean(np.argmax(logits, axis=1) == targets))


def evaluate_classification(
    logits: np.ndarray, targets: Sequence[int], class_names: Sequence[str]
) -> Dict[str, object]:
    """Standard FGIC accuracy report; macro accuracy is Aircraft's official metric."""
    values = np.asarray(logits, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    if values.ndim != 2 or values.shape != (len(truth), len(class_names)):
        raise ValueError("Classification logits do not match targets/classes")
    ranking = np.argsort(-values, axis=1, kind="stable")
    predictions = ranking[:, 0]
    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    np.add.at(confusion, (truth, predictions), 1)
    per_class = {}
    class_scores = []
    for class_id, name in enumerate(class_names):
        mask = truth == class_id
        accuracy = float(np.mean(predictions[mask] == class_id)) if bool(mask.any()) else None
        per_class[name] = {"class_id": class_id, "samples": int(mask.sum()), "accuracy": accuracy}
        if accuracy is not None:
            class_scores.append(accuracy)
    return {
        "top1_accuracy": float(np.mean(predictions == truth)) if len(truth) else 0.0,
        "top5_accuracy": float(np.mean((ranking[:, : min(5, values.shape[1])] == truth[:, None]).any(axis=1))) if len(truth) else 0.0,
        "macro_per_class_accuracy": float(np.mean(class_scores)) if class_scores else 0.0,
        "mean_per_class_accuracy": float(np.mean(class_scores)) if class_scores else 0.0,
        "samples": int(len(truth)),
        "classes_with_samples": int(len(class_scores)),
        "per_class": per_class,
        "confusion_matrix_true_rows_predicted_columns": confusion.tolist(),
    }


def paired_classification_statistics(
    reference_logits: np.ndarray,
    candidate_logits: np.ndarray,
    targets: Sequence[int],
    *,
    iterations: int = 10_000,
    seed: int = 42,
) -> Dict[str, object]:
    truth = np.asarray(targets, dtype=np.int64)
    reference = np.argmax(np.asarray(reference_logits), axis=1) == truth
    candidate = np.argmax(np.asarray(candidate_logits), axis=1) == truth
    if reference.shape != candidate.shape or reference.shape != truth.shape:
        raise ValueError("Paired classification inputs must have equal sample counts")
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        samples[index] = delta[rng.integers(0, len(delta), len(delta))].mean()
    by_class = np.asarray([delta[truth == class_id].mean() for class_id in np.unique(truth)])
    class_samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        class_samples[index] = by_class[rng.integers(0, len(by_class), len(by_class))].mean()
    ref_only = int(np.sum(reference & ~candidate))
    candidate_only = int(np.sum(~reference & candidate))
    discordant = ref_only + candidate_only
    tail = min(ref_only, candidate_only)
    if discordant:
        log_terms = [
            math.lgamma(discordant + 1) - math.lgamma(k + 1)
            - math.lgamma(discordant - k + 1) - discordant * math.log(2.0)
            for k in range(tail + 1)
        ]
        maximum = max(log_terms)
        exact_p = min(1.0, 2.0 * math.exp(maximum) * sum(math.exp(x - maximum) for x in log_terms))
    else:
        exact_p = 1.0
    return {
        "top1_delta": float(delta.mean()),
        "image_bootstrap_95ci": [float(x) for x in np.quantile(samples, (0.025, 0.975))],
        "class_bootstrap_95ci": [float(x) for x in np.quantile(class_samples, (0.025, 0.975))],
        "mcnemar_exact_two_sided_p": float(exact_p),
        "reference_only_correct": ref_only,
        "candidate_only_correct": candidate_only,
        "iterations": iterations,
        "scope_note": "Fixed seed-42 checkpoints; not training-seed uncertainty.",
    }


def query_average_precisions(
    scores: np.ndarray,
    query_targets: Sequence[int],
    gallery_targets: Sequence[int],
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
) -> np.ndarray:
    """Return AP per query; skipped queries are represented by NaN."""
    scores = np.asarray(scores, dtype=np.float64).copy()
    query_targets = np.asarray(query_targets)
    gallery_targets = np.asarray(gallery_targets)
    if scores.shape != (len(query_targets), len(gallery_targets)):
        raise ValueError("Score shape does not match query/gallery targets")
    gallery_positions = defaultdict(list)
    for index, sample_id in enumerate(gallery_ids):
        gallery_positions[sample_id].append(index)
    output = np.full(len(query_targets), np.nan, dtype=np.float64)
    for query_index, target in enumerate(query_targets):
        relevant = gallery_targets == target
        for gallery_index in gallery_positions.get(query_ids[query_index], ()):
            relevant[gallery_index] = False
            scores[query_index, gallery_index] = -np.inf
        relevant_count = int(relevant.sum())
        if not relevant_count:
            continue
        ranking = np.argsort(-scores[query_index], kind="stable")
        ranked_relevant = relevant[ranking]
        ranks = np.flatnonzero(ranked_relevant)
        output[query_index] = float(
            (np.cumsum(ranked_relevant)[ranks] / (ranks + 1)).sum() / relevant_count
        )
    return output
