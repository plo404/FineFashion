from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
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
