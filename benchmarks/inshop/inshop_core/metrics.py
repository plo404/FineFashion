from __future__ import annotations

from collections import defaultdict
import numpy as np

from .data import TYPE_NAMES


def retrieval_metrics(scores: np.ndarray, query_items: list[str], gallery_items: list[str],
                      query_types: list[int] | None = None) -> dict:
    """Official independent query -> complete gallery merchandise retrieval."""
    nq, ng = scores.shape
    if len(query_items) != nq or len(gallery_items) != ng:
        raise ValueError('Retrieval score/truth shape mismatch')
    if query_types is not None and len(query_types) != nq:
        raise ValueError('Query clothes-type count mismatch')
    gallery = np.asarray(gallery_items)
    ap = np.zeros(nq, dtype=np.float64)
    hit = np.zeros((nq, 4), dtype=np.float64)
    skipped = 0
    k_values = (1, 5, 10, 20)
    for index in range(nq):
        relevance = gallery == query_items[index]
        total = int(relevance.sum())
        if total == 0:
            skipped += 1
            continue
        # Stable full ranking; no posterior or label enters score construction.
        ranking = np.argsort(-np.asarray(scores[index]), kind='stable')
        ordered = relevance[ranking]
        cumulative = np.cumsum(ordered)
        positive_positions = np.flatnonzero(ordered)
        ap[index] = np.mean(cumulative[positive_positions] / (positive_positions + 1))
        hit[index] = [float(ordered[:min(k, ng)].any()) for k in k_values]
    valid = nq - skipped
    if valid == 0:
        raise ValueError('No valid official retrieval query')
    gallery_set = set(gallery_items)
    valid_mask = np.asarray([item in gallery_set for item in query_items])

    def aggregate(selection):
        selected = np.flatnonzero(selection & valid_mask)
        by_item = defaultdict(list)
        for i in selected:
            by_item[query_items[i]].append(float(ap[i]))
        return {'mAP': float(ap[selected].mean()) if len(selected) else None,
                'macro_mAP': float(np.mean([np.mean(v) for v in by_item.values()])) if by_item else None,
                'recall_at_1': float(hit[selected, 0].mean()) if len(selected) else None,
                'recall_at_5': float(hit[selected, 1].mean()) if len(selected) else None,
                'recall_at_10': float(hit[selected, 2].mean()) if len(selected) else None,
                'recall_at_20': float(hit[selected, 3].mean()) if len(selected) else None}

    overall = aggregate(np.ones(nq, dtype=bool))
    if query_types is None:
        return overall
    types = np.asarray(query_types)
    overall['per_clothes_type'] = {
        name: {key: value for key, value in aggregate(types == type_id).items() if key in ('mAP', 'macro_mAP')}
        for type_id, name in TYPE_NAMES.items()
    }
    return overall
