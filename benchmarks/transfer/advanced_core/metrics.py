from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .target_data import LabelRecord


PUBLIC_METRICS = ("mAP", "macro_mAP", "recall_at_1", "recall_at_5", "recall_at_10")


def _evaluate_rows(
    scores: np.ndarray,
    query_labels: list[LabelRecord],
    gallery_labels: list[LabelRecord],
) -> tuple[dict, list[float], list[int], dict[int, list[float]]]:
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.shape != (len(query_labels), len(gallery_labels)):
        raise ValueError("Score block shape does not match label records")
    gallery_targets = np.asarray([row.class_id for row in gallery_labels])
    average_precisions = []
    hits = {1: 0, 5: 0, 10: 0}
    class_aps: dict[int, list[float]] = defaultdict(list)
    skipped = 0
    for index, query in enumerate(query_labels):
        relevant = gallery_targets == query.class_id
        relevant_count = int(relevant.sum())
        if relevant_count == 0:
            skipped += 1
            continue
        ranking = np.argsort(-matrix[index], kind="stable")
        ranked = relevant[ranking]
        cumulative = np.cumsum(ranked)
        ranks = np.flatnonzero(ranked)
        ap = float((cumulative[ranks] / (ranks + 1)).sum() / relevant_count)
        average_precisions.append(ap)
        class_aps[query.class_id].append(ap)
        for k in hits:
            hits[k] += int(bool(ranked[: min(k, len(ranked))].any()))
    valid = len(average_precisions)
    if not valid:
        metrics = {key: 0.0 for key in PUBLIC_METRICS}
    else:
        metrics = {
            "mAP": float(np.mean(average_precisions)),
            "macro_mAP": float(np.mean([np.mean(values) for values in class_aps.values()])),
            "recall_at_1": hits[1] / valid,
            "recall_at_5": hits[5] / valid,
            "recall_at_10": hits[10] / valid,
        }
    return metrics, average_precisions, [hits[1], hits[5], hits[10], valid, skipped], class_aps


def evaluate_score_artifact(
    path: Path, labels_by_id: Mapping[str, LabelRecord]
) -> tuple[dict, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    all_aps = []
    all_hits = np.zeros(3, dtype=np.int64)
    valid_total = 0
    skipped_total = 0
    class_aps: dict[int, list[float]] = defaultdict(list)
    per_task = {}
    task_names = {}
    gallery_total = 0
    for task_key in sorted(payload["blocks"], key=int):
        block = payload["blocks"][task_key]
        query_labels = [labels_by_id[sample_id] for sample_id in block["query_ids"]]
        gallery_labels = [labels_by_id[sample_id] for sample_id in block["gallery_ids"]]
        if any(row.supercat_id != int(task_key) for row in query_labels + gallery_labels):
            raise ValueError("Score block contains a record from the wrong task")
        metrics, aps, counts, task_class_aps = _evaluate_rows(
            block["scores"].numpy(), query_labels, gallery_labels
        )
        name = query_labels[0].supercat_name
        task_names[int(task_key)] = name
        per_task[name] = metrics
        all_aps.extend(aps)
        all_hits += np.asarray(counts[:3], dtype=np.int64)
        valid_total += counts[3]
        skipped_total += counts[4]
        gallery_total += len(gallery_labels)
        for class_id, values in task_class_aps.items():
            class_aps[class_id].extend(values)
    if not valid_total:
        overall = {key: 0.0 for key in PUBLIC_METRICS}
    else:
        overall = {
            "mAP": float(np.mean(all_aps)),
            "macro_mAP": float(np.mean([np.mean(values) for values in class_aps.values()])),
            "recall_at_1": float(all_hits[0] / valid_total),
            "recall_at_5": float(all_hits[1] / valid_total),
            "recall_at_10": float(all_hits[2] / valid_total),
        }
    diagnostics = {
        "valid_queries": valid_total,
        "skipped_queries": skipped_total,
        "gallery_size": gallery_total,
        "score_hash": payload["score_hash"],
        "task_names": task_names,
    }
    return {"overall": overall, "per_supercategory": per_task}, diagnostics

