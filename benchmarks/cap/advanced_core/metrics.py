from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from .config import TASKS


def evaluate_classification(
    logits: np.ndarray,
    targets: Sequence[int],
    task_ids: Sequence[int],
) -> dict:
    values = np.asarray(logits, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    tasks = np.asarray(task_ids, dtype=np.int64)
    if values.shape != (len(truth), 26) or tasks.shape != truth.shape:
        raise ValueError("Classification shapes do not match the six-task protocol")
    predictions = np.argmax(values, axis=1)
    per_attribute = {}
    macro_values, top1_values = [], []
    for task in TASKS:
        mask = tasks == task.index
        if not bool(mask.any()):
            raise ValueError(f"No samples for task {task.key}")
        task_truth = truth[mask]
        task_predictions = predictions[mask]
        top1 = float(np.mean(task_predictions == task_truth))
        recalls = []
        for class_id in range(task.start, task.stop):
            class_mask = task_truth == class_id
            if not bool(class_mask.any()):
                raise ValueError(f"Task {task.key} has no test sample for class {class_id}")
            recalls.append(float(np.mean(task_predictions[class_mask] == class_id)))
        macro = float(np.mean(recalls))
        per_attribute[task.key] = {"macro_accuracy": macro, "top1_accuracy": top1}
        macro_values.append(macro)
        top1_values.append(top1)
    return {
        "average_macro_accuracy": float(np.mean(macro_values)),
        "average_top1_accuracy": float(np.mean(top1_values)),
        "per_attribute": per_attribute,
    }


def _retrieval_one_task(
    scores: np.ndarray,
    targets: np.ndarray,
    sample_ids: Sequence[str],
    content_hashes: Sequence[str],
) -> dict:
    values = np.asarray(scores, dtype=np.float64).copy()
    count = len(targets)
    if values.shape != (count, count):
        raise ValueError("All-vs-all score matrix must be square")
    hash_positions = defaultdict(list)
    for index, content_hash in enumerate(content_hashes):
        hash_positions[content_hash].append(index)
    average_precisions = []
    class_aps = defaultdict(list)
    hits = {1: 0, 5: 0, 10: 0}
    for query_index, target in enumerate(targets):
        excluded = hash_positions[content_hashes[query_index]]
        relevant = targets == target
        relevant[np.asarray(excluded, dtype=np.int64)] = False
        values[query_index, excluded] = -np.inf
        relevant_count = int(relevant.sum())
        if relevant_count == 0:
            continue
        ranking = np.argsort(-values[query_index], kind="stable")
        ranked_relevant = relevant[ranking]
        ranks = np.flatnonzero(ranked_relevant)
        precision = np.cumsum(ranked_relevant)[ranks] / (ranks + 1)
        ap = float(precision.sum() / relevant_count)
        average_precisions.append(ap)
        class_aps[int(target)].append(ap)
        for k in hits:
            hits[k] += int(bool(ranked_relevant[: min(k, count)].any()))
    valid = len(average_precisions)
    if not valid:
        raise ValueError("No valid retrieval query")
    return {
        "mAP": float(np.mean(average_precisions)),
        "macro_mAP": float(np.mean([np.mean(items) for items in class_aps.values()])),
        "recall_at_1": hits[1] / valid,
        "recall_at_5": hits[5] / valid,
        "recall_at_10": hits[10] / valid,
    }


def build_retrieval_scores(
    features: np.ndarray,
    task_ids: Sequence[int],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    vectors = np.asarray(features, dtype=np.float32)
    tasks = np.asarray(task_ids, dtype=np.int64)
    if vectors.ndim != 2 or len(vectors) != len(tasks):
        raise ValueError("Feature and metadata lengths differ")
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norm, 1e-12)
    output = {}
    for task in TASKS:
        positions = np.flatnonzero(tasks == task.index)
        task_vectors = vectors[positions]
        output[task.index] = (task_vectors @ task_vectors.T, positions)
    return output


def evaluate_retrieval_scores(
    score_matrices: Mapping[int, tuple[np.ndarray, np.ndarray]],
    targets: Sequence[int],
    sample_ids: Sequence[str],
    content_hashes: Sequence[str],
) -> dict:
    truth = np.asarray(targets, dtype=np.int64)
    task_reports = []
    for task in TASKS:
        scores, positions = score_matrices[task.index]
        task_reports.append(_retrieval_one_task(
            scores, truth[positions], [sample_ids[i] for i in positions],
            [content_hashes[i] for i in positions],
        ))
    keys = ("mAP", "macro_mAP", "recall_at_1", "recall_at_5", "recall_at_10")
    return {key: float(np.mean([report[key] for report in task_reports])) for key in keys}


def evaluate_retrieval(features, targets, task_ids, sample_ids, content_hashes) -> dict:
    return evaluate_retrieval_scores(
        build_retrieval_scores(features, task_ids), targets, sample_ids, content_hashes
    )


def merge_metrics(classification: Mapping[str, object], retrieval: Mapping[str, float]) -> dict:
    return {
        "average_macro_accuracy": classification["average_macro_accuracy"],
        "average_top1_accuracy": classification["average_top1_accuracy"],
        "per_attribute": classification["per_attribute"],
        "mAP": retrieval["mAP"],
        "macro_mAP": retrieval["macro_mAP"],
        "recall_at_1": retrieval["recall_at_1"],
        "recall_at_5": retrieval["recall_at_5"],
        "recall_at_10": retrieval["recall_at_10"],
    }


def evaluate_task_validation(logits, scores, targets, task_id, sample_ids, content_hashes) -> dict:
    """Single-task evaluator; outputs must already exist before truth is read."""
    task = TASKS[task_id]
    truth = np.asarray(targets, dtype=np.int64)
    values = np.asarray(logits)
    if values.shape != (len(truth), 26) or not len(truth):
        raise ValueError("Invalid validation logits")
    if np.any((truth < task.start) | (truth >= task.stop)):
        raise ValueError("Validation truth paired with the wrong task")
    prediction = values.argmax(1)
    recalls = []
    for class_id in range(task.start, task.stop):
        mask = truth == class_id
        if not mask.any():
            raise ValueError("Validation must contain every task value")
        recalls.append(float(np.mean(prediction[mask] == class_id)))
    retrieval = _retrieval_one_task(scores, truth, sample_ids, content_hashes)
    return {"macro_accuracy": float(np.mean(recalls)),
            "top1_accuracy": float(np.mean(prediction == truth)), "mAP": retrieval["mAP"]}
