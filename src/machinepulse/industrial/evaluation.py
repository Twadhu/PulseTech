"""Metrics and recording-disjoint split helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


def scores(y_true: Iterable[str], y_pred: Iterable[str]) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    y_true = list(y_true)
    y_pred = list(y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    recalls = {
        label: float(matrix[index, index] / max(matrix[index].sum(), 1))
        for index, label in enumerate(labels)
    }
    return {
        "labels": labels,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class_recall": recalls,
        "normal_false_alarm_rate": float(
            np.mean([
                prediction != "normal"
                for prediction, truth in zip(y_pred, y_true, strict=True)
                if truth == "normal"
            ])
        ) if "normal" in y_true else 0.0,
        "missed_fault_rate": float(
            np.mean([
                prediction == "normal"
                for prediction, truth in zip(y_pred, y_true, strict=True)
                if truth != "normal"
            ])
        ) if "normal" in y_pred else 0.0,
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def recording_disjoint_splits(
    recording_ids: Iterable[str],
    *,
    seeds: tuple[int, ...] = (1, 7, 42),
) -> list[tuple[set[str], set[str]]]:
    ids = sorted(set(recording_ids))
    splits = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        shuffled = ids.copy()
        rng.shuffle(shuffled)
        cut = len(shuffled) // 5
        cut = max(1, cut)
        held = set(shuffled[:cut])
        splits.append((set(shuffled) - held, held))
    return splits
