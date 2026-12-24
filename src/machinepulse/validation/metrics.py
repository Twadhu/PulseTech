"""P7 prediction and classification metrics."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    valid = np.isfinite(y_true).all(axis=1) & np.isfinite(y_pred).all(axis=1)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    error = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "valid_samples": len(y_true),
        "tail_rmse_p95": float(np.percentile(np.sqrt(np.mean(error**2, axis=1)), 95)),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    label_index = {label: index for index, label in enumerate(labels)}
    for truth, prediction in zip(y_true, y_pred, strict=True):
        matrix[label_index[truth], label_index[prediction]] += 1
    positive = "fault" if "fault" in labels else labels[-1]
    positive_index = label_index[positive]
    false_positive = int(matrix[:, positive_index].sum() - matrix[positive_index, positive_index])
    false_negative = int(matrix[positive_index, :].sum() - matrix[positive_index, positive_index])
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "false_positive_count": false_positive,
        "false_negative_count": false_negative,
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
    }


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for low, high in pairwise(edges):
        mask = (confidence >= low) & (confidence < high)
        if np.any(mask):
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)
