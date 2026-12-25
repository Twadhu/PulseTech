"""P10 independent reference diagnostic baselines."""

from __future__ import annotations

import numpy as np


def ewma(values: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0,1]")
    output = np.empty(len(x))
    if len(x):
        output[0] = x[0]
        for index in range(1, len(x)):
            output[index] = alpha * x[index] + (1 - alpha) * output[index - 1]
    return output


def cusum(values: np.ndarray, threshold: float = 5.0, drift: float = 0.5) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    baseline = float(np.mean(x[:max(1, len(x)//5)]))
    scale = max(float(np.std(x[:max(1, len(x)//5)])), 1e-12)
    standardized = (x - baseline) / scale
    positive = np.zeros(len(x))
    negative = np.zeros(len(x))
    for index in range(1, len(x)):
        positive[index] = max(0.0, positive[index - 1] + standardized[index] - drift)
        negative[index] = max(0.0, negative[index - 1] - standardized[index] - drift)
    return positive if np.max(positive) >= np.max(negative) else negative
