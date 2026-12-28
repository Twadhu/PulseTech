"""Predictive sensory memory: expected transitions plus surprise-gated adaptation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class PredictiveMemoryReport:
    threshold: float
    source_residual_p95: float
    updates: int
    long_memory_alpha: float


class PredictiveMultiTimescaleMemory:
    def __init__(self, alpha: float = 0.1, ridge_alpha: float = 1e-3):
        self.alpha = alpha
        self.model = Ridge(alpha=ridge_alpha)
        self.threshold = 0.0
        self.long_error = 0.0
        self.updates = 0
        self.fitted = False

    def fit_normal_transitions(self, x_now: np.ndarray, x_next: np.ndarray) -> None:
        self.model.fit(x_now, x_next)
        residual = np.linalg.norm(self.model.predict(x_now) - x_next, axis=1)
        self.threshold = float(np.percentile(residual, 95))
        self.fitted = True

    def surprise(self, x_now: np.ndarray, x_next: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Predictive memory must be fitted first")
        residual = np.linalg.norm(self.model.predict(x_now) - x_next, axis=1)
        combined = residual.copy()
        for index, value in enumerate(residual):
            self.long_error = self.alpha * value + (1 - self.alpha) * self.long_error
            combined[index] = max(value, self.long_error)
        return combined

    def event_triggered_update(
        self,
        x_now: np.ndarray,
        x_next: np.ndarray,
        *,
        surprise_multiplier: float = 1.25,
    ) -> int:
        prediction = self.model.predict(x_now)
        residual = np.linalg.norm(prediction - x_next, axis=1)
        trusted = residual <= self.threshold * surprise_multiplier
        accepted_x = x_now[trusted]
        accepted_next = x_next[trusted]
        if len(accepted_x):
            self.model.fit(accepted_x, accepted_next)
            self.updates += len(accepted_x)
        return len(accepted_x)

    def report(self) -> PredictiveMemoryReport:
        return PredictiveMemoryReport(
            threshold=self.threshold,
            source_residual_p95=self.threshold,
            updates=self.updates,
            long_memory_alpha=self.alpha,
        )
