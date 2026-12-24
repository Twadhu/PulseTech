"""Lightweight P7 prediction baselines."""

from __future__ import annotations

import numpy as np


class PersistencePredictor:
    def fit(self, x: np.ndarray, y: np.ndarray) -> PersistencePredictor:
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x.copy()


class MovingAveragePredictor:
    def __init__(self, window: int = 5):
        self.window = window
        self.history: list[np.ndarray] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> MovingAveragePredictor:
        self.history = [row.copy() for row in x[-self.window:]]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self.history:
            return x.copy()
        average = np.mean(np.asarray(self.history), axis=0)
        return np.repeat(average.reshape(1, -1), len(x), axis=0)


class LinearStateSpacePredictor:
    def __init__(self, ridge: float = 1e-3):
        self.ridge = ridge
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearStateSpacePredictor:
        design = np.column_stack([np.ones(len(x)), x])
        gram = design.T @ design + self.ridge * np.eye(design.shape[1])
        self.weights = np.linalg.solve(gram, design.T @ y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            return x.copy()
        design = np.column_stack([np.ones(len(x)), x])
        return design @ self.weights


class OnlineAdaptiveLinearPredictor:
    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> OnlineAdaptiveLinearPredictor:
        dimensions = x.shape[1]
        self.weights = np.zeros((dimensions + 1, y.shape[1]))
        for row, target in zip(x, y, strict=True):
            design = np.concatenate(([1.0], row))
            error = target - design @ self.weights
            self.weights += self.learning_rate * np.outer(design, error)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            return x.copy()
        design = np.column_stack([np.ones(len(x)), x])
        return design @ self.weights
