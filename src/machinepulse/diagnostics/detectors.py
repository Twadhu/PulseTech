"""Lightweight reference detectors consuming the same evidence as NeuroCore."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ReferenceDetection:
    detected: bool
    score: float
    reason: str


class ThresholdDetector:
    def __init__(self, threshold: float = 0.65) -> None:
        self.threshold = float(threshold)

    def update(self, scores: dict[str, float], residuals: dict[str, float]) -> ReferenceDetection:
        score = max((value for name, value in scores.items() if name not in ("normal", "unknown")), default=0.0)
        return ReferenceDetection(score >= self.threshold, score, "fault_score_threshold")


class EWMADetector:
    def __init__(self, alpha: float = 0.25, threshold: float = 0.50) -> None:
        if not 0 < alpha <= 1 or not 0 < threshold <= 1:
            raise ValueError("invalid EWMA settings")
        self.alpha, self.threshold = alpha, threshold
        self.value = 0.0

    def update(self, scores: dict[str, float], residuals: dict[str, float]) -> ReferenceDetection:
        current = max((value for name, value in scores.items() if name not in ("normal", "unknown")), default=0.0)
        self.value = self.alpha * current + (1 - self.alpha) * self.value
        return ReferenceDetection(self.value >= self.threshold, self.value, "ewma_fault_score")


class CUSUMDetector:
    def __init__(self, drift: float = 0.08, threshold: float = 0.6) -> None:
        if not isfinite(drift) or not 0 < drift < threshold:
            raise ValueError("invalid CUSUM settings")
        self.drift, self.threshold, self.total = drift, threshold, 0.0

    def update(self, scores: dict[str, float], residuals: dict[str, float]) -> ReferenceDetection:
        current = max((value for name, value in scores.items() if name not in ("normal", "unknown")), default=0.0)
        self.total = max(0.0, self.total + current - 0.20 - self.drift)
        return ReferenceDetection(self.total >= self.threshold, self.total, "persistent_change_cusum")


class PhysicsResidualDetector:
    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = float(threshold)

    def update(self, scores: dict[str, float], residuals: dict[str, float]) -> ReferenceDetection:
        score = max((abs(value) for value in residuals.values()), default=0.0)
        return ReferenceDetection(score >= self.threshold, score, "physical_model_residual")
