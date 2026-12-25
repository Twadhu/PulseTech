"""P11 longitudinal health evidence without calibrated RUL."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HealthSample:
    timestamp_ns: int
    residual_score: float
    context: str
    source: str


class HealthTracker:
    def __init__(self, alpha: float = 0.1) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0,1]")
        self.alpha = alpha
        self.ema = 0.0

    def update(self, residual_score: float) -> tuple[float, str]:
        if residual_score < 0:
            raise ValueError("residual score cannot be negative")
        self.ema = self.alpha * residual_score + (1 - self.alpha) * self.ema
        direction = "degrading" if residual_score > self.ema else "stable_or_recovering"
        return self.ema, direction
