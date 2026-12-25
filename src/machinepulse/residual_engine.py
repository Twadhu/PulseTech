"""Physics-aware residual evidence for P11."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ResidualEvidence:
    channel: str
    observed: float
    predicted: float
    residual: float
    uncertainty: float
    normalized_residual: float
    sensor_health: float


def residual(
    channel: str,
    observed: float,
    predicted: float,
    uncertainty: float,
    sensor_health: float,
) -> ResidualEvidence:
    if sensor_health < 0 or sensor_health > 1:
        raise ValueError("sensor health must be in [0,1]")
    if uncertainty < 0 or not math.isfinite(uncertainty):
        raise ValueError("uncertainty must be finite and non-negative")
    if sensor_health == 0:
        return ResidualEvidence(channel, observed, predicted, 0.0, uncertainty, 0.0, 0.0)
    delta = observed - predicted
    denominator = max(math.sqrt(uncertainty**2 + 1e-12), 1e-12)
    return ResidualEvidence(
        channel,
        observed,
        predicted,
        delta,
        uncertainty,
        delta / denominator,
        sensor_health,
    )
