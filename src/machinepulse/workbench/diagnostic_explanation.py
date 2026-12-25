"""P9 diagnostic evidence and uncertainty presentation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosticExplanation:
    equipment_id: str
    timestamp_ns: int
    model_name: str
    model_version: str
    state: str
    confidence: float
    uncertainty: str
    evidence: tuple[str, ...]
    sensor_health: dict[str, float]
    limitations: tuple[str, ...]
    recommended_action: str
    neural_shadow: bool
