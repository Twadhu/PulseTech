"""P10 mock NeuroCore integration contract; no external neural implementation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NeuroCoreObservation:
    equipment_id: str
    timestamp_ns: int
    physical_observation: tuple[float, ...]
    sensor_health: tuple[float, ...]
    operating_context: str
    action_history: tuple[float, ...]


@dataclass(frozen=True)
class NeuroCoreShadowResult:
    predicted_observation: tuple[float, ...]
    uncertainty: tuple[float, ...]
    anomaly_evidence: float
    adaptation_status: str
    learning_updates: int
    shadow_only: bool = True


class MockNeuroCoreAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def process(self, observation: NeuroCoreObservation) -> NeuroCoreShadowResult:
        self.calls += 1
        predicted = tuple(float(value) for value in observation.physical_observation)
        uncertainty = tuple(1.0 - float(value) for value in observation.sensor_health)
        anomaly = float(sum(uncertainty) / max(1, len(uncertainty)))
        return NeuroCoreShadowResult(
            predicted_observation=predicted,
            uncertainty=uncertainty,
            anomaly_evidence=anomaly,
            adaptation_status="inactive",
            learning_updates=0,
        )
