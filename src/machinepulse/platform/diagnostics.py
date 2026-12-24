"""P8 layered diagnostic separation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosticStatus:
    sensor_quality: str
    physical_state: str
    anomaly: bool
    fault_suspected: bool
    fault_classified: str | None
    degradation_trend: str
    failure_predicted: bool
    confidence: float
    uncertainty: str
    evidence: tuple[str, ...]
    neural_shadow: bool


class P8DiagnosticEngine:
    def classify(
        self,
        *,
        sensor_health: dict,
        rms: float,
        crest: float,
        kurtosis: float,
        trend: float,
    ) -> DiagnosticStatus:
        unhealthy = [name for name, state in sensor_health.items() if state["status"] != "healthy"]
        sensor_quality = "degraded" if unhealthy else "healthy"
        anomaly = crest > 4.0 or kurtosis > 8.0 or rms > 1.5
        fault_suspected = anomaly and sensor_quality == "healthy"
        fault_classified = "vibration_abnormality" if crest > 5.0 else None
        degradation = "degrading" if trend > 0.01 else "stable"
        failure_predicted = False
        evidence = []
        if crest > 4:
            evidence.append("high_crest_factor")
        if kurtosis > 8:
            evidence.append("high_kurtosis")
        if rms > 1.5:
            evidence.append("high_rms")
        if sensor_quality == "degraded":
            evidence.append("sensor_health_degraded")
        confidence = 0.45 if anomaly else 0.8
        uncertainty = "high" if sensor_quality == "degraded" else "medium" if anomaly else "low"
        return DiagnosticStatus(
            sensor_quality=sensor_quality,
            physical_state="suspicious" if anomaly else "normal",
            anomaly=anomaly,
            fault_suspected=fault_suspected,
            fault_classified=fault_classified,
            degradation_trend=degradation,
            failure_predicted=failure_predicted,
            confidence=confidence,
            uncertainty=uncertainty,
            evidence=tuple(evidence),
            neural_shadow=True,
        )
