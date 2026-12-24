"""End-to-end local Edge service with actual telemetry and optional JSONL logs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from neurocore import OperatingMode, SafetyDecision

from ..compensation import CompensationPolicy, CompensationRecommendation, VirtualSensor
from ..contracts import MotorSample
from ..diagnostics import DiagnosticEngine
from ..models import MotorModel
from ..prognostics import HealthMonitor
from ..safety import MachinePulseSafetyPolicy
from ..signals import RollingSignalFeatures, validate_sample


class MachinePulseEdge:
    def __init__(self, *, seed: int = 0, mode: OperatingMode = OperatingMode.SIMULATION, warmup_s: float = 1.0, log_path: str | Path | None = None, adaptive: bool = False, entity_id: str = "default") -> None:
        self.seed, self.mode, self.warmup_s = int(seed), OperatingMode(mode), float(warmup_s)
        self.adaptive, self.entity_id = adaptive, entity_id
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._build()

    def _build(self) -> None:
        self.model = MotorModel()
        self.features = RollingSignalFeatures()
        self.diagnostics = DiagnosticEngine(seed=self.seed, adaptive=self.adaptive, entity_id=self.entity_id)
        self.health = HealthMonitor()
        self.virtual_sensor = VirtualSensor(self.model)
        self.compensation = CompensationPolicy()
        self.safety = MachinePulseSafetyPolicy(self.mode)
        self._emergency_stop = False

    def reset(self, now: float = 0.0, *, emergency_cleared: bool = False) -> None:
        self.safety.reset(now, emergency_cleared=emergency_cleared)
        self._build()
        self._emergency_stop = False

    def emergency_stop(self) -> None:
        self._emergency_stop = True

    def clear_emergency_stop(self, now: float, *, confirmed: bool = False) -> None:
        if not confirmed:
            raise RuntimeError("emergency stop release requires explicit confirmation")
        self.safety.reset(now, emergency_cleared=True)
        self._emergency_stop = False

    def _write(self, telemetry: dict[str, Any]) -> None:
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(telemetry, allow_nan=False) + "\n")

    def process(self, sample: MotorSample) -> dict[str, Any]:
        errors = validate_sample(sample)
        features = self.features.update(sample)
        diagnosis = None
        assessment = None
        virtual = self.virtual_sensor.estimate(sample, sensor_suspect=sample.speed_rad_s is None)
        recommendation = CompensationRecommendation("safe_stop", 0.0, "invalid_measurement_data")
        status = "invalid_data"
        if not errors and sample.timestamp_s >= self.warmup_s:
            expected = self.model.expected(sample.command_rad_s, sample.load_nm or 0.0)
            diagnosis = self.diagnostics.process(sample, expected, features)
            assessment = self.health.update(sample, diagnosis)
            sensor_suspect = any(item.name == "speed_sensor_fault" for item in diagnosis.hypotheses)
            virtual = self.virtual_sensor.estimate(sample, sensor_suspect=sensor_suspect)
            recommendation = self.compensation.recommend(diagnosis, assessment, virtual, emergency_stop=self._emergency_stop)
            status = "monitoring"
        elif not errors:
            recommendation = CompensationRecommendation("safe_stop", 0.0, "warmup_baseline_collection")
            status = "warmup"
        result = self.safety.evaluate(sample, diagnosis, recommendation, emergency_stop=self._emergency_stop)
        forecast = assessment.forecast if assessment else None
        telemetry: dict[str, Any] = {
            "timestamp_s": sample.timestamp_s,
            "source": sample.source,
            "status": status,
            "mode": self.mode.value,
            "validation_errors": list(errors),
            "signals": {name: sample.value(name) for name in ("speed", "current", "voltage", "temperature", "vibration", "load", "command")},
            "units": {"speed": "rad/s", "current": "A", "voltage": "V", "temperature": "degC", "vibration": "g", "load": "N m", "command": "rad/s"},
            "machine_health": assessment.health_index if assessment else None,
            "degradation": assessment.degradation if assessment else None,
            "detected_fault": diagnosis.primary if diagnosis else None,
            "diagnostic_confidence": diagnosis.confidence if diagnosis else None,
            "diagnostic_status": diagnosis.status if diagnosis else status,
            "hypotheses": [{"name": item.name, "score": item.score} for item in diagnosis.hypotheses] if diagnosis else [],
            "raw_neural_prediction": {"label": diagnosis.neural.label, "confidence": diagnosis.neural.confidence, "probabilities": diagnosis.neural.probabilities} if diagnosis and diagnosis.neural else None,
            "neural": diagnosis.brain if diagnosis else {"status": status},
            "adaptive_neurocore": diagnosis.adaptive if diagnosis else None,
            "reference_detections": {name: {"detected": item.detected, "score": item.score, "reason": item.reason} for name, item in diagnosis.references.items()} if diagnosis else {},
            "prediction": {"status": assessment.status if assessment else "unavailable", "early_warning": assessment.early_warning if assessment else False, "uncertainty": assessment.uncertainty if assessment else None, "horizon_s": forecast.horizon_s if forecast else None, "predicted_health": forecast.predicted_value if forecast else None},
            "virtual_speed": {"speed_rad_s": virtual.speed_rad_s, "uncertainty_rad_s": virtual.uncertainty_rad_s if virtual.uncertainty_rad_s != float("inf") else None, "confidence": virtual.confidence, "independent_support": virtual.independent_support, "reason": virtual.reason},
            "compensation": {"action": recommendation.action, "reason": recommendation.reason, "active": recommendation.compensation_active},
            "maintenance_recommended": bool(diagnosis and diagnosis.hypotheses),
            "safety": {"decision": result.decision.value, "requested_action": result.requested_action, "output_action": result.output_action, "demand": result.demand, "reasons": list(result.reasons), "emergency_latched": self.safety.gate.latched},
            "approved_simulation_action": {"name": result.output_action, "demand": result.demand} if result.decision in (SafetyDecision.APPROVED, SafetyDecision.RESTRICTED) else None,
        }
        self._write(telemetry)
        return telemetry

    def record_maintenance(self, label: str, *, verified: bool = False) -> None:
        """Learn the last observed signature only from an explicit trusted outcome."""
        self.diagnostics.learn_verified(label, verified=verified)

    def run(self, samples: Iterable[MotorSample]) -> list[dict[str, Any]]:
        return [self.process(sample) for sample in samples]
