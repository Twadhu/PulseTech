"""Residual evidence and neuromorphic processing without access to injected labels."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from neurocore import BrainConfig, NeuralPrediction, StreamingBrain

from ..contracts import MotorExpectation, MotorSample, SignalFeatures
from .detectors import (
    CUSUMDetector,
    EWMADetector,
    PhysicsResidualDetector,
    ReferenceDetection,
    ThresholdDetector,
)

DIAGNOSTIC_HYPOTHESES = ("normal", "mechanical_resistance", "vibration_abnormality", "overheating", "speed_sensor_fault", "actuator_degradation", "unknown")
FAULTS = tuple(name for name in DIAGNOSTIC_HYPOTHESES if name not in ("normal", "unknown"))


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value)) if isfinite(value) else 0.0


def _normalised(scores: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in scores.values())
    if total <= 0:
        return dict.fromkeys(scores, 1.0 / len(scores))
    return {name: max(0.0, value) / total for name, value in scores.items()}


@dataclass(frozen=True)
class EvidenceFrame:
    channels: dict[str, dict[str, float]]
    fused: dict[str, float]
    scores: dict[str, float]
    residuals: dict[str, float]


@dataclass(frozen=True)
class DiagnosticHypothesis:
    name: str
    score: float


@dataclass(frozen=True)
class DiagnosticResult:
    primary: str | None
    neural_label: str | None
    confidence: float
    probabilities: dict[str, float]
    hypotheses: tuple[DiagnosticHypothesis, ...]
    detected: bool
    status: str
    neural: NeuralPrediction | None
    references: dict[str, ReferenceDetection]
    evidence: EvidenceFrame
    brain: dict[str, object]
    adaptive: dict[str, object] | None = None


class EvidenceBuilder:
    """Convert physical residuals and rolling features into bounded evidence."""

    def __init__(self) -> None:
        self._smoothed: dict[str, float] = dict.fromkeys(DIAGNOSTIC_HYPOTHESES, 0.0)

    def build(self, sample: MotorSample, expected: MotorExpectation, features: dict[str, SignalFeatures]) -> EvidenceFrame:
        scores = dict.fromkeys(DIAGNOSTIC_HYPOTHESES, 0.02)
        residuals: dict[str, float] = {}
        speed = sample.speed_rad_s
        current = sample.current_a
        if speed is not None:
            residuals["speed"] = (speed - expected.speed_rad_s) / max(3.0, abs(expected.speed_rad_s) * 0.08)
        if current is not None:
            residuals["current"] = (current - expected.current_a) / max(1.0, abs(expected.current_a) * 0.12)
        if sample.temperature_c is not None:
            residuals["temperature"] = (sample.temperature_c - expected.temperature_c) / 15.0
        speed_error = residuals.get("speed", 0.0)
        current_error = residuals.get("current", 0.0)
        vibration_rms = features.get("vibration", SignalFeatures(0, 0, 0, 0, 0, None, 0)).rms
        temperature_rate = features.get("temperature", SignalFeatures(0, 0, 0, 0, 0, None, 0)).rate_of_change

        if speed is None or sample.signal_quality("speed") < 0.5:
            scores["speed_sensor_fault"] = 0.98
        elif abs(speed_error) > 0.8 and abs(current_error) < 0.45:
            scores["speed_sensor_fault"] = _bounded(0.45 + 0.35 * abs(speed_error))
        if current_error > 0.20 and speed_error < -0.20:
            scores["mechanical_resistance"] = _bounded(0.45 + 0.35 * current_error - 0.15 * speed_error)
        if current_error < -0.20 and speed_error < -0.25:
            scores["actuator_degradation"] = _bounded(0.45 - 0.35 * current_error - 0.15 * speed_error)
        scores["vibration_abnormality"] = _bounded((vibration_rms - 0.055) / 0.18)
        temperature = sample.temperature_c or expected.temperature_c
        scores["overheating"] = _bounded(max((temperature - 32.0) / 20.0, (temperature_rate - 0.10) / 0.5))
        general = max(abs(speed_error), abs(current_error))
        scores["unknown"] = 0.08 + (0.35 if general > 0.8 else 0.0)
        abnormal = max(scores[name] for name in FAULTS)
        scores["normal"] = _bounded(0.96 - 0.90 * abnormal)
        # Avoid strong normal-vs-fault channel conflicts: normal means absence of
        # evidence in a channel, while the fused distribution still represents it.
        physics = _normalised(scores)
        for name in DIAGNOSTIC_HYPOTHESES:
            self._smoothed[name] = 0.65 * self._smoothed[name] + 0.35 * scores[name]
        temporal = _normalised(self._smoothed)
        return EvidenceFrame({"physics": physics, "temporal": temporal}, _normalised({name: scores[name] + self._smoothed[name] for name in scores}), dict(scores), residuals)


class DiagnosticEngine:
    def __init__(
        self, *, seed: int = 0, brain: StreamingBrain | None = None,
        adaptive: bool = False, entity_id: str = "default", neural_architecture: str = "p2",
    ) -> None:
        config = BrainConfig(neurons_per_pool=12, inhibitory_neurons=8, dt_s=0.004, refractory_s=0.004, rate_tau_s=0.03, decision_rate_hz=18.0, decision_margin_hz=4.0, minimum_decision_s=0.04, segment_s=0.08, tail_s=0.08, max_segments=3)
        self.brain = brain or StreamingBrain(("physics", "temporal"), DIAGNOSTIC_HYPOTHESES, config, seed=seed)
        self.evidence_builder = EvidenceBuilder()
        self.references = {"threshold": ThresholdDetector(), "ewma": EWMADetector(), "cusum": CUSUMDetector(), "physics": PhysicsResidualDetector()}
        self.entity_id = entity_id
        if adaptive:
            from ..neurocore_adapter import MachinePulseNeuroCoreAdapter
            self.adaptive = MachinePulseNeuroCoreAdapter(
                DIAGNOSTIC_HYPOTHESES, seed=seed, architecture=neural_architecture,
            )
        else:
            self.adaptive = None

    @staticmethod
    def operating_context(sample: MotorSample) -> str:
        return f"load-{min(3, int((sample.load_nm or 0.0) / 0.20))}"

    def learn_verified(self, label: str, *, verified: bool = False) -> None:
        if self.adaptive is None:
            raise RuntimeError("adaptive NeuroCore integration is disabled")
        if not hasattr(self, "_last_context"):
            raise ValueError("no diagnostic signature has been observed")
        self.adaptive.verify_maintenance(self.entity_id, self._last_context, label, verified=verified)

    def process(self, sample: MotorSample, expected: MotorExpectation, features: dict[str, SignalFeatures]) -> DiagnosticResult:
        evidence = self.evidence_builder.build(sample, expected, features)
        neural = self.brain.push(evidence.channels, sample.timestamp_s)
        references = {name: detector.update(evidence.scores, evidence.residuals) for name, detector in self.references.items()}
        candidates = tuple(DiagnosticHypothesis(name, evidence.scores[name]) for name in sorted(FAULTS, key=lambda name: evidence.scores[name], reverse=True) if evidence.scores[name] >= 0.45)
        primary = neural.label if neural and neural.label in FAULTS else (candidates[0].name if candidates and candidates[0].score >= 0.65 else None)
        confidence = neural.confidence if neural else (candidates[0].score if candidates else evidence.fused["normal"])
        adaptive_result = None
        if self.adaptive is not None:
            self._last_context = self.operating_context(sample)
            signature = [evidence.scores[name] for name in DIAGNOSTIC_HYPOTHESES]
            learned = self.adaptive.infer(self.entity_id, self._last_context, signature)
            adaptive_result = {"label": learned.label, "probabilities": dict(learned.probabilities), "spikes": dict(learned.spikes), "entity_id": learned.entity_id, "context_id": learned.context_id}
        return DiagnosticResult(primary, neural.label if neural else None, float(confidence), neural.probabilities if neural else evidence.fused, candidates, bool(candidates), self.brain.last_status, neural, references, evidence, self.brain.diagnostics(), adaptive_result)
