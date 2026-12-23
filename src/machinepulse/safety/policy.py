"""Industrial limits are independent of neural predictions and learning state."""

from neurocore import (
    ActionProposal,
    OperatingMode,
    SafetyContext,
    SafetyGate,
    SafetyGateConfig,
    SafetyResult,
)

from ..compensation import CompensationRecommendation
from ..contracts import MotorSample
from ..diagnostics import DiagnosticResult


class MachinePulseSafetyPolicy:
    def __init__(self, mode: OperatingMode = OperatingMode.SIMULATION) -> None:
        config = SafetyGateConfig(
            execute_threshold=0.72,
            restrict_threshold=0.50,
            maximum_entropy=0.98,
            max_action_age_s=0.5,
            max_signal_age_s=0.35,
            required_signals=("current", "voltage", "temperature", "vibration", "load", "command"),
            allowed_actions=("continue", "use_virtual_sensor", "reduce_demand", "request_maintenance"),
            safe_action="safe_stop",
            persistence_required=2,
            persistence_window=3,
            recovery_clean_windows=2,
            max_compensation_s=5.0,
        )
        self.gate = SafetyGate(config, mode=mode)
        self._compensation_started: float | None = None

    def evaluate(self, sample: MotorSample, diagnosis: DiagnosticResult | None, recommendation: CompensationRecommendation, *, emergency_stop: bool = False) -> SafetyResult:
        if recommendation.action == "safe_stop" or diagnosis is None:
            probabilities = {"safe_stop": 1.0, "continue": 0.0}
        else:
            probabilities = dict(diagnosis.probabilities)
            confidence = max(0.0, min(1.0, diagnosis.confidence))
            # Action confidence is diagnostic support, not permission to alter limits.
            probabilities = {recommendation.action: confidence, "other": 1.0 - confidence}
        if recommendation.compensation_active and self._compensation_started is None:
            self._compensation_started = sample.timestamp_s
        if not recommendation.compensation_active:
            self._compensation_started = None
        proposal = ActionProposal(recommendation.action, probabilities, sample.timestamp_s, recommendation.demand, recommendation.compensation_active, self._compensation_started, recommendation.independent_support)
        required = self.gate.config.required_signals
        context = SafetyContext(
            now=sample.timestamp_s,
            signal_timestamps={name: sample.timestamp(name) for name in required},
            signal_quality={name: sample.signal_quality(name) for name in required},
            measurements={"speed_rad_s": sample.speed_rad_s or 0.0, "current_a": sample.current_a or 0.0, "temperature_c": sample.temperature_c or 0.0, "vibration_g": sample.vibration_g or 0.0},
            independent_limits={"speed_rad_s": (0.0, 150.0), "current_a": (-30.0, 30.0), "temperature_c": (-20.0, 90.0), "vibration_g": (0.0, 1.5)},
            emergency_stop=emergency_stop,
        )
        return self.gate.evaluate(proposal, context)

    def reset(self, now: float, *, emergency_cleared: bool = False) -> None:
        self.gate.reset(now, emergency_cleared=emergency_cleared)
        self._compensation_started = None
