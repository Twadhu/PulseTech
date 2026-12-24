"""Independent electrical observer for speed-sensor drift and dropout."""

from dataclasses import dataclass
from math import isfinite

from ..contracts import MotorSample
from ..models import MotorModel


@dataclass(frozen=True)
class VirtualSpeedEstimate:
    speed_rad_s: float | None
    uncertainty_rad_s: float
    confidence: float
    independent_support: bool
    reason: str


class VirtualSensor:
    def __init__(self, model: MotorModel | None = None, *, minimum_confidence: float = 0.60) -> None:
        self.model = model or MotorModel()
        self.minimum_confidence = float(minimum_confidence)
        self._observer = 0.0
        self._initialised = False

    def reset(self) -> None:
        self._observer, self._initialised = 0.0, False

    def estimate(self, sample: MotorSample, *, sensor_suspect: bool) -> VirtualSpeedEstimate:
        support = all(sample.value(name) is not None and isfinite(sample.value(name)) and sample.signal_quality(name) >= 0.5 and abs(sample.timestamp_s - sample.timestamp(name)) <= 0.2 for name in ("current", "voltage", "load"))
        if not support:
            return VirtualSpeedEstimate(None, float("inf"), 0.0, False, "independent_support_unavailable")
        if not sensor_suspect and sample.speed_rad_s is not None and sample.signal_quality("speed") >= 0.5:
            self._observer = sample.speed_rad_s
            self._initialised = True
        raw = self.model.speed_from_electrical(sample.current_a, sample.voltage_v)
        if not self._initialised:
            self._observer = raw
            self._initialised = True
        else:
            self._observer += 0.35 * (raw - self._observer)
        innovation = abs(raw - self._observer)
        uncertainty = max(1.0, 0.5 * innovation)
        confidence = max(0.0, min(1.0, 1.0 - uncertainty / 15.0))
        return VirtualSpeedEstimate(self._observer, uncertainty, confidence, True, "electrical_observer" if confidence >= self.minimum_confidence else "uncertainty_too_high")
