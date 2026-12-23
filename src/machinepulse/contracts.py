"""Typed acquisition contracts with explicit SI units and timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

SIGNALS = ("speed", "current", "voltage", "temperature", "vibration", "load", "command")


@dataclass(frozen=True)
class MotorSample:
    timestamp_s: float
    speed_rad_s: float | None
    current_a: float | None
    voltage_v: float | None
    temperature_c: float | None
    vibration_g: float | None
    load_nm: float | None
    command_rad_s: float
    quality: dict[str, float] = field(default_factory=dict)
    timestamps_s: dict[str, float] = field(default_factory=dict)
    source: str = "python_simulation"

    def value(self, name: str) -> float | None:
        return {"speed": self.speed_rad_s, "current": self.current_a, "voltage": self.voltage_v, "temperature": self.temperature_c, "vibration": self.vibration_g, "load": self.load_nm, "command": self.command_rad_s}[name]

    def timestamp(self, name: str) -> float:
        return float(self.timestamps_s.get(name, self.timestamp_s))

    def signal_quality(self, name: str) -> float:
        if self.value(name) is None:
            return 0.0
        return float(self.quality.get(name, 1.0))

    def validation_errors(self) -> tuple[str, ...]:
        errors: list[str] = []
        if not isfinite(self.timestamp_s):
            errors.append("invalid_sample_timestamp")
        for name in SIGNALS:
            value = self.value(name)
            if value is not None and not isfinite(value):
                errors.append(f"invalid_{name}")
            quality = self.signal_quality(name)
            if not isfinite(quality) or not 0 <= quality <= 1:
                errors.append(f"invalid_{name}_quality")
            if not isfinite(self.timestamp(name)):
                errors.append(f"invalid_{name}_timestamp")
        if self.voltage_v is not None and self.voltage_v < 0:
            errors.append("negative_voltage")
        if self.vibration_g is not None and self.vibration_g < 0:
            errors.append("negative_vibration")
        if self.load_nm is not None and self.load_nm < 0:
            errors.append("negative_load")
        return tuple(errors)


@dataclass(frozen=True)
class MotorExpectation:
    speed_rad_s: float
    current_a: float
    voltage_v: float
    temperature_c: float


@dataclass(frozen=True)
class SignalFeatures:
    mean: float
    variance: float
    rms: float
    peak: float
    rate_of_change: float
    dominant_frequency_hz: float | None
    samples: int
