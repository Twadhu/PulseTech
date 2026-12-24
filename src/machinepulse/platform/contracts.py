"""Versioned MachinePulse product contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class SensorChannel:
    name: str
    units: str
    sampling_hz: float
    required: bool = False
    calibration: dict[str, float] = field(default_factory=dict)

    def validate(self) -> tuple[str, ...]:
        errors = []
        if not self.name or not self.units:
            errors.append("invalid_sensor_identity")
        if not isfinite(self.sampling_hz) or self.sampling_hz <= 0:
            errors.append("invalid_sampling_frequency")
        return tuple(errors)


@dataclass(frozen=True)
class EquipmentProfile:
    equipment_id: str
    equipment_type: str
    manufacturer: str = "unknown"
    model: str = "unknown"
    sensors: tuple[SensorChannel, ...] = ()
    operating_conditions: dict[str, Any] = field(default_factory=dict)
    baseline_profile: dict[str, Any] = field(default_factory=dict)
    diagnostic_history: tuple[dict[str, Any], ...] = ()
    maintenance_records: tuple[dict[str, Any], ...] = ()
    model_versions: dict[str, str] = field(default_factory=dict)

    def validate(self) -> tuple[str, ...]:
        errors = []
        if not self.equipment_id or not self.equipment_type:
            errors.append("invalid_equipment_identity")
        for sensor in self.sensors:
            errors.extend(sensor.validate())
        return tuple(errors)


@dataclass(frozen=True)
class AcquisitionFrame:
    timestamp_ns: int
    source: str
    provenance: str
    values: dict[str, float | None]
    units: dict[str, str]
    sampling_hz: dict[str, float]
    quality: dict[str, float] = field(default_factory=dict)
    missing: tuple[str, ...] = ()

    def validate(self) -> tuple[str, ...]:
        errors = []
        if self.timestamp_ns < 0:
            errors.append("invalid_timestamp")
        if not self.source or not self.provenance:
            errors.append("invalid_provenance")
        for name, value in self.values.items():
            if value is not None and not isfinite(value):
                errors.append(f"invalid_{name}")
            quality = self.quality.get(name, 1.0)
            if not isfinite(quality) or not 0 <= quality <= 1:
                errors.append(f"invalid_{name}_quality")
        return tuple(errors)
