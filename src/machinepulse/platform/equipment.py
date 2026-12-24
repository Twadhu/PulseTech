"""Extensible equipment profiles for the P8 platform."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

EQUIPMENT_TYPES = (
    "electric_motor",
    "bearing",
    "pump",
    "fan",
    "gearbox",
    "compressor",
    "rotating_machinery",
)


@dataclass(frozen=True)
class EquipmentSpec:
    equipment_type: str
    required_channels: tuple[str, ...]
    rated_conditions: dict[str, float] = field(default_factory=dict)
    description: str = ""


EQUIPMENT_CATALOG = {
    "electric_motor": EquipmentSpec(
        "electric_motor", ("vibration", "current", "temperature", "rpm"),
        {"rated_speed_rpm": 3000.0, "rated_load_nm": 10.0},
        "Rotating electric motor monitoring.",
    ),
    "bearing": EquipmentSpec(
        "bearing", ("vibration", "rpm", "temperature"),
        {"rated_speed_rpm": 3000.0},
        "Bearing vibration and temperature monitoring.",
    ),
    "pump": EquipmentSpec(
        "pump", ("vibration", "pressure", "temperature", "flow"),
        {},
        "Pump pressure, flow and vibration monitoring.",
    ),
    "fan": EquipmentSpec(
        "fan", ("vibration", "rpm", "acoustic", "temperature"),
        {},
        "Fan speed, vibration and acoustic monitoring.",
    ),
    "gearbox": EquipmentSpec(
        "gearbox", ("vibration", "rpm", "temperature", "torque"),
        {},
        "Gearbox vibration, torque and temperature monitoring.",
    ),
    "compressor": EquipmentSpec(
        "compressor", ("vibration", "pressure", "temperature", "acoustic"),
        {},
        "Compressor pressure, vibration and temperature monitoring.",
    ),
    "rotating_machinery": EquipmentSpec(
        "rotating_machinery", ("vibration", "rpm", "temperature"),
        {},
        "Generic rotating machinery adapter.",
    ),
}


def validate_equipment_type(equipment_type: str) -> EquipmentSpec:
    try:
        return EQUIPMENT_CATALOG[equipment_type]
    except KeyError as exc:
        raise ValueError(f"unsupported equipment type: {equipment_type}") from exc


def missing_required_channels(
    equipment_type: str,
    available_channels: Iterable[str],
) -> tuple[str, ...]:
    spec = validate_equipment_type(equipment_type)
    available = set(available_channels)
    return tuple(channel for channel in spec.required_channels if channel not in available)
