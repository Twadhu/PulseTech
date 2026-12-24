"""Equipment registry with isolated per-machine state."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .contracts import EquipmentProfile, SensorChannel


class EquipmentRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._equipment: dict[str, EquipmentProfile] = {}
        if self.path.exists():
            self.load()

    def register(self, equipment: EquipmentProfile) -> None:
        errors = equipment.validate()
        if errors:
            raise ValueError("; ".join(errors))
        if equipment.equipment_id in self._equipment:
            raise ValueError(f"equipment already registered: {equipment.equipment_id}")
        self._equipment[equipment.equipment_id] = equipment
        self.save()

    def get(self, equipment_id: str) -> EquipmentProfile:
        if equipment_id not in self._equipment:
            raise KeyError(f"unknown equipment: {equipment_id}")
        return self._equipment[equipment_id]

    def update(self, equipment_id: str, **changes) -> EquipmentProfile:
        current = self.get(equipment_id)
        payload = asdict(current)
        payload.update(changes)
        sensors = payload.pop("sensors")
        sensors = tuple(
            sensor if isinstance(sensor, SensorChannel)
            else SensorChannel(**sensor)
            for sensor in sensors
        )
        updated = EquipmentProfile(
            equipment_id=payload["equipment_id"],
            equipment_type=payload["equipment_type"],
            manufacturer=payload["manufacturer"],
            model=payload["model"],
            sensors=tuple(sensors),
            operating_conditions=payload["operating_conditions"],
            baseline_profile=payload["baseline_profile"],
            diagnostic_history=tuple(payload["diagnostic_history"]),
            maintenance_records=tuple(payload["maintenance_records"]),
            model_versions=payload["model_versions"],
        )
        errors = updated.validate()
        if errors:
            raise ValueError("; ".join(errors))
        self._equipment[equipment_id] = updated
        self.save()
        return updated

    def record_diagnostic(self, equipment_id: str, record: dict) -> EquipmentProfile:
        current = self.get(equipment_id)
        return self.update(
            equipment_id,
            diagnostic_history=tuple(current.diagnostic_history) + (dict(record),),
        )

    def record_maintenance(self, equipment_id: str, record: dict) -> EquipmentProfile:
        current = self.get(equipment_id)
        return self.update(
            equipment_id,
            maintenance_records=tuple(current.maintenance_records) + (dict(record),),
        )

    def list(self) -> tuple[EquipmentProfile, ...]:
        return tuple(self._equipment[key] for key in sorted(self._equipment))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            equipment_id: asdict(profile)
            for equipment_id, profile in sorted(self._equipment.items())
        }
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def load(self) -> None:
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        for equipment_id, data in payload.items():
            sensors = tuple(
                SensorChannel(**sensor)
                for sensor in data["sensors"]
            )
            data["sensors"] = sensors
            data["diagnostic_history"] = tuple(data.get("diagnostic_history", []))
            data["maintenance_records"] = tuple(data.get("maintenance_records", []))
            self._equipment[equipment_id] = EquipmentProfile(**data)
