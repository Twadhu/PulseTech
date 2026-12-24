"""P8 modular sensor acquisition and sensor-health contracts."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class SensorObservation:
    timestamp_ns: int
    equipment_id: str
    sensor_id: str
    value: float | None
    unit: str
    sampling_hz: float
    quality: float
    provenance: str

    def validate(self) -> tuple[str, ...]:
        errors = []
        if self.timestamp_ns < 0:
            errors.append("invalid_timestamp")
        if not self.equipment_id or not self.sensor_id:
            errors.append("invalid_sensor_identity")
        if self.value is not None and not (-1e308 < self.value < 1e308):
            errors.append("invalid_value")
        if not 0 <= self.quality <= 1:
            errors.append("invalid_quality")
        return tuple(errors)


class AcquisitionAdapter(Protocol):
    def observations(self) -> Iterator[SensorObservation]:
        ...


class CsvSensorAcquisition:
    def __init__(
        self,
        path: str | Path,
        *,
        equipment_id: str,
        sensor_mapping: dict[str, str],
        sampling_hz: float = 100.0,
    ) -> None:
        self.path = Path(path)
        self.equipment_id = equipment_id
        self.sensor_mapping = dict(sensor_mapping)
        self.sampling_hz = sampling_hz

    def observations(self) -> Iterator[SensorObservation]:
        with self.path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if "timestamp_s" not in (reader.fieldnames or []):
                raise ValueError("CSV requires timestamp_s")
            for row in reader:
                timestamp_ns = int(float(row["timestamp_s"]) * 1e9)
                for column, sensor_id in self.sensor_mapping.items():
                    text = row.get(column)
                    value = None if text in (None, "") else float(text)
                    quality = 1.0 if value is not None else 0.0
                    yield SensorObservation(
                        timestamp_ns=timestamp_ns,
                        equipment_id=self.equipment_id,
                        sensor_id=sensor_id,
                        value=value,
                        unit=self.sensor_mapping.get(f"{column}_unit", ""),
                        sampling_hz=self.sampling_hz,
                        quality=quality,
                        provenance=f"recorded_csv:{self.path.name}",
                    )


class SensorHealthMonitor:
    def assess(
        self,
        observations: list[SensorObservation],
        *,
        stale_seconds: float = 1.0,
    ) -> dict[str, dict[str, float | bool | str]]:
        latest: dict[str, SensorObservation] = {}
        for observation in observations:
            previous = latest.get(observation.sensor_id)
            if previous is None or observation.timestamp_ns > previous.timestamp_ns:
                latest[observation.sensor_id] = observation
        if not latest:
            return {}
        max_ns = max(observation.timestamp_ns for observation in latest.values())
        report = {}
        for sensor_id, observation in latest.items():
            age_seconds = (max_ns - observation.timestamp_ns) / 1e9
            missing = observation.value is None
            stale = age_seconds > stale_seconds
            report[sensor_id] = {
                "missing": missing,
                "stale": stale,
                "quality": observation.quality,
                "status": "invalid" if missing else "stale" if stale else "healthy",
            }
        return report


class SerialLineAcquisition:
    """Adapter for a caller-provided serial line iterator.

    The caller owns the physical serial port library. This contract accepts
    newline-delimited JSON containing timestamp_ns, equipment_id and sensor_id.
    """

    def __init__(self, lines: Iterator[str], *, provenance: str = "serial") -> None:
        self.lines = lines
        self.provenance = provenance

    def observations(self) -> Iterator[SensorObservation]:
        for line in self.lines:
            payload = json.loads(line)
            yield SensorObservation(
                timestamp_ns=int(payload["timestamp_ns"]),
                equipment_id=str(payload["equipment_id"]),
                sensor_id=str(payload["sensor_id"]),
                value=payload.get("value"),
                unit=str(payload.get("unit", "")),
                sampling_hz=float(payload.get("sampling_hz", 0)),
                quality=float(payload.get("quality", 1.0)),
                provenance=self.provenance,
            )


class ModbusAdapter:
    """Read-only callable adapter contract for Modbus register sources."""

    def __init__(
        self,
        read_registers,
        *,
        equipment_id: str,
        sensor_mapping: dict[int, tuple[str, str, float]],
        provenance: str = "modbus",
    ) -> None:
        self.read_registers = read_registers
        self.equipment_id = equipment_id
        self.sensor_mapping = sensor_mapping
        self.provenance = provenance

    def observations(self) -> Iterator[SensorObservation]:
        for address, (sensor_id, unit, scale) in self.sensor_mapping.items():
            raw = float(self.read_registers(address))
            yield SensorObservation(
                timestamp_ns=int(__import__("time").time_ns()),
                equipment_id=self.equipment_id,
                sensor_id=sensor_id,
                value=raw * scale,
                unit=unit,
                sampling_hz=1.0,
                quality=1.0,
                provenance=self.provenance,
            )


class MQTTAdapter:
    """MQTT JSON message adapter; transport library remains caller-provided."""

    def __init__(
        self,
        message_iterator: Iterator[str],
        *,
        equipment_id: str,
        provenance: str = "mqtt",
    ) -> None:
        self.message_iterator = message_iterator
        self.equipment_id = equipment_id
        self.provenance = provenance

    def observations(self) -> Iterator[SensorObservation]:
        for message in self.message_iterator:
            payload = json.loads(message)
            yield SensorObservation(
                timestamp_ns=int(payload["timestamp_ns"]),
                equipment_id=str(payload.get("equipment_id", self.equipment_id)),
                sensor_id=str(payload["sensor_id"]),
                value=payload.get("value"),
                unit=str(payload.get("unit", "")),
                sampling_hz=float(payload.get("sampling_hz", 0)),
                quality=float(payload.get("quality", 1.0)),
                provenance=self.provenance,
            )
