"""Recorded/simulation ingestion through one validated contract."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

from ..contracts import MotorSample
from .contracts import AcquisitionFrame


class DataIngestion:
    def validate(self, frame: AcquisitionFrame) -> tuple[str, ...]:
        return frame.validate()

    def motor_sample(self, frame: AcquisitionFrame) -> MotorSample:
        errors = frame.validate()
        if errors:
            raise ValueError("; ".join(errors))
        values = frame.values
        return MotorSample(
            timestamp_s=frame.timestamp_ns / 1e9,
            speed_rad_s=values.get("speed"),
            current_a=values.get("current"),
            voltage_v=values.get("voltage"),
            temperature_c=values.get("temperature"),
            vibration_g=values.get("vibration"),
            load_nm=values.get("load"),
            command_rad_s=values.get("command", 0.0) or 0.0,
            quality=dict(frame.quality),
            timestamps_s={
                name: frame.timestamp_ns / 1e9
                for name in frame.values
            },
            source=frame.source,
        )


class CsvMotorAcquisition:
    def __init__(self, path: str | Path, *, provenance: str = "recorded_csv") -> None:
        self.path = Path(path)
        self.provenance = provenance

    def frames(self) -> Iterator[AcquisitionFrame]:
        with self.path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "timestamp_s" not in reader.fieldnames:
                raise ValueError("CSV requires timestamp_s")
            for row in reader:
                try:
                    timestamp_s = float(row["timestamp_s"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid timestamp_s") from exc
                values: dict[str, float | None] = {}
                units: dict[str, str] = {}
                sampling_hz: dict[str, float] = {}
                quality: dict[str, float] = {}
                missing = []
                for name in ("speed", "current", "voltage", "temperature", "vibration", "load", "command"):
                    text = row.get(name)
                    if text in (None, ""):
                        values[name] = None
                        missing.append(name)
                        continue
                    values[name] = float(text)
                units.update({
                    "speed": "rad/s",
                    "current": "A",
                    "voltage": "V",
                    "temperature": "degC",
                    "vibration": "g",
                    "load": "Nm",
                    "command": "rad/s",
                })
                for name in values:
                    quality[name] = float(row.get(f"{name}_quality", 1.0))
                yield AcquisitionFrame(
                    timestamp_ns=int(timestamp_s * 1e9),
                    source="recorded_csv",
                    provenance=self.provenance,
                    values=values,
                    units=units,
                    sampling_hz=sampling_hz,
                    quality=quality,
                    missing=tuple(missing),
                )
