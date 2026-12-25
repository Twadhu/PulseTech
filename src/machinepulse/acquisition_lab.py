"""P10 acquisition packet validation and bounded replay buffer."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AcquisitionPacket:
    equipment_id: str
    timestamp_ns: int
    sequence: int
    sensor_id: str
    value: float | None
    unit: str
    quality: float
    provenance: str


class PacketValidator:
    def __init__(self) -> None:
        self._last_sequence: dict[str, int] = {}
        self._last_timestamp: dict[str, int] = {}

    def validate(self, packet: AcquisitionPacket) -> tuple[str, ...]:
        errors = []
        if not packet.equipment_id or not packet.sensor_id:
            errors.append("invalid_identity")
        if packet.timestamp_ns < 0 or packet.sequence < 0:
            errors.append("invalid_timestamp_or_sequence")
        if packet.value is not None and not math.isfinite(packet.value):
            errors.append("invalid_value")
        if not 0 <= packet.quality <= 1:
            errors.append("invalid_quality")
        key = (packet.equipment_id, packet.sensor_id)
        key_text = f"{key[0]}:{key[1]}"
        last_sequence = self._last_sequence.get(key_text)
        last_timestamp = self._last_timestamp.get(key_text)
        if last_sequence is not None and packet.sequence <= last_sequence:
            errors.append("duplicate_or_out_of_order_sequence")
        if last_timestamp is not None and packet.timestamp_ns < last_timestamp:
            errors.append("out_of_order_timestamp")
        self._last_sequence[key_text] = packet.sequence
        self._last_timestamp[key_text] = packet.timestamp_ns
        return tuple(errors)
