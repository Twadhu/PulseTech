"""Explicit equipment operating-context representation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class OperatingContext(str, Enum):
    STARTUP = "startup"
    NORMAL = "normal"
    VARIABLE_LOAD = "variable_load"
    VARIABLE_SPEED = "variable_speed"
    SHUTDOWN = "shutdown"
    TRANSIENT = "transient"
    MAINTENANCE = "maintenance"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ContextTransition:
    equipment_id: str
    timestamp_ns: int
    previous: OperatingContext
    current: OperatingContext
    reason: str
    confidence: float


class OperatingContextEngine:
    def __init__(self) -> None:
        self._current: dict[str, OperatingContext] = {}

    def transition(
        self,
        equipment_id: str,
        timestamp_ns: int,
        *,
        speed: float | None,
        load: float | None,
        maintenance: bool = False,
    ) -> ContextTransition:
        previous = self._current.get(equipment_id, OperatingContext.UNKNOWN)
        if maintenance:
            current = OperatingContext.MAINTENANCE
            reason = "maintenance_profile"
            confidence = 1.0
        elif speed is not None and speed <= 1.0:
            current = OperatingContext.SHUTDOWN
            reason = "near_zero_speed"
            confidence = 0.9
        elif speed is not None and speed < 10.0:
            current = OperatingContext.STARTUP
            reason = "startup_speed_range"
            confidence = 0.75
        elif load is not None and load > 0.85:
            current = OperatingContext.VARIABLE_LOAD
            reason = "high_load_context"
            confidence = 0.8
        elif speed is not None and speed > 0.0:
            current = OperatingContext.NORMAL
            reason = "stable_speed_and_load"
            confidence = 0.7
        else:
            current = OperatingContext.UNKNOWN
            reason = "insufficient_observation"
            confidence = 0.0
        self._current[equipment_id] = current
        return ContextTransition(
            equipment_id,
            timestamp_ns,
            previous,
            current,
            reason,
            confidence,
        )
