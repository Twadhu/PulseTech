"""P9 equipment lifecycle state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class LifecycleStatus(str, Enum):
    REGISTERED = "registered"
    INSTALLING = "installing"
    ACTIVE = "active"
    DEGRADED = "degraded"
    MAINTENANCE = "maintenance"
    RETIRED = "retired"


@dataclass(frozen=True)
class LifecycleRecord:
    equipment_id: str
    timestamp_ns: int
    status: LifecycleStatus
    reason: str
    verified: bool
