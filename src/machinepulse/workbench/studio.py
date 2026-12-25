"""P9 Studio snapshot adapter."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StudioOverview:
    registered_equipment: int
    sensor_health_summary: str
    active_alerts: int
    recent_diagnostics: int
    active_experiments: int
    model_status: str
    source: str
