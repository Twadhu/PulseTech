"""P8 reproducible diagnostic report export."""

from __future__ import annotations

import json
from pathlib import Path


def export_diagnostic_report(
    path: str | Path,
    *,
    equipment_id: str,
    timestamp_ns: int,
    status: dict,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({
            "equipment_id": equipment_id,
            "timestamp_ns": timestamp_ns,
            "status": status,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def export_diagnostic_markdown(
    path: str | Path,
    *,
    equipment_id: str,
    timestamp_ns: int,
    status: dict,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    evidence = ", ".join(status.get("evidence", ()) ) or "none"
    text = (
        "# MachinePulse diagnostic report\n\n"
        f"- Equipment: `{equipment_id}`\n"
        f"- Timestamp ns: `{timestamp_ns}`\n"
        f"- Sensor quality: `{status.get('sensor_quality')}`\n"
        f"- Physical state: `{status.get('physical_state')}`\n"
        f"- Anomaly: `{status.get('anomaly')}`\n"
        f"- Fault suspected: `{status.get('fault_suspected')}`\n"
        f"- Fault classified: `{status.get('fault_classified') or 'none'}`\n"
        f"- Degradation: `{status.get('degradation_trend')}`\n"
        f"- Failure predicted: `{status.get('failure_predicted')}`\n"
        f"- Confidence: `{status.get('confidence')}`\n"
        f"- Evidence: `{evidence}`\n"
        f"- Neural shadow: `{status.get('neural_shadow')}`\n"
    )
    target.write_text(text, encoding="utf-8")
    return target
