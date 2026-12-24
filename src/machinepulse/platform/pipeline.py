"""Equipment diagnostic orchestration over existing MachinePulse modules."""

from __future__ import annotations

from dataclasses import dataclass

from neurocore import OperatingMode

from ..contracts import MotorSample
from ..edge import MachinePulseEdge
from .contracts import EquipmentProfile


@dataclass(frozen=True)
class MaintenanceFeedback:
    equipment_id: str
    detected_fault: str | None
    confidence: float
    recommendation: str
    verified: bool
    neural_shadow: bool
    source: str


class EquipmentDiagnosticPipeline:
    def __init__(self, equipment: EquipmentProfile, *, seed: int = 0) -> None:
        errors = equipment.validate()
        if errors:
            raise ValueError("; ".join(errors))
        self.equipment = equipment
        self.edge = MachinePulseEdge(
            seed=seed,
            mode=OperatingMode.SIMULATION,
            adaptive=False,
            entity_id=equipment.equipment_id,
        )

    def process(self, sample: MotorSample) -> tuple[dict, MaintenanceFeedback]:
        telemetry = self.edge.process(sample)
        fault = telemetry["detected_fault"]
        confidence = float(telemetry["diagnostic_confidence"] or 0.0)
        if fault:
            recommendation = "inspect-and-confirm"
        elif telemetry["prediction"]["early_warning"]:
            recommendation = "monitor-and-plan-inspection"
        else:
            recommendation = "continue-monitoring"
        feedback = MaintenanceFeedback(
            equipment_id=self.equipment.equipment_id,
            detected_fault=fault,
            confidence=confidence,
            recommendation=recommendation,
            verified=False,
            neural_shadow=True,
            source=telemetry["source"],
        )
        return telemetry, feedback
