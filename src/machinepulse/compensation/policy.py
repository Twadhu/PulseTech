"""Bounded compensation recommendations; the independent gate has final authority."""

from dataclasses import dataclass

from ..diagnostics import DiagnosticResult
from ..prognostics import HealthAssessment
from .virtual_sensor import VirtualSpeedEstimate


@dataclass(frozen=True)
class CompensationRecommendation:
    action: str
    demand: float
    reason: str
    compensation_active: bool = False
    independent_support: bool = False


class CompensationPolicy:
    def recommend(self, diagnosis: DiagnosticResult, health: HealthAssessment, virtual_speed: VirtualSpeedEstimate | None, *, emergency_stop: bool = False) -> CompensationRecommendation:
        if emergency_stop:
            return CompensationRecommendation("safe_stop", 0.0, "operator_emergency_stop")
        names = {item.name for item in diagnosis.hypotheses}
        if "speed_sensor_fault" in names:
            if virtual_speed is not None and virtual_speed.independent_support and virtual_speed.confidence >= 0.60:
                return CompensationRecommendation("use_virtual_sensor", 0.40, "speed_sensor_unreliable_virtual_speed_available", True, True)
            return CompensationRecommendation("safe_stop", 0.0, "speed_sensor_unreliable_without_verified_compensation")
        if health.health_index < 30.0:
            return CompensationRecommendation("safe_stop", 0.0, "machine_health_below_operating_limit")
        if diagnosis.hypotheses:
            return CompensationRecommendation("reduce_demand", 0.40, "fault_hypothesis_requires_limited_simulation")
        if health.early_warning:
            return CompensationRecommendation("reduce_demand", 0.40, "predictive_early_warning")
        return CompensationRecommendation("continue", 1.0, "no_supported_fault_hypothesis")
