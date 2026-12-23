"""Progressive degradation tracking with no unsupported failure-date claims."""

from collections import deque
from dataclasses import dataclass

from neurocore import Forecast, LinearTrend

from ..contracts import MotorSample
from ..diagnostics import DiagnosticResult


@dataclass(frozen=True)
class HealthAssessment:
    health_index: float
    degradation: float
    forecast: Forecast | None
    early_warning: bool
    uncertainty: float
    status: str


class HealthMonitor:
    def __init__(self, window: int = 40, *, horizon_s: float = 5.0, warning_threshold: float = 45.0) -> None:
        self._health: deque[tuple[float, float]] = deque(maxlen=window)
        self.horizon_s = float(horizon_s)
        self.warning_threshold = float(warning_threshold)

    def update(self, sample: MotorSample, diagnosis: DiagnosticResult) -> HealthAssessment:
        fault = max((item.score for item in diagnosis.hypotheses), default=0.0)
        residual = max((abs(value) for value in diagnosis.evidence.residuals.values()), default=0.0)
        temperature = sample.temperature_c or 25.0
        thermal = max(0.0, (temperature - 45.0) / 45.0)
        health = max(0.0, min(100.0, 100.0 - 65.0 * fault - 8.0 * residual - 30.0 * thermal))
        self._health.append((sample.timestamp_s, health))
        forecast = None
        if len(self._health) >= 3:
            times = [row[0] for row in self._health]
            values = [row[1] for row in self._health]
            if len(set(times)) == len(times):
                forecast = LinearTrend.forecast(times, values, horizon_s=self.horizon_s, threshold=self.warning_threshold, direction="below")
        early_warning = bool(forecast and forecast.risk and forecast.confidence >= 0.5 and health > self.warning_threshold)
        uncertainty = 1.0 - (forecast.confidence if forecast else 0.0)
        status = "insufficient_trend_data" if forecast is None else ("early_warning" if early_warning else "horizon_estimated")
        return HealthAssessment(health, 100.0 - health, forecast, early_warning, uncertainty, status)
