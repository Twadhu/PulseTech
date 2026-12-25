"""Transparent P11 fault-hypothesis ranking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FaultHypothesis:
    name: str
    score: float
    supporting_evidence: tuple[str, ...]
    contradicting_evidence: tuple[str, ...]
    missing_information: tuple[str, ...]


def rank_hypotheses(
    *,
    speed_residual: float,
    current_residual: float,
    temperature_residual: float,
    sensor_health: dict[str, float],
    unknown_threshold: float = 0.15,
    ambiguity_margin: float = 0.05,
) -> tuple[list[FaultHypothesis], str]:
    hypotheses = [
        FaultHypothesis(
            "increased_friction",
            max(0.0, -speed_residual + current_residual),
            ("low speed residual with high current",) if -speed_residual + current_residual > 0 else (),
            ("healthy speed-current relation",) if speed_residual >= 0 else (),
            ("torque/load measurement",),
        ),
        FaultHypothesis(
            "unexpected_load",
            max(0.0, -speed_residual + current_residual),
            ("speed drop and current increase",),
            ("stable load command",),
            ("independent load sensor",),
        ),
        FaultHypothesis(
            "cooling_degradation",
            max(0.0, temperature_residual),
            ("high temperature residual",) if temperature_residual > 0 else (),
            ("normal temperature-current relation",) if temperature_residual <= 0 else (),
            ("cooling flow or thermal boundary data",),
        ),
        FaultHypothesis(
            "electrical_resistance_increase",
            max(0.0, current_residual),
            ("current residual at voltage",) if current_residual > 0 else (),
            ("healthy voltage-current relation",) if current_residual <= 0 else (),
            ("terminal resistance measurement",),
        ),
        FaultHypothesis(
            "sensor_bias",
            max(0.0, 1.0 - sum(sensor_health.values()) / max(1, len(sensor_health))),
            ("sensor health disagreement",) if any(value < 0.9 for value in sensor_health.values()) else (),
            ("all sensors healthy",) if all(value >= 0.9 for value in sensor_health.values()) else (),
            ("independent calibration reference",),
        ),
    ]
    hypotheses.sort(key=lambda item: item.score, reverse=True)
    if not hypotheses or hypotheses[0].score < unknown_threshold:
        return hypotheses, "unknown_or_insufficient_evidence"
    if len(hypotheses) > 1 and hypotheses[0].score - hypotheses[1].score < ambiguity_margin:
        return hypotheses, "ambiguous"
    return hypotheses, "ranked"
