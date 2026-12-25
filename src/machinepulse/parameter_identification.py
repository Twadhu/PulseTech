"""Constrained DC motor parameter identification for P11."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParameterEstimate:
    resistance_ohm: float
    back_emf_constant: float
    uncertainty: tuple[float, float]
    rank: int
    identifiability: str


def estimate_dc_electrical_parameters(
    voltage: np.ndarray,
    current: np.ndarray,
    speed: np.ndarray,
) -> ParameterEstimate:
    voltage = np.asarray(voltage, dtype=float)
    current = np.asarray(current, dtype=float)
    speed = np.asarray(speed, dtype=float)
    if len(voltage) != len(current) or len(voltage) != len(speed) or len(voltage) < 3:
        raise ValueError("identification data lengths must match and contain at least 3 points")
    if not (
        np.all(np.isfinite(voltage))
        and np.all(np.isfinite(current))
        and np.all(np.isfinite(speed))
    ):
        raise ValueError("identification data must be finite")
    design = np.column_stack([current, speed])
    solution, _residual, rank, _singular = np.linalg.lstsq(design, voltage, rcond=None)
    resistance = max(float(solution[0]), 1e-9)
    back_emf = max(float(solution[1]), 1e-9)
    covariance = np.zeros((2, 2))
    uncertainty = (1e-6, 1e-6)
    if rank == 2 and len(voltage) > 2:
        gram_inverse = np.linalg.pinv(design.T @ design)
        residual_error = float(np.mean((voltage - design @ solution)**2))
        covariance = residual_error * gram_inverse
        uncertainty = (
            float(np.sqrt(max(covariance[0, 0], 0))),
            float(np.sqrt(max(covariance[1, 1], 0))),
        )
    identifiability = "identifiable" if rank == 2 else "rank_deficient"
    return ParameterEstimate(
        resistance,
        back_emf,
        uncertainty,
        rank,
        identifiability,
    )
