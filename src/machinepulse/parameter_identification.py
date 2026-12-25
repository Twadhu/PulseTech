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
    *,
    inductance_h: float | None = None,
    sample_period_s: float | None = None,
) -> ParameterEstimate:
    """Fit V = R*i + Ke*omega + L*di/dt to uniformly sampled data.

    Omitting inductance and sample period retains the algebraic steady-state fit.
    For transient data, both must be supplied so the known inductive voltage is
    removed before estimating resistance and back-EMF constant.
    """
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
    if (inductance_h is None) != (sample_period_s is None):
        raise ValueError("inductance_h and sample_period_s must be supplied together")
    target = voltage
    if inductance_h is not None and sample_period_s is not None:
        if not np.isfinite(inductance_h) or inductance_h <= 0:
            raise ValueError("inductance_h must be finite and positive")
        if not np.isfinite(sample_period_s) or sample_period_s <= 0:
            raise ValueError("sample_period_s must be finite and positive")
        current_dot = np.gradient(current, sample_period_s)
        target = voltage - inductance_h * current_dot
    design = np.column_stack([current, speed])
    solution, _residual, rank, _singular = np.linalg.lstsq(design, target, rcond=None)
    resistance = max(float(solution[0]), 1e-9)
    back_emf = max(float(solution[1]), 1e-9)
    covariance = np.zeros((2, 2))
    uncertainty = (1e-6, 1e-6)
    if rank == 2 and len(voltage) > 2:
        gram_inverse = np.linalg.pinv(design.T @ design)
        residual = target - design @ solution
        residual_error = float(np.sum(residual**2) / (len(voltage) - 2))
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
