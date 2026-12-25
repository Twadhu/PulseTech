"""P8.3 nuisance-profiled information and constrained excitation design.

All designs are offline nominal-model calculations. Fault labels and evaluation
trajectories are never used to select an excitation. Every active waveform is
returned with unit RMS so callers can exactly match a passive episode's energy.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .p8_2_information import DT, LOADS, PARAMETERS

FREQUENCIES = (0.07, 0.11, 0.17, 0.23, 0.31, 0.41)
FIXED_FREQUENCIES = (0.11, 0.31)
POSITION_LIMIT = 2.5
VELOCITY_LIMIT = 3.5


def matrix_metrics(matrix: np.ndarray) -> dict:
    """Return noise-free local rank metrics without implying global identifiability."""
    matrix = np.asarray(matrix, dtype=float)
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > max(matrix.shape) * np.finfo(float).eps * singular[0]))
    return {
        "singular_values": singular.tolist(),
        "rank": rank,
        "minimum_singular_value": float(singular[-1]),
        "condition_number": float(singular[0] / singular[-1]) if singular[-1] > 1e-12 else None,
    }


def schur_profile(jacobian: np.ndarray, fault_column: int = -1) -> dict:
    """Eliminate nuisance columns using the Schur complement of J'J.

    If J=[Jn,Jd], the fault score after optimizing the nuisance parameters has
    information Id = Jd'Jd - Jd'Jn(Jn'Jn)^+Jn'Jd. The pseudoinverse also makes
    rank-deficient nuisance directions explicit instead of inventing information.
    """
    jacobian = np.asarray(jacobian, dtype=float)
    nuisance = np.delete(jacobian, fault_column, axis=1)
    fault = jacobian[:, fault_column]
    nuisance_inverse = np.linalg.pinv(nuisance.T @ nuisance, rcond=1e-10)
    projected = fault - nuisance @ (nuisance_inverse @ (nuisance.T @ fault))
    full_information = jacobian.T @ jacobian
    fault_information = float(projected @ projected)
    return {
        "projected_fault": projected,
        "fault_information": fault_information,
        "fault_direction_norm": float(np.linalg.norm(fault)),
        "full_information": full_information,
        "nuisance_rank": int(np.linalg.matrix_rank(nuisance, tol=1e-10)),
        "metrics": matrix_metrics(jacobian),
    }


def _unit_multisine(steps: int, frequencies: tuple[float, float], phase: float = 0.0) -> np.ndarray:
    index = np.arange(steps, dtype=float)
    waveform = np.sin(frequencies[0] * index + phase) + 0.65 * np.sin(
        frequencies[1] * index - 0.5 * phase
    )
    return waveform / np.sqrt(np.mean(waveform**2))


def fixed_excitation(steps: int) -> np.ndarray:
    return _unit_multisine(steps, FIXED_FREQUENCIES)


def _nominal_rows(
    entity_id: str,
    context_id: str,
    waveform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate nominal dynamics and return states plus physical sensitivities."""
    mass0, spring0, damping0, gain0, delay = PARAMETERS[entity_id]
    load = LOADS[context_id]
    mass = mass0 + 0.32 * load
    spring = spring0 * (1 + 0.16 * load)
    damping = damping0 * (1 + 0.1 * load)
    gain = gain0 / (1 + 0.22 * load)
    state = np.array([0.15, 0.0])
    history = np.zeros((3, 2))
    states = []
    rows = []
    for index, drive in enumerate(waveform):
        brake = 0.5 + 0.45 * np.sin(index * 0.037 + load * 2)
        history[1:] = history[:-1]
        history[0] = [drive, brake]
        delayed = history[min(delay, 2)]
        position, velocity = state
        acceleration = (
            -spring * position - 0.22 * position**3 - damping * velocity
            - 0.18 * max(0.0, delayed[1]) * velocity + gain * delayed[0]
        ) / mass
        prediction = DT * acceleration
        # Nuisance order is mass, damping, gain; final column is spring degradation.
        row = [
            -prediction / mass,
            -DT * (1 + 0.1 * load) * velocity / mass,
            DT * delayed[0] / ((1 + 0.22 * load) * mass),
            -DT * spring0 * (1 + 0.16 * load) * position / mass,
        ]
        rows.append(row)
        states.append(state.copy())
        velocity = np.clip(velocity + prediction, -4, 4)
        position = np.clip(position + DT * velocity, -3, 3)
        state = np.array([position, velocity])
    return np.asarray(states), np.asarray(rows), history


@lru_cache(maxsize=64)
def optimized_excitation(entity_id: str, context_id: str, steps: int) -> tuple[float, ...]:
    """Grid-search a small multisine family using projected fault information.

    Unit RMS makes energy cost identical for every candidate. Candidates that
    exceed conservative nominal state limits are rejected. The returned waveform
    is immutable and cached; the search uses only nominal entity/context physics.
    """
    best = None
    for first in FREQUENCIES:
        for second in FREQUENCIES:
            if second <= first:
                continue
            for phase in (0.0, np.pi / 2):
                waveform = _unit_multisine(steps, (first, second), phase)
                states, rows, _ = _nominal_rows(entity_id, context_id, waveform)
                if (
                    np.max(np.abs(states[:, 0])) > POSITION_LIMIT
                    or np.max(np.abs(states[:, 1])) > VELOCITY_LIMIT
                ):
                    continue
                information = schur_profile(rows[2:])["fault_information"]
                # Tiny deterministic tie-break; it cannot override information.
                objective = information - 1e-9 * (first + second)
                if best is None or objective > best[0]:
                    best = (objective, waveform)
    if best is None:
        return tuple(fixed_excitation(steps))
    return tuple(best[1])


def excitation(mode: str, entity_id: str, context_id: str, steps: int) -> np.ndarray:
    if mode == "multisine":
        return fixed_excitation(steps)
    if mode == "optimized":
        return np.asarray(optimized_excitation(entity_id, context_id, steps))
    raise ValueError(f"unknown active excitation: {mode}")


def structural_counterexample(steps: int = 128) -> dict:
    """Show that excitation cannot remove context/degradation collinearity."""
    waveform = fixed_excitation(steps)
    states, _, _ = _nominal_rows("entity-a", "condition-2", waveform)
    position = states[:, 0]
    observation_only = np.column_stack([0.3 * position, 0.6 * position, np.full(steps, 0.2)])
    load_row = np.tile([1.0, 0.0, 0.0], (steps, 1))
    reference_row = np.tile([0.0, 0.0, 1.0], (steps, 1))
    return {
        "parameters": ["context_delta", "degradation_delta", "sensor_bias"],
        "null_direction": [1.0, -0.5, 0.0],
        "active_observation_only": matrix_metrics(observation_only),
        "active_plus_load": matrix_metrics(np.vstack([observation_only, load_row])),
        "active_plus_load_reference": matrix_metrics(
            np.vstack([observation_only, load_row, reference_row])
        ),
        "conclusion": (
            "Excitation changes magnitudes but not the exact context/degradation nullspace. "
            "Independent load information is required in a fixed-context episode; an independent "
            "reference is additionally required for direct primary/reference sensor consistency."
        ),
    }


def sensor_selection() -> dict:
    """Enumerate only sensors represented by the actual P8.2 physical model."""
    # Cause model: unknown load, spring degradation, primary position bias.
    # Use a nonconstant, physically excited position for the collinear dynamic terms.
    states, rows, _ = _nominal_rows("entity-a", "condition-2", fixed_excitation(64))
    cause = np.column_stack([0.3 * states[:, 0], 0.6 * states[:, 0], np.full(64, 0.2)])
    load = np.tile([1.0, 0.0, 0.0], (64, 1)) / 0.04
    reference = np.tile([0.0, 0.0, 1.0], (64, 1)) / 0.012
    configurations = {}
    for name, extra in {
        "primary_only": np.empty((0, 3)),
        "load_only": load,
        "reference_only": reference,
        "load_and_reference": np.vstack([load, reference]),
    }.items():
        matrix = np.vstack([cause, extra])
        metrics = matrix_metrics(matrix)
        configurations[name] = {
            **metrics,
            "direct_primary_reference_consistency": name in {"reference_only", "load_and_reference"},
            "additional_channels": {
                "primary_only": 0,
                "load_only": 1,
                "reference_only": 2,
                "load_and_reference": 3,
            }[name],
        }
    return {
        "configurations": configurations,
        "minimum_all_three_causes_and_sensor_consistency": "load_and_reference",
        "unscored_candidates": {
            "current_voltage_torque_power": "No electrical or torque physics in this simulator.",
            "vibration_temperature": "No vibration or thermal physics in this simulator.",
            "shaft_speed": "Velocity reference is evaluated; a separate shaft-speed sensor is not modeled.",
        },
        "scope": "Local linear cause analysis with the stated synthetic noise; not a hardware purchase recommendation.",
        "nominal_dynamic_conditioning_check": matrix_metrics(rows),
    }
