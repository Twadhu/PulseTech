"""Small observability counterexamples for the P8.2 information experiment.

The scalar residual is r_t = y_{t+1} - (1-k0)y_t - g*u_t with
k(c,d) = k0 + kc(c-c0) + kd*d and y=x+b. Along a trajectory,
r = x*kc*Δc + x*kd*Δd + k0*b + nominal_residual.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def matrix_report(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > 1e-10))
    return {
        "shape": list(matrix.shape),
        "singular_values": singular.tolist(),
        "numerical_rank": rank,
        "condition_number": float(singular[0] / singular[-1]) if rank == matrix.shape[1] else None,
        "rank_deficient": rank < matrix.shape[1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/p8_2/observability.json")
    args = parser.parse_args()
    index = np.arange(1, 65)
    state = 0.4 + 0.3 * np.sin(0.17 * index) + 0.1 * np.cos(0.071 * index)
    k0, kc, kd = 0.2, 0.3, 0.6
    residual_jacobian = np.column_stack([state * kc, state * kd, np.full(64, k0)])
    load_row = np.tile([1.0, 0.0, 0.0], (64, 1))
    reference_row = np.tile([0.0, 0.0, 1.0], (64, 1))
    matrices = {
        "A_observation_only": residual_jacobian,
        "B_plus_noisy_load_idealized_jacobian": np.vstack([residual_jacobian, load_row]),
        "reference_only_ablation": np.vstack([residual_jacobian, reference_row]),
        "C_plus_load_and_redundant_sensor_idealized_jacobian": np.vstack([
            residual_jacobian, load_row, reference_row
        ]),
        "D_hybrid_same_information_as_C": np.vstack([
            residual_jacobian, load_row, reference_row
        ]),
    }
    context_direction = residual_jacobian[:, :1]
    projector = np.eye(64) - context_direction @ np.linalg.pinv(context_direction)
    fault_direction = residual_jacobian[:, 1:2]
    projected = projector @ fault_direction

    # Explicit observation-equivalent bias/equilibrium counterexample.
    gravity_gain, input_value, bias = 0.8, 0.5, 0.1
    shifted_input = input_value + k0 * bias / gravity_gain
    x = np.zeros(16)
    shifted = np.zeros(16)
    x[0] = 0.2
    shifted[0] = x[0] + bias
    for t in range(15):
        x[t + 1] = (1 - k0) * x[t] + gravity_gain * input_value
        shifted[t + 1] = (1 - k0) * shifted[t] + gravity_gain * shifted_input
    observations_original = x + bias
    observations_alternative = shifted
    report = {
        "schema": "machinepulse.p8-2-observability",
        "parameters": ["context_delta", "degradation_delta", "sensor_bias"],
        "matrices": {name: matrix_report(matrix) for name, matrix in matrices.items()},
        "A_context_degradation_null_direction": [1.0, -kc / kd, 0.0],
        "context_projection_relative_fault_norm_remaining": float(
            np.linalg.norm(projected) / np.linalg.norm(fault_direction)
        ),
        "bias_equilibrium_counterexample": {
            "bias": bias,
            "original_input": input_value,
            "alternative_input": shifted_input,
            "initial_alternative_state_shift": bias,
            "maximum_observation_difference": float(np.max(np.abs(
                observations_original - observations_alternative
            ))),
            "interpretation": "A sensor offset and a shifted physical equilibrium/input produce identical observations.",
        },
        "scope": "Local noise-free rank analysis; finite noisy detection performance is evaluated separately.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
