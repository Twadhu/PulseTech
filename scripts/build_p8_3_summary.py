"""Consolidate immutable P8.3 outputs without rerunning experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean(values):
    return float(np.mean(values))


def main():
    active = read("reports/p8_3/active_holdout.json")
    development = read("reports/p8_3/active_development.json")
    original = read("reports/p8_3/neurocore_observation_holdout.json")
    modes = active["results"][0]["identification"]
    identification = {
        mode: {
            key: mean([result["identification"][mode][key] for result in active["results"]])
            for key in (
                "normalized_parameter_rmse",
                "parameters_at_optimization_boundaries",
                "mean_jacobian_condition_number",
            )
        }
        for mode in modes
    }
    information = {}
    for mode in modes:
        information[mode] = {}
        for entity in active["results"][0]["information"][mode]:
            information[mode][entity] = {
                key: mean([
                    result["information"][mode][entity][key] for result in active["results"]
                ])
                for key in (
                    "fault_information_per_sample",
                    "fault_direction_rms",
                    "minimum_singular_value",
                    "condition_number",
                )
            }
    information_gain = {}
    for mode in ("multisine", "optimized"):
        information_gain[mode] = {}
        for entity in information[mode]:
            information_gain[mode][entity] = {
                "information_ratio_to_passive": information[mode][entity][
                    "fault_information_per_sample"
                ] / information["passive"][entity]["fault_information_per_sample"],
                "condition_number_ratio_to_passive": information[mode][entity][
                    "condition_number"
                ] / information["passive"][entity]["condition_number"],
            }
    excitation = {
        mode: {
            key: mean([result["excitation"][mode][key] for result in active["results"]])
            for key in (
                "mean_energy_ratio_to_paired_passive",
                "maximum_energy_ratio_error",
                "maximum_absolute_drive",
            )
        }
        for mode in modes
    }
    original_expanded = {}
    for scenario in original["results"][0]["expanded"]:
        original_expanded[scenario] = {}
        for metric in ("false_alarm_rate", "missed_deviation_rate"):
            values = [
                result["expanded"][scenario][metric] for result in original["results"]
                if result["expanded"][scenario][metric] is not None
            ]
            if values:
                original_expanded[scenario][metric] = {
                    "mean": mean(values),
                    "std": float(np.std(values, ddof=1)),
                }
    report = {
        "schema": "machinepulse.p8-3-summary",
        "decision": "Additional physical information required",
        "baselines": {
            "neurocore": "d4efad668c08187590be338da40b71bea06e7530",
            "pulsetech": "f79e22381998988cfbfbaabb5ea3e215d9503de5",
            "p11_inspected": "4ebdfa30569190d9158ffaff676ef02e1c322a65",
        },
        "development": {
            "seed": 1,
            "selected_candidate": "P8_3_profile_optimized",
            "reason": "Lowest development primary missed-deviation rate among profiled controls.",
            "metrics": development["results"][0]["configurations"],
            "weak_result_preserved": True,
        },
        "holdout": {
            "seeds": active["configuration"]["seeds"],
            "sample_and_event_metrics": active["aggregates"],
            "original_neurocore_observation_only": {
                "primary": original["aggregates"]["p8_aux_conservative"],
                "expanded": original_expanded,
            },
        },
        "identification": identification,
        "information": information,
        "information_gain": information_gain,
        "excitation": excitation,
        "structural": active["structural"],
        "sensor_selection": active["sensor_selection"],
        "analytical_resources": {
            "persistent_model_and_scale_bytes_per_entity_float32": 36,
            "recursive_state_bytes_per_session_float32": 64,
            "state_layout": "10 symmetric information entries + 4 right-hand-side entries + 2 sensor EWMA entries",
            "online_linear_algebra": "rank-one 4x4 update and fixed 3x3 LDL' solve; no online SVD/QR/eigendecomposition",
            "approximate_online_scalar_multiply_add_equivalents_per_valid_physical_sample": 55,
            "sensor_ewma_multiply_adds": 2,
            "complexity": "O(p^2+n^3) with fixed p=4,n=3; bounded memory",
            "offline_design": "Nominal multisine grid search with SVD/pseudoinverse diagnostics; host/offline only",
            "fixed_point": "Not implemented for P8.3 profile; preserved P8.2 Q16 gate applies only to the original predictor",
            "precision_limit": "Schur cancellation and observed ill-conditioning require precision/range analysis before MCU fixed-point deployment",
            "timing_energy_firmware_fpga_neuromorphic": "not measured",
        },
        "targets": {
            "false_alarm_below": 0.05,
            "missed_deviations_below": 0.40,
            "any_configuration_meets_all_normal_and_fault_targets": False,
        },
        "verification": {
            "pulsetech_focused_tests": "11 passed",
            "neurocore_q16_focused_regression": "4 passed, 1 xfailed",
            "ruff": "passed",
        },
        "limitations": [
            "Synthetic measurements only; no real hardware, field fault, energy, or causal-intervention validation.",
            "One-step equation-error fitting retains errors-in-variables, delayed load/reference, model mismatch, and correlated disturbances.",
            "Local rank and information gains do not prove global identifiability or diagnostic reliability.",
            "Optimized nominal excitation is not robust across entities and fitted models; fixed multisine often gives more measured information.",
            "Event latency is conditional on detected events; sample-level misses remain high despite event-level detection.",
            "Learning authorization is an output signal only; safe online adaptation was not exercised.",
            "Current, voltage, torque, vibration, temperature, and power cannot be ranked because their physics are absent.",
        ],
    }
    output = Path("reports/p8_3/summary.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": report["decision"],
        "identification": identification,
        "information_gain": information_gain,
        "targets": report["targets"],
    }, indent=2))
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
