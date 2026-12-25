"""Consolidate immutable P8.2 experimental outputs without recomputation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--neurocore-reports", default="../NeuroCore-P8-2/reports/p8_2")
    parser.add_argument("--output", default="reports/p8_2/summary.json")
    args = parser.parse_args()
    neurocore = Path(args.neurocore_reports)
    information = read("reports/p8_2/information_holdout.json")
    observability = read("reports/p8_2/observability.json")
    original = read("reports/p8_2/neurocore_observation_holdout.json")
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
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                }
    numerical = [
        read(neurocore / "integer_gate_original.json")["result"],
        *[
            read(neurocore / f"integer_gate_holdout_{seed}.json")["result"]
            for seed in (491, 592, 693)
        ],
        read(neurocore / "integer_gate_margin_0_10_diagnostic.json")["result"],
    ]
    report = {
        "schema": "machinepulse.p8-2-summary",
        "decision": "Redesign",
        "observability": observability,
        "original_neurocore_observation_only": {
            "primary": original["aggregates"]["p8_aux_conservative"],
            "expanded": original_expanded,
        },
        "fresh_information_ablation": information["aggregates"],
        "information_protocol": information["configuration"],
        "numerical_single_source_gate": numerical,
        "analytical_cost_estimates": {
            "scope": "Model/evidence arrays only; common thresholds and session bookkeeping excluded; float32 bytes",
            "A_observation_only": {
                "persistent_bytes_per_entity": 40,
                "linear_prediction_multiply_adds": 8,
                "transient_sequential_bytes": 0,
            },
            "B_noisy_load": {
                "persistent_bytes_per_entity": 28,
                "physics_multiply_add_equivalent_estimate": 12,
                "physics_divisions": 2,
            },
            "C_load_and_reference": {
                "persistent_bytes_per_entity": 44,
                "physics_multiply_add_equivalent_estimate": 12,
                "sensor_subtractions": 2,
            },
            "D_hybrid": {
                "persistent_bytes_per_entity": 44,
                "transient_sequential_bytes": 16,
                "physics_multiply_add_equivalent_estimate": 12,
                "sensor_subtractions": 2,
                "sequential_multiply_adds": 4,
            },
            "integer_gate": "No additional embedded gate state; floating replication is host validation only",
            "energy_and_timing": "not measured",
        },
        "verification": {
            "neurocore_regression": "72 passed, 1 xfailed",
            "pulsetech_focused_tests": "4 passed",
            "ruff": "passed in both repositories",
        },
        "real_data": "not run: independent load and redundant sensor measurements are unavailable",
    }
    output = Path(args.output)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": report["decision"],
        "original_primary": {
            key: report["original_neurocore_observation_only"]["primary"][key]
            for key in ("false_alarm_rate", "missed_deviation_rate")
        },
        "numerical": numerical,
    }, indent=2))
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
