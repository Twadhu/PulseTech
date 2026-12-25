"""Collate observed P8 test, environment, artifact, and decision verification."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pywt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "p8"
PYTHON = sys.executable


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def parse_log(name: str) -> dict:
    text = (REPORTS / name).read_text(encoding="utf-8")
    summary = next(line for line in reversed(text.splitlines()) if "passed" in line)
    return {
        "summary": summary,
        **{
            key: int(match.group(1))
            for key in ("passed", "skipped", "xfailed", "failed", "warnings", "subtests")
            if (match := re.search(rf"(\d+) {key}", summary))
        },
    }


def sha256(name: str) -> str:
    return hashlib.sha256((REPORTS / name).read_bytes()).hexdigest()


def main() -> dict:
    final = load("synthetic_final.json")
    audit = load("independent_audit.json")
    pip_check = subprocess.run([PYTHON, "-m", "pip", "check"], check=True, capture_output=True, text=True)
    report = {
        "schema": "machinepulse.p8-verification-results",
        "version": 1,
        "decision": "Redesign",
        "decision_rule": "Any missed frozen primary criterion means Redesign; no candidate passed all seven.",
        "pytest_plugin_autoload": "disabled",
        "tests": {
            "neurocore": {
                "command": "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest -q",
                "working_directory": ".worktrees/NeuroCore-P8",
                "exit_code": 0,
                **parse_log("test-neurocore-console.txt"),
                "strict_xfail_meaning": "Random-model Q16.16 extended adaptive probe fails its pre-registered numerical target.",
            },
            "pulsetech": {
                "command": "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=../NeuroCore-P8/src;src python -m pytest -q",
                "working_directory": ".worktrees/PulseTech-P8",
                "exit_code": 0,
                **parse_log("test-pulsetech-console.txt"),
            },
            "neurosafe_unchanged": {
                "command": "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=<absolute NeuroCore-P8/src>;src python -m pytest -q",
                "working_directory": "NeuroSafe",
                "exit_code": 0,
                **parse_log("test-neurosafe-console.txt"),
                "source_modifications": 0,
                "safety_interpretation": "Software compatibility only; not medical or physical safety evidence.",
            },
            "ruff_neurocore": {
                "command": "python -m ruff check src tests",
                "exit_code": 0,
                "summary": (REPORTS / "ruff-neurocore.txt").read_text(encoding="utf-8").strip(),
            },
            "ruff_pulsetech": {
                "command": "python -m ruff check src tests scripts/generate_p8_figures.py scripts/audit_p8.py scripts/build_p8_verification.py",
                "exit_code": 0,
                "summary": (REPORTS / "ruff-pulsetech.txt").read_text(encoding="utf-8").strip(),
            },
        },
        "environment": {
            "python_executable": PYTHON,
            "python_version": sys.version,
            "numpy": np.__version__,
            "pip_check": pip_check.stdout.strip(),
            "pywavelets_metadata": metadata.version("PyWavelets"),
            "pywavelets_runtime": pywt.__version__,
            "pywavelets_discrepancy_unresolved": metadata.version("PyWavelets") != pywt.__version__,
            "optional_packages": {
                name: importlib.util.find_spec(name) is not None
                for name in ("PySide6", "torch", "snntorch", "nengo", "brian2", "lava")
            },
            "host_compiler": "MSVC 14.41",
            "gcc_clang_arm_cross_compiler_found": False,
        },
        "independent_audit": {
            "artifact": "reports/p8/independent_audit.json",
            "candidates_recomputed": len(audit["final_aggregates_recomputed"]),
            **audit["state_and_leakage"],
            "random_model_q16_stress": audit["random_model_q16_stress"],
            "corrected_findings": audit["corrected_findings"],
        },
        "final_candidates": {
            name: {
                "all_primary_targets_pass": values["all_primary_targets_pass"],
                "resource_budget_pass": values["resource_budget_pass"],
                "acceptance_checks": values["acceptance_checks"],
            }
            for name, values in final["aggregates"].items()
        },
        "artifact_sha256": {
            name: sha256(name)
            for name in (
                "synthetic_final.json", "real.json", "numerics.json", "independent_audit.json",
                "synthetic_development.json", "synthetic-tradeoff.json", "calibration_forensics.json",
            )
        },
        "limitations": [
            "No independent-bearing validation: CWRU identities unavailable; Paderborn K001 overlaps source/target.",
            "Passive recordings provide no causal action-effect evidence.",
            "Random-model Q16.16 extended adaptive stress fails the 0.005 prediction-error target.",
            "No cross-compiled firmware, physical MCU/FPGA execution, target timing, or energy measurement.",
            "Array payloads exclude object/allocator/code/serialization overhead; session growth must be bounded in production.",
            "PyWavelets installed metadata is 1.10.0 while runtime pywt.__version__ is 1.8.0.",
            "Software tests do not establish medical or physical safety.",
        ],
        "energy": "not_measured",
    }
    output = REPORTS / "test_results.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    conservative = [row for row in final["results"] if row["model"] == "p8_aux_conservative"]
    print("Conservative per-seed table:")
    for row in conservative:
        summary = row["summary"]
        print(row["seed"], *(f"{summary[key]:.10f}" for key in (
            "false_alarm_rate", "missed_deviation_rate", "calibration_coverage_error",
            "h8_rmse", "update_frequency", "unseen_rmse", "retention_rmse",
        )))
    print("Conservative expanded means:")
    for scenario, values in audit["conservative_expanded_means"].items():
        print(scenario, values)
    print("Conservative matched-false-alarm means:")
    for point in audit["matched_false_alarm_means"]["p8_aux_conservative"]:
        print(point)
    print(f"Saved {output}")
    return report


if __name__ == "__main__":
    main()
