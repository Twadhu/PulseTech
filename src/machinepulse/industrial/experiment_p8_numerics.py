"""Generate and compare Python/host-C P8 numerical execution artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from neurocore import PortableP8Reference, Q16P8Reference

from .p7_benchmark import make_synthetic_episodes
from .p8_candidates import build_p8_models


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default="")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--output", default="reports/p8/numerics.json")
    parser.add_argument("--work", default="reports/p8/numerics")
    args = parser.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    splits = make_synthetic_episodes(1, 256)
    model = build_p8_models()["p8_aux_conservative"]
    model.fit_shared(splits["train"])
    model.fit_adapters(splits["train"])
    model.calibrate(splits["calibration"])
    core = model.physical.circuit
    core.open("entity-a", "condition-0", "p8-numerics")
    adapter = core.adapters[("entity-a", "condition-0")]
    combined = core.shared_weights + adapter.weights
    initial_groups = (
        combined.reshape(-1), core.shared_weights.reshape(-1), adapter.residual_variance,
        model.monitor.global_scale, model.monitor.interval_quantile,
        np.asarray([model.monitor.threshold]), np.asarray([model.monitor.physical_weight]),
    )
    (work / "initial.csv").write_text(
        "\n".join(",".join(f"{value:.17g}" for value in group) for group in initial_groups) + "\n",
        encoding="utf-8",
    )
    rng = np.random.default_rng(8301)
    probes = np.zeros((args.steps, 7))
    for index in range(args.steps):
        probes[index, :2] = np.clip(rng.normal(0, 0.25, 2), -3, 3)
        probes[index, 2:4] = rng.uniform(-1, 1, 2)
        probes[index, 4:6] = 1.0
        if index % 97 in (10, 11, 12):
            probes[index, 4 + index % 2] = 0.0
        probes[index, 6] = 1.0
    np.savetxt(work / "probes.csv", probes, delimiter=",", fmt="%.17g")
    reference = PortableP8Reference.from_event_memory(
        core, "entity-a", "condition-0", "p8-numerics", model.monitor
    )
    single = PortableP8Reference.from_event_memory(
        core, "entity-a", "condition-0", "p8-numerics", model.monitor, float32=True
    )
    fixed = Q16P8Reference(
        combined, adapter.residual_variance, model.monitor.global_scale,
        model.monitor.interval_quantile, model.monitor.threshold,
        physical_weight=model.monitor.physical_weight, shared_weights=core.shared_weights,
    )
    float_rows = []
    single_rows = []
    fixed_rows = []
    for row in probes:
        inputs = (row[:2], row[2:4], row[4:6])
        learn = bool(row[6])
        float_rows.append(reference.observe(*inputs, learn=learn))
        single_rows.append(single.observe(*inputs, learn=learn))
        fixed_rows.append(fixed.observe(*inputs, learn=learn))
    float_physical = np.asarray([row.physical_predicted for row in float_rows])
    single_physical = np.asarray([row.physical_predicted for row in single_rows])
    fixed_physical = np.asarray([row.physical_predicted for row in fixed_rows])
    report = {
        "schema": "machinepulse.p8-numerical-verification",
        "version": 1,
        "configuration": {
            "steps": args.steps,
            "observation_envelope": [-3.0, 3.0],
            "action_envelope": [-1.0, 1.0],
            "health": "binary with deterministic single-channel dropout bursts",
            "learning": "declared normal probe stream; monitor/event authorization remains active",
            "source": "P8 auxiliary conservative model, synthetic seed 1",
            "host_driver": args.driver or None,
            "cross_compiled_firmware": False,
            "physical_hardware_execution": False,
            "energy": "not_measured",
        },
        "python": {
            "float32_max_abs_prediction_error": float(np.max(np.abs(float_physical - single_physical))),
            "q16_max_abs_prediction_error": float(np.max(np.abs(float_physical - fixed_physical))),
            "q16_short_256_max_abs_prediction_error": float(np.max(np.abs(float_physical[:256] - fixed_physical[:256]))),
            "q16_saturations": fixed.saturations,
            "q16_int64_overflows": fixed.int64_overflows,
            "q16_update_decision_mismatches": sum(
                left.update_applied != right.update_applied
                for left, right in zip(float_rows, fixed_rows, strict=True)
            ),
            "q16_target_pass_short_256": bool(np.max(np.abs(float_physical[:256] - fixed_physical[:256])) <= 5e-3),
            "q16_target_pass_full_run": bool(np.max(np.abs(float_physical - fixed_physical)) <= 5e-3),
        },
    }
    if args.driver:
        double_output = work / "host-double.csv"
        q16_output = work / "host-q16.csv"
        summary = work / "host-summary.txt"
        subprocess.run([
            str(Path(args.driver).resolve()), str((work / "initial.csv").resolve()),
            str((work / "probes.csv").resolve()), str(double_output.resolve()),
            str(q16_output.resolve()), str(summary.resolve()),
        ], check=True)
        host_double = np.loadtxt(double_output, delimiter=",", ndmin=2)
        host_q16 = np.loadtxt(q16_output, delimiter=",", ndmin=2)
        python_auxiliary = np.asarray([row.auxiliary_predicted for row in float_rows])
        python_evidence = np.asarray([row.evidence for row in float_rows])
        q16_auxiliary = np.asarray([row.auxiliary_predicted for row in fixed_rows])
        q16_evidence = np.asarray([row.evidence for row in fixed_rows])
        summary_values = dict(
            line.strip().split("=", 1) for line in summary.read_text(encoding="utf-8").splitlines()
        )
        report["host_c"] = {
            "float64_max_abs_prediction_error_vs_scalar_python": float(np.max(np.abs(host_double[:, :2] - float_physical))),
            "float64_max_abs_auxiliary_error_vs_scalar_python": float(np.max(np.abs(host_double[:, 2:4] - python_auxiliary))),
            "float64_max_abs_evidence_error_vs_scalar_python": float(np.max(np.abs(host_double[:, 4] - python_evidence))),
            "q16_max_abs_prediction_error_vs_python_q16": float(np.max(np.abs(host_q16[:, :2] - fixed_physical))),
            "q16_max_abs_auxiliary_error_vs_python_q16": float(np.max(np.abs(host_q16[:, 2:4] - q16_auxiliary))),
            "q16_max_abs_evidence_error_vs_python_q16": float(np.max(np.abs(host_q16[:, 4] - q16_evidence))),
            "float64_target_pass_1e-12": bool(
                np.max(np.abs(host_double[:, :2] - float_physical)) <= 1e-12
                and np.max(np.abs(host_double[:, 2:4] - python_auxiliary)) <= 1e-12
            ),
            "q16_python_c_exact_prediction_match": bool(np.array_equal(host_q16[:, :2], fixed_physical)),
            "summary": {key: int(value) for key, value in summary_values.items()},
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output.resolve()}")
    return report


if __name__ == "__main__":
    main()
