"""Deterministic Python-simulation experiments with measured, exportable results."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path
from statistics import mean
from typing import Any

from .edge import MachinePulseEdge
from .simulation import SCENARIOS, MotorSimulator

FAULT_LABEL = {"mechanical_resistance": "mechanical_resistance", "vibration_abnormality": "vibration_abnormality", "overheating": "overheating", "speed_sensor_drift": "speed_sensor_fault", "sensor_dropout": "speed_sensor_fault", "reduced_actuator": "actuator_degradation", "command_mismatch": "actuator_degradation"}
NORMAL_SCENARIOS = ("normal", "changing_load")
DEFAULT_SCENARIOS = SCENARIOS


def _commit() -> str:
    try:
        result = subprocess.run(("git", "rev-parse", "HEAD"), capture_output=True, text=True, timeout=3, check=False)
        return result.stdout.strip() if result.returncode == 0 else "unavailable"
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def _delay(times: list[float], onset: float) -> float | None:
    return times[0] - onset if times else None


def run_experiment(scenario: str, seed: int) -> dict[str, Any]:
    started = time.perf_counter()
    edge = MachinePulseEdge(seed=seed)
    simulator = MotorSimulator(scenario, seed)
    frames = list(simulator.frames())
    rows = [edge.process(frame.sample) for frame in frames]
    normal = scenario in NORMAL_SCENARIOS
    active = [index for index, frame in enumerate(frames) if frame.fault_active and not normal]
    baseline = [index for index, frame in enumerate(frames) if frame.sample.timestamp_s >= edge.warmup_s]
    detected = [bool(row["hypotheses"]) for row in rows]
    false_alarms = sum(detected[index] for index in baseline) if normal else 0
    misses = sum(not detected[index] for index in active)
    detection_times = [frames[index].sample.timestamp_s for index in active if detected[index]]
    failure_times = [row["timestamp_s"] for row in rows if row["machine_health"] is not None and row["machine_health"] < 45]
    warning_times = [row["timestamp_s"] for row in rows if row["prediction"]["early_warning"]]
    lead_time = failure_times[0] - warning_times[0] if failure_times and warning_times and warning_times[0] < failure_times[0] else None
    expected_label = FAULT_LABEL.get(scenario)
    neural_rows = [(frame, row) for frame, row in zip(frames, rows, strict=True) if frame.fault_active and row["raw_neural_prediction"]]
    neural_correct = sum(row["raw_neural_prediction"]["label"] == expected_label for frame, row in neural_rows) if expected_label else None
    prediction_errors = []
    for index, row in enumerate(rows):
        forecast = row["prediction"]
        if forecast["horizon_s"] is None:
            continue
        target = row["timestamp_s"] + forecast["horizon_s"]
        future = next((later for later in rows[index + 1:] if later["timestamp_s"] >= target), None)
        if future and future["machine_health"] is not None:
            prediction_errors.append(abs(forecast["predicted_health"] - future["machine_health"]))
    virtual_errors = [abs(row["virtual_speed"]["speed_rad_s"] - frame.true_speed_rad_s) for frame, row in zip(frames, rows, strict=True) if frame.fault_active and scenario in ("sensor_dropout", "speed_sensor_drift") and row["compensation"]["active"] and row["virtual_speed"]["speed_rad_s"] is not None]
    compensation_rows = [row for row in rows if row["compensation"]["active"]]
    compensation_approved = [row for row in compensation_rows if row["approved_simulation_action"] and row["approved_simulation_action"]["demand"] <= 0.5]
    references = {}
    for method in ("threshold", "ewma", "cusum", "physics"):
        detections = [bool(row["reference_detections"].get(method, {}).get("detected")) for row in rows]
        times = [frames[index].sample.timestamp_s for index in active if detections[index]]
        references[method] = {"false_alarm_rate": (sum(detections[index] for index in baseline) / len(baseline) if normal else 0.0), "missed_fault_rate": (sum(not detections[index] for index in active) / len(active) if active else None), "detection_delay_s": _delay(times, simulator.fault_onset_s)}
    neural_detections = [bool(row["raw_neural_prediction"] and row["raw_neural_prediction"]["label"] not in ("normal", "unknown")) for row in rows]
    neural_times = [frames[index].sample.timestamp_s for index in active if neural_detections[index]]
    return {
        "scenario": scenario,
        "seed": seed,
        "source": "python_simulation",
        "samples": len(rows),
        "false_alarm_rate": false_alarms / len(baseline) if normal else 0.0,
        "missed_fault_rate": misses / len(active) if active else None,
        "detection_delay_s": _delay(detection_times, simulator.fault_onset_s),
        "early_warning_lead_time_s": lead_time,
        "diagnostic_accuracy": neural_correct / len(neural_rows) if neural_correct is not None and neural_rows else None,
        "neural_decision_coverage": len(neural_rows) / len(active) if active else None,
        "prediction_error_health_points": mean(prediction_errors) if prediction_errors else None,
        "virtual_sensor_mae_rad_s": mean(virtual_errors) if virtual_errors else None,
        "compensation_approved_rate": len(compensation_approved) / len(compensation_rows) if compensation_rows else None,
        "abstention_rate": sum(row["raw_neural_prediction"] is None for row in rows[10:]) / max(1, len(rows[10:])),
        "rejected_action_rate": sum(row["safety"]["decision"] == "rejected" for row in rows) / len(rows),
        "runtime_s": time.perf_counter() - started,
        "reference_methods": references,
        "neuromorphic": {"false_alarm_rate": (sum(neural_detections[index] for index in baseline) / len(baseline) if normal else 0.0), "missed_fault_rate": (sum(not neural_detections[index] for index in active) / len(active) if active else None), "detection_delay_s": _delay(neural_times, simulator.fault_onset_s)},
    }


def run_suite(seeds: tuple[int, ...] = tuple(range(1, 11)), scenarios: tuple[str, ...] = DEFAULT_SCENARIOS) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds) or any(isinstance(seed, bool) or seed < 1 for seed in seeds):
        raise ValueError("seeds must be unique positive integers")
    if not scenarios or any(scenario not in SCENARIOS for scenario in scenarios):
        raise ValueError("unknown experiment scenario")
    runs = [run_experiment(scenario, seed) for scenario in scenarios for seed in seeds]
    numeric = ("false_alarm_rate", "missed_fault_rate", "detection_delay_s", "early_warning_lead_time_s", "diagnostic_accuracy", "prediction_error_health_points", "virtual_sensor_mae_rad_s", "compensation_approved_rate", "abstention_rate", "rejected_action_rate", "runtime_s")
    aggregate = {name: mean(values) if (values := [row[name] for row in runs if row[name] is not None]) else None for name in numeric}
    return {"schema": "machinepulse.foundation-experiment", "version": 1, "commit": _commit(), "training": "none", "seeds": list(seeds), "scenarios": list(scenarios), "runs": runs, "aggregate": aggregate, "limitations": "Synthetic Python model only; no physical-machine, energy-saving, or superiority claim."}


def export_json(report: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target


def export_csv(report: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = report["runs"]
    fields = [key for key in rows[0] if key != "reference_methods" and key != "neuromorphic"]
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})
    return target
