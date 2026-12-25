"""Reproduce P6 dataset results and forensic probes without modifying P6."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from machinepulse.experiment_p6_physical_prediction import cwru_rows, paderborn_rows
from machinepulse.p6_physical_adapter import P6EquipmentMemory
from neurocore import ActionPhysicalPredictionCircuit

WORKSPACE = Path(r"C:\Users\My PC\OneDrive\Documents\Kimi\Workspaces\PulseTech")
CWRU = WORKSPACE / "PulseTech" / ".cache" / "cwru-np"
PADERBORN_SOURCE = Path(r"C:\Users\My PC\NeuroLab\datasets\Paderborn\extracted")
PADERBORN = WORKSPACE / ".forensics" / "datasets" / "Paderborn"
OUTPUT = WORKSPACE / ".forensics" / "results"
CONDITIONS = {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"}
CODES = {"K001", "KA01", "KI01", "KI05"}


def copy_required_paderborn() -> int:
    copied = 0
    for source in PADERBORN_SOURCE.rglob("*.mat"):
        condition = "_".join(source.stem.split("_")[:3])
        if condition not in CONDITIONS or not any(code in source.stem for code in CODES):
            continue
        destination = PADERBORN / source.relative_to(PADERBORN_SOURCE)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied += 1
    return copied


def metrics(truths: list[str], predictions: list[str]) -> dict:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(truths, predictions)),
        "normal_false_alarm_rate": float(np.mean([
            prediction != "normal"
            for prediction, truth in zip(predictions, truths, strict=True)
            if truth == "normal"
        ])) if "normal" in truths else 0.0,
        "missed_fault_rate": float(np.mean([
            prediction == "normal"
            for prediction, truth in zip(predictions, truths, strict=True)
            if truth == "fault"
        ])) if "fault" in truths else 0.0,
    }


def reproduce_cwru() -> tuple[dict, dict]:
    rows = cwru_rows(CWRU)
    source = [row for row in rows if row["rpm"] in ("1772", "1797") and row["label"] == "normal"]
    target = [row for row in rows if row["rpm"] in ("1730", "1750")]
    memory = P6EquipmentMemory(6, 2, memory_root=OUTPUT / "memory" / "cwru")
    surprises = []
    for row in source:
        evidence = memory.process(
            "cwru-source", row["features"], action=row["action"],
            context_id=row["recording"], learn_normal=True,
        )
        surprises.append(evidence.surprise)
    threshold = float(np.percentile(surprises or [0.0], 95))
    source_states = len(memory.circuit.states)
    source_updates = sum(state.learning_updates for state in memory.circuit.states.values())
    truths, predictions, persistent = [], [], []
    target_zero_surprises = 0
    for row in target:
        evidence = memory.process(
            "cwru-source", row["features"], action=row["action"],
            context_id=row["recording"], learn_normal=False,
        )
        truths.append(row["label"])
        predictions.append("fault" if evidence.surprise > threshold else "normal")
        persistent.append(evidence.persistent_deviation)
        target_zero_surprises += int(evidence.surprise == 0.0)
    result = {
        "circuit": "Action-Conditioned Multi-Timescale P6",
        "dataset": "CWRU 12 kHz DE12 first 4096-sample window",
        "source_rpm": ["1772", "1797"], "target_rpm": ["1730", "1750"],
        "normal_surprise_threshold": threshold,
        "source_normal_samples": len(source), "target_samples": len(target),
        **metrics(truths, predictions),
        "persistent_deviation_windows": sum(persistent),
    }
    diagnostics = {
        "source_recordings": len({row["recording"] for row in source}),
        "target_recordings": len({row["recording"] for row in target}),
        "recording_intersection": sorted({row["recording"] for row in source} & {row["recording"] for row in target}),
        "source_state_count": source_states,
        "state_count_after_target": len(memory.circuit.states),
        "source_learning_updates": source_updates,
        "target_learning_updates": sum(state.learning_updates for state in memory.circuit.states.values()) - source_updates,
        "target_zero_surprises": target_zero_surprises,
        "source_actions": sorted({tuple(row["action"]) for row in source}),
        "target_actions": sorted({tuple(row["action"]) for row in target}),
    }
    return result, diagnostics


def reproduce_paderborn() -> tuple[dict, dict]:
    rows = paderborn_rows(PADERBORN)
    source = [
        row for row in rows if row["label"] == "normal"
        and row["condition"] in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04")
    ]
    target = [row for row in rows if row["condition"] == "N15_M07_F10"]
    memory = P6EquipmentMemory(6, 2, memory_root=OUTPUT / "memory" / "paderborn")
    surprises = []
    for row in source:
        evidence = memory.process(
            "paderborn-source", row["features"], action=row["action"],
            context_id=row["recording"], learn_normal=True,
        )
        surprises.append(evidence.surprise)
    threshold = float(np.percentile(surprises or [0.0], 95))
    source_states = len(memory.circuit.states)
    source_updates = sum(state.learning_updates for state in memory.circuit.states.values())
    truths, predictions, persistent = [], [], []
    target_zero_surprises = 0
    for row in target:
        evidence = memory.process(
            "paderborn-source", row["features"], action=row["action"],
            context_id=row["recording"], learn_normal=False,
        )
        truths.append(row["label"])
        predictions.append("fault" if evidence.surprise > threshold else "normal")
        persistent.append(evidence.persistent_deviation)
        target_zero_surprises += int(evidence.surprise == 0.0)
    result = {
        "dataset": "Paderborn held condition N15_M07_F10",
        "held_condition": "N15_M07_F10", "normal_surprise_threshold": threshold,
        "source_normal_samples": len(source), "target_samples": len(target),
        **metrics(truths, predictions),
        "persistent_deviation_windows": sum(persistent),
    }
    diagnostics = {
        "source_recordings": len({row["recording"] for row in source}),
        "target_recordings": len({row["recording"] for row in target}),
        "recording_intersection": sorted({row["recording"] for row in source} & {row["recording"] for row in target}),
        "source_state_count": source_states,
        "state_count_after_target": len(memory.circuit.states),
        "source_learning_updates": source_updates,
        "target_learning_updates": sum(state.learning_updates for state in memory.circuit.states.values()) - source_updates,
        "target_zero_surprises": target_zero_surprises,
        "source_actions": sorted({tuple(row["action"]) for row in source}),
        "target_actions": sorted({tuple(row["action"]) for row in target}),
        "source_codes": sorted({row["code"] for row in source}),
        "target_codes": sorted({row["code"] for row in target}),
        "same_bearing_across_source_and_target": "K001",
        "window_samples": 4096,
        "window_step_samples": 8192,
    }
    return result, diagnostics


def mechanism_probes() -> dict:
    shared = ActionPhysicalPredictionCircuit(dimensions=2, action_dimensions=1, surprise_multiplier=1_000_000.0)
    shared.observe("same-entity", [0.1, 0.2], action=[0.3], context_id="recording-a", learn_normal=True)
    shared.observe("same-entity", [0.2, 0.3], action=[0.3], context_id="recording-a", learn_normal=True)
    shared.observe("same-entity", [0.4, 0.5], action=[0.3], context_id="recording-b", learn_normal=True)
    transition_norms = {
        key[1]: float(np.linalg.norm(state.transition)) for key, state in shared.states.items()
    }

    timescales = ActionPhysicalPredictionCircuit(dimensions=2, action_dimensions=1)
    for value in (0.1, 0.2, 0.3):
        timescales.observe("e", [value, value], action=[0.2], learn_normal=True)
    state = timescales.states[("e", "default")]
    saved_state = copy.deepcopy(state)
    baseline = timescales.observe("e", [0.4, 0.4], action=[0.2]).predicted
    timescales.states[("e", "default")] = saved_state
    saved_state.medium += 100.0
    saved_state.slow -= 100.0
    changed = timescales.observe("e", [0.4, 0.4], action=[0.2]).predicted

    magnitude = {}
    for value in (0.1, 1.0):
        circuit = ActionPhysicalPredictionCircuit(dimensions=1, action_dimensions=1)
        circuit.observe("e", [value], action=[0.0])
        circuit.states[("e", "default")].fast.fill(0.0)
        magnitude[str(value)] = circuit.observe("e", [value], action=[0.0]).surprise

    stability = ActionPhysicalPredictionCircuit(dimensions=1, action_dimensions=1)
    norms = []
    errors = []
    for _ in range(20):
        result = stability.observe("e", [1.0], action=[1.0], learn_normal=True)
        norms.append(float(np.linalg.norm(stability.states[("e", "default")].transition)))
        errors.append(result.prediction_error)

    masking = ActionPhysicalPredictionCircuit(dimensions=2, action_dimensions=1)
    masking.observe("e", [1.0, 1.0], action=[1.0], learn_normal=True)
    masked = masking.observe(
        "e", [5.0, 7.0], action=[1.0], sensor_health=[0.0, 0.0], learn_normal=True,
    )
    masked_state = masking.states[("e", "default")]
    return {
        "same_entity_different_recording_contexts": {
            "state_count": len(shared.states),
            "transition_norms": transition_norms,
            "new_context_transition_is_zero": transition_norms["recording-b"] == 0.0,
        },
        "medium_slow_prediction_sensitivity": {
            "max_absolute_prediction_change": float(np.max(np.abs(baseline - changed))),
        },
        "zero_prediction_surprise_by_observation_magnitude": magnitude,
        "constant_transition_learning": {
            "initial_transition_norm": norms[0],
            "final_transition_norm": norms[-1],
            "prediction_errors": errors,
            "all_finite": bool(np.all(np.isfinite(norms + errors))),
        },
        "fully_unhealthy_learning_probe": {
            "prediction_error": masked.prediction_error,
            "learning_updates": masked.learning_updates,
            "fast_state": masked_state.fast.tolist(),
            "previous_observation": masked_state.previous.tolist(),
            "transition_norm": float(np.linalg.norm(masked_state.transition)),
        },
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    copied = copy_required_paderborn()
    cwru, cwru_diagnostics = reproduce_cwru()
    paderborn, paderborn_diagnostics = reproduce_paderborn()
    report = {
        "p6_commits": {
            "NeuroCore": "6b56e271e8b8cfda954ad0be1a803051e2d5241d",
            "PulseTech": "bf77ad77340c3478a7a1cbb0a349968af501f66e",
        },
        "paderborn_files_copied": copied,
        "datasets": {"cwru": cwru, "paderborn": paderborn},
        "diagnostics": {
            "cwru": cwru_diagnostics,
            "paderborn": paderborn_diagnostics,
            "mechanism_probes": mechanism_probes(),
        },
    }
    path = OUTPUT / "p6_forensic_reproduction.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
