"""P6 MachinePulse experiment for action-conditioned physical prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score

from .p6_physical_adapter import P6EquipmentMemory


def time_features(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal, dtype=float).reshape(-1)
    x = x - x.mean()
    rms = max(float(np.sqrt(np.mean(x * x))), 1e-12)
    peak = float(np.max(np.abs(x)))
    normalized = x / rms
    return np.array([
        np.log(rms + 1e-12),
        np.log(peak + 1e-12),
        np.log(float(np.mean(normalized**4)) + 1e-12),
        float(np.mean(normalized**3)),
        peak / rms,
        float(np.mean(np.abs(normalized))),
    ])


def cwru_label(path: Path) -> str:
    name = path.stem
    return "normal" if name.endswith("_Normal") else "fault"


def cwru_rows(root: Path) -> list[dict]:
    rows = []
    for rpm_dir in sorted((root / "Data").glob("* RPM")):
        rpm = rpm_dir.name.split()[0]
        for path in sorted(rpm_dir.glob("*.npz")):
            label = cwru_label(path)
            if "DE12" not in path.stem and not path.stem.endswith("_Normal"):
                continue
            if "_7_" not in path.stem and not path.stem.endswith("_Normal"):
                continue
            with np.load(path, allow_pickle=False) as recording:
                signal = recording["DE"].reshape(-1).astype(float)
            if len(signal) < 4096:
                continue
            for start in range(0, len(signal) - 4096 + 1, 4096):
                section = signal[start:start + 4096]
                rows.append({
                    "rpm": rpm,
                    "recording": path.stem,
                    "label": label,
                    "features": time_features(section),
                    "action": np.array([float(rpm) / 2000.0, 0.5]),
                })
    return rows


def paderborn_rows(root: Path) -> list[dict]:
    rows = []
    for code_dir in sorted(root.rglob("*.mat")):
        name = code_dir.stem
        if "K001" in name:
            label = "normal"
            code = "K001"
        elif "KA01" in name:
            label = "fault"
            code = "KA01"
        elif "KI01" in name:
            label = "fault"
            code = "KI01"
        elif "KI05" in name:
            label = "fault"
            code = "KI05"
        else:
            continue
        condition_match = name.split("_")[0:3]
        condition = "_".join(condition_match)
        mat = loadmat(code_dir)
        record_key = name
        if record_key not in mat:
            continue
        record = mat[record_key][0, 0]
        y = record["Y"]
        names = y["Name"].reshape(-1)
        data = y["Data"].reshape(-1)
        signal = None
        for name_field, values in zip(names, data, strict=True):
            name_text = str(name_field.item()) if hasattr(name_field, "item") else str(name_field)
            if "vibration" in name_text:
                signal = np.asarray(values).reshape(-1).astype(float)
                break
        if signal is None:
            continue
        for start in range(0, len(signal) - 4096 + 1, 8192):
            rows.append({
                "code": code,
                "condition": condition,
                "recording": name,
                "label": label,
                "features": time_features(signal[start:start + 4096]),
                "action": np.array([1.0 if "N15" in condition else 0.0, 1.0 if "M07" in condition else 0.0]),
            })
    return rows


def main():
    cwru_root = Path(r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    output = Path(r"C:\Users\My PC\NeuroLab\worktrees\PulseTech-P6\reports\p6-predictive")
    output.mkdir(parents=True, exist_ok=True)

    rows = cwru_rows(cwru_root)
    source = [row for row in rows if row["rpm"] in ("1772", "1797") and row["label"] == "normal"]
    target = [row for row in rows if row["rpm"] in ("1730", "1750")]
    memory = P6EquipmentMemory(6, 2, memory_root=output / "memory")
    normal_surprises = []
    for row in source:
        evidence = memory.process(
            "cwru-source",
            row["features"],
            action=row["action"],
            context_id=row["recording"],
            learn_normal=True,
        )
        normal_surprises.append(evidence.surprise)
    threshold = float(np.percentile(normal_surprises or [0.0], 95))
    truths = []
    predictions = []
    persistent = []
    for row in target:
        evidence = memory.process(
            "cwru-source",
            row["features"],
            action=row["action"],
            context_id=row["recording"],
            learn_normal=False,
        )
        truth = row["label"]
        prediction = "fault" if evidence.surprise > threshold else "normal"
        truths.append(truth)
        predictions.append(prediction)
        persistent.append(evidence.persistent_deviation)

    cwru_report = {
        "circuit": "Action-Conditioned Multi-Timescale P6",
        "dataset": "CWRU 12 kHz DE12 first 4096-sample window",
        "source_rpm": ["1772", "1797"],
        "target_rpm": ["1730", "1750"],
        "normal_surprise_threshold": threshold,
        "source_normal_samples": len(source),
        "target_samples": len(target),
        "balanced_accuracy": float(balanced_accuracy_score(truths, predictions)),
        "persistent_deviation_windows": sum(persistent),
        "normal_false_alarm_rate": float(
            np.mean([prediction != "normal" for prediction, truth in zip(predictions, truths) if truth == "normal"])
        ) if any(truth == "normal" for truth in truths) else 0.0,
        "missed_fault_rate": float(
            np.mean([prediction == "normal" for prediction, truth in zip(predictions, truths) if truth == "fault"])
        ) if any(truth == "fault" for truth in truths) else 0.0,
    }

    paderborn_root = Path(r"C:\Users\My PC\NeuroLab\datasets\Paderborn\extracted")
    pb_rows = paderborn_rows(paderborn_root)
    paderborn_source = [
        row for row in pb_rows
        if row["label"] == "normal"
        and row["condition"] in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04")
    ]
    paderborn_target = [
        row for row in pb_rows
        if row["condition"] == "N15_M07_F10"
    ]
    paderborn_memory = P6EquipmentMemory(6, 2, memory_root=output / "paderborn_memory")
    source_surprises = []
    for row in paderborn_source:
        evidence = paderborn_memory.process(
            "paderborn-source",
            row["features"],
            action=row["action"],
            context_id=row["recording"],
            learn_normal=True,
        )
        source_surprises.append(evidence.surprise)
    paderborn_threshold = float(np.percentile(source_surprises or [0.0], 95))
    p_truths = []
    p_predictions = []
    p_persistent = []
    for row in paderborn_target:
        evidence = paderborn_memory.process(
            "paderborn-source",
            row["features"],
            action=row["action"],
            context_id=row["recording"],
            learn_normal=False,
        )
        p_truths.append(row["label"])
        p_predictions.append("fault" if evidence.surprise > paderborn_threshold else "normal")
        p_persistent.append(evidence.persistent_deviation)
    paderborn_report = {
        "dataset": "Paderborn held condition N15_M07_F10",
        "held_condition": "N15_M07_F10",
        "normal_surprise_threshold": paderborn_threshold,
        "source_normal_samples": len(paderborn_source),
        "target_samples": len(paderborn_target),
        "balanced_accuracy": float(balanced_accuracy_score(p_truths, p_predictions)),
        "normal_false_alarm_rate": float(
            np.mean([prediction != "normal" for prediction, truth in zip(p_predictions, p_truths) if truth == "normal"])
        ) if any(truth == "normal" for truth in p_truths) else 0.0,
        "missed_fault_rate": float(
            np.mean([prediction == "normal" for prediction, truth in zip(p_predictions, p_truths) if truth == "fault"])
        ) if any(truth == "fault" for truth in p_truths) else 0.0,
        "persistent_deviation_windows": sum(p_persistent),
    }

    report = {"circuit": "Action-Conditioned Multi-Timescale P6", "datasets": {
        "cwru": cwru_report,
        "paderborn": paderborn_report,
    }}
    (output / "p6_physical_prediction.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
