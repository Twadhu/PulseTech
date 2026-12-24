"""Leakage-safe pilot on real CWRU drive-end bearing vibration recordings."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .neurocore_adapter import MachinePulseNeuroCoreAdapter

LABELS = ("normal", "inner_race", "ball", "outer_race")
TRAIN_RPM = ("1797", "1772")
TEST_RPM = ("1750", "1730")


def _label(path: Path) -> str | None:
    name = path.stem
    if name.endswith("_Normal"):
        return "normal"
    if "_IR_7_" in name:
        return "inner_race"
    if "_B_7_" in name:
        return "ball"
    if "_OR@6_7_" in name:
        return "outer_race"
    return None


def _features(signal: np.ndarray) -> np.ndarray:
    centered = signal - signal.mean()
    rms = max(float(np.sqrt(np.mean(centered**2))), 1e-12)
    standardized = centered / rms
    kurtosis = float(np.mean(standardized**4))
    peak = float(np.max(np.abs(centered)))
    # Logarithms prevent a single amplitude feature from dominating encoding.
    return np.array([np.log(rms + 1e-12), np.log(peak + 1e-12), np.log(kurtosis + 1e-12), peak / rms])


def load_recordings(root=".cache/cwru-np", *, windows_per_recording=4, window_samples=12_000):
    """Keep complete recordings and motor loads on one side of the split."""
    root = Path(root)
    rows = []
    for rpm in TRAIN_RPM + TEST_RPM:
        for path in sorted((root / "Data" / f"{rpm} RPM").glob("*.npz")):
            label = _label(path)
            if label is None or not (path.stem.endswith("DE12") or path.stem.endswith("Normal")):
                continue
            with np.load(path, allow_pickle=False) as recording:
                if "DE" not in recording:
                    continue
                signal = recording["DE"].reshape(-1).astype(float)
            for index in range(min(windows_per_recording, len(signal) // window_samples)):
                section = signal[index * window_samples:(index + 1) * window_samples]
                rows.append({
                    "label": label, "rpm": rpm, "recording": path.stem,
                    "window": index, "features": _features(section),
                })
    if {row["rpm"] for row in rows} != set(TRAIN_RPM + TEST_RPM):
        raise ValueError("CWRU mirror does not contain all required load families")
    return rows


def _scores(rows, predictions):
    recalls = {
        label: float(np.mean([
            prediction == label for prediction, row in zip(predictions, rows, strict=True) if row["label"] == label
        ]))
        for label in LABELS
    }
    return {
        "accuracy": float(np.mean([prediction == row["label"] for prediction, row in zip(predictions, rows, strict=True)])),
        "balanced_accuracy": float(np.mean(list(recalls.values()))),
        "per_class_recall": recalls,
        "normal_false_alarm_rate": 1.0 - recalls["normal"],
        "fault_missed_as_normal_rate": float(np.mean([
            prediction == "normal" for prediction, row in zip(predictions, rows, strict=True) if row["label"] != "normal"
        ])),
    }


def run_cwru_pilot(output_dir="reports/neurocore-p4", data_root=".cache/cwru-np"):
    rows = load_recordings(data_root)
    training = [row for row in rows if row["rpm"] in TRAIN_RPM]
    testing = [row for row in rows if row["rpm"] in TEST_RPM]
    train_raw = np.asarray([row["features"] for row in training])
    lower, upper = train_raw.min(axis=0), train_raw.max(axis=0)
    scale = np.where(upper > lower, upper - lower, 1.0)
    for row in rows:
        row["signature"] = np.clip((row["features"] - lower) / scale, 0, 1).tolist()
    x_train = np.asarray([row["signature"] for row in training])
    x_test = np.asarray([row["signature"] for row in testing])
    centroids = {
        label: x_train[[row["label"] == label for row in training]].mean(axis=0)
        for label in LABELS
    }
    nearest = [min(LABELS, key=lambda label: np.linalg.norm(sample - centroids[label])) for sample in x_test]
    report = {
        "source": "CWRU Bearing Data Center recordings, NumPy mirror by Rigas et al.",
        "mirror": "https://github.com/srigas/CWRU_Bearing_NumPy",
        "original_source": "https://engineering.case.edu/bearingdatacenter",
        "scope": "12 kHz drive-end, 0.007-inch seeded faults; four one-second windows per recording",
        "split": "recording/load-disjoint: train 1797/1772 RPM, test 1750/1730 RPM; no random window split",
        "train_samples": len(training), "test_samples": len(testing),
        "train_recordings": sorted({row["recording"] for row in training}),
        "test_recordings": sorted({row["recording"] for row in testing}),
        "nearest_centroid": _scores(testing, nearest), "neurocore": {},
        "limitations": "Single pilot seed; seeded laboratory faults, not field degradation or compensatory control. Raw data are not committed.",
    }
    for architecture in ("p2", "p3"):
        adapter = MachinePulseNeuroCoreAdapter(LABELS, seed=0, architecture=architecture)
        started = time.perf_counter()
        for row in training:
            adapter.learn("cwru-bearing", "drive-end", row["signature"], row["label"], verified=True)
        training_seconds = time.perf_counter() - started
        predictions, latencies = [], []
        for row in testing:
            started = time.perf_counter()
            predictions.append(adapter.infer("cwru-bearing", "drive-end", row["signature"]).label)
            latencies.append(time.perf_counter() - started)
        report["neurocore"][architecture] = {
            **_scores(testing, predictions), "training_seconds": training_seconds,
            "mean_inference_ms": float(np.mean(latencies) * 1000),
            "p95_inference_ms": float(np.percentile(latencies, 95) * 1000),
        }
        print(architecture, json.dumps(report["neurocore"][architecture]), flush=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cwru_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run_cwru_pilot(), indent=2))
