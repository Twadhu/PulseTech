"""P5 predictive normal-dynamics experiment on CWRU and Paderborn."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cwru import load_cwru_windows
from .evaluation import scores
from .features import fused_features
from .paderborn import bearing_code_label, load_paderborn_windows
from .predictive_memory import PredictiveMultiTimescaleMemory


def sequence_transitions(windows, transform, key):
    grouped = {}
    for window in windows:
        grouped.setdefault(key(window), []).append(window)
    x_now = []
    x_next = []
    labels = []
    by_sequence = {}
    for identity, sequence in grouped.items():
        sequence = sorted(sequence, key=lambda item: item.start)
        vectors = np.asarray([transform(item.signal) for item in sequence])
        truth = np.asarray([
            "normal" if getattr(item, "fault_location", "none") == "none"
            else "fault"
            for item in sequence
        ])
        if hasattr(sequence[0], "bearing_code"):
            truth = np.asarray([
                "normal" if bearing_code_label(item.bearing_code) == "normal" else "fault"
                for item in sequence
            ])
        by_sequence[identity] = (vectors, truth)
        if len(vectors) > 1:
            x_now.extend(vectors[:-1])
            x_next.extend(vectors[1:])
            labels.extend(truth[1:])
    return (
        np.asarray(x_now),
        np.asarray(x_next),
        np.asarray(labels),
        by_sequence,
    )


def test_surprise(memory, by_sequence):
    predictions = []
    truths = []
    surprises = []
    for vectors, truth in by_sequence.values():
        if len(vectors) > 1:
            surprise = memory.surprise(vectors[:-1], vectors[1:])
            predictions.extend(["fault" if value > memory.threshold else "normal" for value in surprise])
            truths.extend(truth[1:].tolist())
            surprises.extend(surprise.tolist())
    if not predictions:
        raise ValueError("No chronological transitions available")
    return np.asarray(truths), np.asarray(predictions), np.asarray(surprises)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwru-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--paderborn-root", default=r"C:\Users\My PC\NeuroLab\datasets\Paderborn\extracted")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\p5-predictive-memory")
    args = parser.parse_args()

    report = {"hypothesis": "Predictive multi-timescale surprise normal-dynamics memory",
              "control": "95th-percentile normal residual",
              "seed": args.seed, "datasets": {}}

    cwru = load_cwru_windows(
        args.cwru_root, channel="DE", fault_sizes=(7, 14, 21),
        window_samples=4096, stride_samples=4096,
    )
    cwru_source = [item for item in cwru
                   if item.rpm in ("1772", "1797") and item.fault_location == "none"]
    cwru_target = [item for item in cwru
                   if item.rpm in ("1730", "1750")]
    x_now, x_next, _, _source_sequences = sequence_transitions(
        cwru_source, fused_features, lambda item: item.recording
    )
    memory = PredictiveMultiTimescaleMemory(alpha=0.1)
    memory.fit_normal_transitions(x_now, x_next)
    cwru_updates = memory.event_triggered_update(x_now, x_next)
    _, _, _, target_sequences = sequence_transitions(
        cwru_target, fused_features, lambda item: item.recording
    )
    truth, prediction, surprise = test_surprise(memory, target_sequences)
    report["datasets"]["cwru"] = {
        "source_windows": len(cwru_source),
        "target_windows": len(cwru_target),
        "threshold": memory.threshold,
        "event_triggered_updates": cwru_updates,
        "metrics": scores(truth, prediction),
        "surprise_mean": float(surprise.mean()),
        "surprise_std": float(surprise.std()),
    }

    paderborn = load_paderborn_windows(
        args.paderborn_root, channel="vibration",
        window_samples=4096, stride_samples=4096,
    )
    normal_source = [
        item for item in paderborn
        if bearing_code_label(item.bearing_code) == "normal"
        and item.operating_condition in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04")
    ]
    paderborn_target = [
        item for item in paderborn
        if item.operating_condition == "N15_M07_F10"
    ]
    x_now, x_next, _, _source_sequences = sequence_transitions(
        normal_source, fused_features, lambda item: item.run_name
    )
    memory_p = PredictiveMultiTimescaleMemory(alpha=0.1)
    memory_p.fit_normal_transitions(x_now, x_next)
    paderborn_updates = memory_p.event_triggered_update(x_now, x_next)
    _, _, _, target_sequences = sequence_transitions(
        paderborn_target, fused_features, lambda item: item.run_name
    )
    truth, prediction, surprise = test_surprise(memory_p, target_sequences)
    report["datasets"]["paderborn"] = {
        "source_windows": len(normal_source),
        "target_windows": len(paderborn_target),
        "held_condition": "N15_M07_F10",
        "threshold": memory_p.threshold,
        "event_triggered_updates": paderborn_updates,
        "metrics": scores(truth, prediction),
        "surprise_mean": float(surprise.mean()),
        "surprise_std": float(surprise.std()),
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictive_memory.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
