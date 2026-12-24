"""Cached short P4 ablations for identifying damaging P3 mechanisms."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from neurocore.learning import TemporalAssociationConfig

from .diagnostics import DIAGNOSTIC_HYPOTHESES
from .neurocore_adapter import MachinePulseNeuroCoreAdapter
from .neurocore_p3_experiments import dataset, infer, metrics


def cached_dataset(seed, *, command_rad_s=None, cache_dir=".cache/p4"):
    suffix = "default" if command_rad_s is None else f"speed-{command_rad_s}"
    path = Path(cache_dir) / f"motor-{seed}-{suffix}.npz"
    if not path.exists():
        rows = dataset(seed, command_rad_s=command_rad_s)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            signature=np.asarray([row["signature"] for row in rows]),
            context=np.asarray([row["context"] for row in rows]),
            truth=np.asarray([row["truth"] for row in rows]),
            baseline=np.asarray([row["baseline"] or "" for row in rows]),
            scenario=np.asarray([row["scenario"] for row in rows]),
            baseline_latency=np.asarray([row["baseline_latency"] for row in rows]),
        )
    data = np.load(path, allow_pickle=False)
    return [
        {
            "signature": signature.tolist(), "context": str(context), "truth": str(truth),
            "baseline": str(baseline) or None, "scenario": str(scenario),
            "baseline_latency": float(latency),
        }
        for signature, context, truth, baseline, scenario, latency in zip(
            data["signature"], data["context"], data["truth"], data["baseline"],
            data["scenario"], data["baseline_latency"], strict=True,
        )
    ]


def chronological_subset(rows, stride=3):
    return [row for index, row in enumerate(rows) if index % stride == 0]


def per_class_recall(rows):
    return {
        label: float(np.mean([row["predicted"] == label for row in rows if row["truth"] == label]))
        for label in sorted({row["truth"] for row in rows})
    }


def run_ablation_pilot(output_dir="reports/neurocore-p4", *, stride=3, epochs=1):
    training = chronological_subset(cached_dataset(1), stride)
    testing = chronological_subset(cached_dataset(11), stride)
    default = TemporalAssociationConfig()
    variants = {
        "p3_full": (default, 4),
        "no_temporal_history": (default, 1),
        "unsigned_encoding": (replace(default, signed_encoding=False), 4),
        "no_self_recurrence": (replace(default, recurrent=False), 4),
        "no_lateral_inhibition": (replace(default, lateral_inhibition=False), 4),
        "spike_count_readout": (replace(default, competitive_readout=False), 4),
        "immediate_stdp": (replace(default, reward_modulated=False), 4),
        "train_every_trial": (replace(default, mistake_driven=False), 4),
    }
    report = {
        "experiment": "one-factor-at-a-time P3 pilot; chronological subsets",
        "seed": 0, "training_seed": 1, "test_seed": 11, "stride": stride, "epochs": epochs,
        "training_samples": len(training), "test_samples": len(testing),
        "class_counts": {label: sum(row["truth"] == label for row in training) for label in sorted({row["truth"] for row in training})},
        "baseline": metrics(testing, "baseline"), "variants": {},
    }
    for name, (config, temporal_window) in variants.items():
        adapter = MachinePulseNeuroCoreAdapter(
            DIAGNOSTIC_HYPOTHESES, architecture="p3", temporal_config=config,
            temporal_window=temporal_window,
        )
        started = time.perf_counter()
        for _ in range(epochs):
            for row in training:
                adapter.learn("evaluation-fleet", row["context"], row["signature"], row["truth"], verified=True)
        training_seconds = time.perf_counter() - started
        predictions, latencies = infer(adapter, testing)
        rows = [dict(row, predicted=prediction) for row, prediction in zip(testing, predictions, strict=True)]
        scores = metrics(rows)
        report["variants"][name] = {
            "metrics": scores, "per_class_recall": per_class_recall(rows),
            "training_seconds": training_seconds,
            "mean_inference_ms": float(np.mean(latencies) * 1000),
            "balanced_recovery_vs_baseline": scores["balanced_accuracy"] - report["baseline"]["balanced_accuracy"],
            "meets_joint_pilot_acceptance": bool(
                scores["balanced_accuracy"] > report["baseline"]["balanced_accuracy"]
                and scores["false_negative_rate"] <= report["baseline"]["false_negative_rate"]
                and scores["false_positive_rate"] <= report["baseline"]["false_positive_rate"]
            ),
        }
        print(name, json.dumps(scores), flush=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "ablation_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    run_ablation_pilot()
