"""Held-out multi-seed comparison of P2 and temporal reward-modulated P3 diagnostics."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from neurocore import load_runtime_checkpoint, save_runtime_checkpoint
from neurocore.learning import TemporalPatternAssociator

from .diagnostics import DIAGNOSTIC_HYPOTHESES, DiagnosticEngine
from .experiments import FAULT_LABEL, NORMAL_SCENARIOS
from .models import MotorModel
from .neurocore_adapter import MachinePulseNeuroCoreAdapter
from .signals import RollingSignalFeatures
from .simulation import MotorSimulator

SCENARIOS = (
    "normal", "changing_load", "mechanical_resistance", "vibration_abnormality",
    "overheating", "reduced_actuator",
)


def truth_label(frame):
    if frame.injected_fault in NORMAL_SCENARIOS or not frame.fault_active:
        return "normal"
    return FAULT_LABEL[frame.injected_fault]


def dataset(simulation_seed, *, command_rad_s=None):
    rows = []
    model = MotorModel()
    for scenario in SCENARIOS:
        engine = DiagnosticEngine()
        features = RollingSignalFeatures()
        kwargs = {} if command_rad_s is None else {"command_rad_s": command_rad_s}
        for frame in MotorSimulator(scenario, simulation_seed, **kwargs).frames():
            expected = model.expected(frame.sample.command_rad_s, frame.sample.load_nm or 0)
            started = time.perf_counter()
            result = engine.process(frame.sample, expected, features.update(frame.sample))
            latency = time.perf_counter() - started
            rows.append({
                "context": engine.operating_context(frame.sample),
                "signature": [result.evidence.scores[name] for name in DIAGNOSTIC_HYPOTHESES],
                "truth": truth_label(frame), "baseline": result.primary,
                "baseline_latency": latency, "scenario": scenario,
            })
    return rows


def metrics(rows, key="predicted"):
    normal = [row for row in rows if row["truth"] == "normal"]
    faults = [row for row in rows if row["truth"] != "normal"]
    decided = [row for row in rows if row[key] is not None]
    labels = ("normal",) + tuple(sorted({row["truth"] for row in rows if row["truth"] != "normal"}))
    recalls = [
        float(np.mean([row[key] == label for row in rows if row["truth"] == label]))
        for label in labels
    ]
    return {
        "samples": len(rows), "coverage": len(decided) / len(rows),
        "diagnostic_accuracy": sum(row[key] == row["truth"] for row in decided) / len(decided) if decided else 0.0,
        "balanced_accuracy": float(np.mean(recalls)),
        "false_positive_rate": sum(row[key] not in (None, "normal", "unknown") for row in normal) / len(normal),
        "false_negative_rate": sum(row[key] in (None, "normal", "unknown") for row in faults) / len(faults),
    }


def make_adapter(architecture, seed):
    return MachinePulseNeuroCoreAdapter(DIAGNOSTIC_HYPOTHESES, seed=seed, architecture=architecture)


def infer(adapter, rows):
    predictions, latencies = [], []
    for row in rows:
        started = time.perf_counter()
        result = adapter.infer("evaluation-fleet", row["context"], row["signature"])
        latencies.append(time.perf_counter() - started)
        predictions.append(result.label)
    return predictions, latencies


def run_p3_comparison(output_dir="reports/neurocore-p3", *, seeds=(0, 1, 2), epochs=2):
    runs = []
    final_adapters = {}
    for seed in seeds:
        training = dataset(seed + 1)
        testing = dataset(11 + seed)
        run = {"seed": seed, "baseline": metrics(testing, "baseline")}
        for architecture in ("p2", "p3"):
            adapter = make_adapter(architecture, seed)
            curve = []
            started = time.perf_counter()
            for epoch in range(epochs):
                for row in training:
                    adapter.learn(
                        "evaluation-fleet", row["context"], row["signature"], row["truth"], verified=True,
                    )
                replay = training[:120]
                predicted, _ = infer(adapter, replay)
                curve.append({
                    "epoch": epoch + 1,
                    "training_replay_accuracy": float(np.mean([
                        prediction == row["truth"] for prediction, row in zip(predicted, replay, strict=True)
                    ])),
                })
            training_seconds = time.perf_counter() - started
            predicted, latencies = infer(adapter, testing)
            rows = [{**row, "predicted": prediction} for row, prediction in zip(testing, predicted, strict=True)]
            unfamiliar = dataset(100 + seed, command_rad_s=80)
            before_predictions = []
            for index, row in enumerate(unfamiliar):
                before_predictions.append(
                    adapter.infer("evaluation-fleet", row["context"], row["signature"]).label
                )
                if index < 20:
                    adapter.verify_maintenance(
                        "evaluation-fleet", row["context"], row["truth"], verified=True,
                    )
            after_predictions, _ = infer(adapter, unfamiliar)
            before = [dict(row, predicted=value) for row, value in zip(unfamiliar, before_predictions, strict=True)]
            after = [dict(row, predicted=value) for row, value in zip(unfamiliar, after_predictions, strict=True)]
            run[architecture] = {
                "metrics": metrics(rows), "learning_curve": curve,
                "training_seconds": training_seconds,
                "mean_inference_ms": float(np.mean(latencies) * 1000),
                "p95_inference_ms": float(np.percentile(latencies, 95) * 1000),
                "unfamiliar_balanced_accuracy_before": metrics(before)["balanced_accuracy"],
                "unfamiliar_balanced_accuracy_after_20_verified": metrics(after)["balanced_accuracy"],
                "unfamiliar_false_negative_before": metrics(before)["false_negative_rate"],
                "unfamiliar_false_negative_after_20_verified": metrics(after)["false_negative_rate"],
            }
            final_adapters[architecture] = adapter
        runs.append(run)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    adapter = final_adapters["p3"]
    checkpoint = adapter.associator.checkpoint("evaluation-fleet", "load-0")
    save_runtime_checkpoint(output / "machine-temporal-session.json", checkpoint)
    restored = TemporalPatternAssociator(DIAGNOSTIC_HYPOTHESES)
    restored.restore(load_runtime_checkpoint(output / "machine-temporal-session.json"))
    weights_exact = all(
        np.array_equal(adapter.associator.runtime.weights("evaluation-fleet", "load-0")[name], restored.runtime.weights("evaluation-fleet", "load-0")[name])
        for name in adapter.associator.runtime.weights("evaluation-fleet", "load-0")
    )
    summary = {}
    for architecture in ("p2", "p3"):
        selected = [run[architecture] for run in runs]
        summary[architecture] = {
            key: {"mean": float(np.mean([run["metrics"][key] for run in selected])), "std": float(np.std([run["metrics"][key] for run in selected]))}
            for key in ("balanced_accuracy", "diagnostic_accuracy", "coverage", "false_positive_rate", "false_negative_rate")
        }
        for key in ("mean_inference_ms", "training_seconds", "unfamiliar_balanced_accuracy_before", "unfamiliar_balanced_accuracy_after_20_verified"):
            summary[architecture][key] = float(np.mean([run[key] for run in selected]))
    baseline_summary = {
        key: float(np.mean([run["baseline"][key] for run in runs]))
        for key in ("balanced_accuracy", "diagnostic_accuracy", "coverage", "false_positive_rate", "false_negative_rate")
    }
    report = {
        "source": "deterministic synthetic MotorSimulator; no physical-machine validation",
        "seeds": list(seeds), "test_seeds": [11 + seed for seed in seeds], "epochs": epochs,
        "baseline": baseline_summary, "summary": summary, "runs": runs,
        "checkpoint_weights_exact": weights_exact,
        "mechanisms": {
            "p2": "isolated class-score vector, immediate pair-STDP",
            "p3": "four-sample entity/load history, centered signed temporal evidence, recurrent competition, error-gated reward-STDP",
        },
        "limitations": (
            "Synthetic data only. Neural outputs remain shadow diagnostics and cannot authorize compensation. "
            "Unfamiliar-condition scores include abstention and changing_load normal transitions. "
            "Application temporal deques are process-local; the NeuroCore checkpoint includes neural and EMA state, not those deques."
        ),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = ("balanced_accuracy", "coverage", "false_positive_rate", "false_negative_rate")
    x = np.arange(len(names))
    axes[0].bar(x - 0.25, [baseline_summary[name] for name in names], 0.25, label="baseline")
    axes[0].bar(x, [summary["p2"][name]["mean"] for name in names], 0.25, label="P2")
    axes[0].bar(x + 0.25, [summary["p3"][name]["mean"] for name in names], 0.25, label="P3")
    axes[0].set_xticks(x, ("balanced acc.", "coverage", "false alarm", "missed fault"), rotation=15)
    axes[0].legend()
    for architecture in ("p2", "p3"):
        curve = runs[0][architecture]["learning_curve"]
        axes[1].plot([row["epoch"] for row in curve], [row["training_replay_accuracy"] for row in curve], "o-", label=architecture)
    axes[1].set(xlabel="epoch", ylabel="training replay accuracy", ylim=(0, 1.05), title=f"Learning curves (seed {seeds[0]})")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    return report


if __name__ == "__main__":
    print(json.dumps(run_p3_comparison(), indent=2))
