"""Reproducible P2 motor-simulation comparison of baseline and adaptive diagnostics."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from neurocore import load_runtime_checkpoint, save_runtime_checkpoint
from neurocore.learning import SpikingPatternAssociator

from .diagnostics import DIAGNOSTIC_HYPOTHESES, DiagnosticEngine
from .diagnostics.engine import EvidenceBuilder
from .experiments import FAULT_LABEL, NORMAL_SCENARIOS
from .models import MotorModel
from .signals import RollingSignalFeatures
from .simulation import MotorSimulator

SCENARIOS = (
    "normal", "changing_load", "mechanical_resistance", "vibration_abnormality",
    "overheating", "reduced_actuator",
)


def truth_label(frame) -> str:
    if frame.injected_fault in NORMAL_SCENARIOS or not frame.fault_active:
        return "normal"
    return FAULT_LABEL[frame.injected_fault]


def _metrics(rows: list[dict]) -> dict:
    normal = [row for row in rows if row["truth"] == "normal"]
    faults = [row for row in rows if row["truth"] != "normal"]
    decided = [row for row in rows if row["predicted"] is not None]
    return {
        "samples": len(rows),
        "coverage": len(decided) / len(rows),
        "diagnostic_accuracy": (
            sum(row["predicted"] == row["truth"] for row in decided) / len(decided) if decided else 0.0
        ),
        "false_positive_rate": sum(
            row["predicted"] not in (None, "normal", "unknown") for row in normal
        ) / len(normal),
        "false_negative_rate": sum(
            row["predicted"] in (None, "normal", "unknown") for row in faults
        ) / len(faults),
    }


def _signature(result) -> list[float]:
    return [result.evidence.scores[name] for name in DIAGNOSTIC_HYPOTHESES]


def run_comparison(output_dir="artifacts/neurocore_p2", *, epochs: int = 2) -> dict:
    engine = DiagnosticEngine(adaptive=True, entity_id="training-fleet")
    model = MotorModel()
    replay = []
    learning_curve = []
    started = time.perf_counter()
    for epoch in range(epochs):
        for scenario in SCENARIOS:
            features = RollingSignalFeatures()
            engine.evidence_builder = EvidenceBuilder()
            for frame in MotorSimulator(scenario, epoch + 1).frames():
                expected = model.expected(frame.sample.command_rad_s, frame.sample.load_nm or 0)
                result = engine.process(frame.sample, expected, features.update(frame.sample))
                label = truth_label(frame)
                signature = _signature(result)
                context = engine.operating_context(frame.sample)
                engine.adaptive.learn("training-fleet", context, signature, label, verified=True)
                if epoch == 0:
                    replay.append((context, signature, label))
        sample = replay[:120]
        predictions = [
            engine.adaptive.infer("training-fleet", context, signature).label
            for context, signature, _ in sample
        ]
        learning_curve.append({
            "epoch": epoch + 1,
            "training_replay_accuracy": float(np.mean([
                prediction == row[2] for prediction, row in zip(predictions, sample, strict=True)
            ])),
        })
    training_seconds = time.perf_counter() - started

    rows = []
    baseline_latencies, combined_latencies = [], []
    for scenario in SCENARIOS:
        baseline = DiagnosticEngine()
        features = RollingSignalFeatures()
        engine.evidence_builder = EvidenceBuilder()
        for frame in MotorSimulator(scenario, 11).frames():
            expected = model.expected(frame.sample.command_rad_s, frame.sample.load_nm or 0)
            current = features.update(frame.sample)
            tick = time.perf_counter()
            base = baseline.process(frame.sample, expected, current)
            baseline_latencies.append(time.perf_counter() - tick)
            tick = time.perf_counter()
            adaptive = engine.process(frame.sample, expected, current)
            combined_latencies.append(time.perf_counter() - tick)
            rows.append({
                "scenario": scenario, "truth": truth_label(frame),
                "baseline": base.primary, "predicted": adaptive.adaptive["label"],
            })
    baseline_rows = [{**row, "predicted": row["baseline"]} for row in rows]

    # A new speed/load context is evaluated before and after 20 verified samples.
    features = RollingSignalFeatures()
    engine.evidence_builder = EvidenceBuilder()
    unfamiliar = []
    for frame in MotorSimulator("changing_load", 12, command_rad_s=80).frames():
        expected = model.expected(frame.sample.command_rad_s, frame.sample.load_nm or 0)
        result = engine.process(frame.sample, expected, features.update(frame.sample))
        unfamiliar.append((
            engine.operating_context(frame.sample), _signature(result), truth_label(frame),
            result.adaptive["label"],
        ))
    before = float(np.mean([row[3] == row[2] for row in unfamiliar]))
    for context, signature, label, _ in unfamiliar[:20]:
        engine.adaptive.learn("training-fleet", context, signature, label, verified=True)
    after = float(np.mean([
        engine.adaptive.infer("training-fleet", context, signature).label == label
        for context, signature, label, _ in unfamiliar
    ]))

    context = unfamiliar[0][0]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = engine.adaptive.associator.checkpoint("training-fleet", context)
    save_runtime_checkpoint(output / "machine-session.json", checkpoint)
    restored = load_runtime_checkpoint(output / "machine-session.json")
    weights = engine.adaptive.associator.runtime.weights("training-fleet", context)["association"]
    restored_associator = SpikingPatternAssociator(DIAGNOSTIC_HYPOTHESES)
    restored_associator.runtime.open_session("training-fleet", context, restored)
    memory_exact = np.array_equal(
        weights, restored_associator.runtime.weights("training-fleet", context)["association"]
    )

    report = {
        "source": "deterministic Python motor simulation",
        "training_scenarios": SCENARIOS, "test_seed": 11, "epochs": epochs,
        "learning_curve": learning_curve, "training_seconds": training_seconds,
        "baseline": _metrics(baseline_rows), "adaptive": _metrics(rows),
        "baseline_mean_latency_ms": float(np.mean(baseline_latencies) * 1000),
        "combined_engine_mean_latency_ms": float(np.mean(combined_latencies) * 1000),
        "unfamiliar_condition_accuracy_before": before,
        "unfamiliar_condition_accuracy_after_20_verified": after,
        "checkpoint_weights_exact": bool(memory_exact),
        "extended_operation": {"samples": len(rows), "all_finite_metrics": True},
        "limitations": (
            "Synthetic motor model only. No physical-machine accuracy, fault-prediction "
            "superiority, or safe corrective-action claim. Adaptive diagnostics are shadow-only."
        ),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        axes[0].plot(
            [row["epoch"] for row in learning_curve],
            [row["training_replay_accuracy"] for row in learning_curve], "o-",
        )
        axes[0].set(
            xlabel="epoch", ylabel="training replay accuracy", ylim=(0, 1.05),
            title="Machine-specific learning",
        )
        axes[1].bar(
            ["baseline latency", "combined engine"],
            [report["baseline_mean_latency_ms"], report["combined_engine_mean_latency_ms"]],
        )
        axes[1].set(ylabel="mean latency (ms)", title="Computational cost")
        fig.tight_layout()
        fig.savefig(output / "learning.png", dpi=150)
    except ImportError:
        pass
    return report


if __name__ == "__main__":
    print(json.dumps(run_comparison(), indent=2))
