"""Evaluate established Nengo PES learning on identical cached motor signatures."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .diagnostics import DIAGNOSTIC_HYPOTHESES
from .neurocore_p3_experiments import metrics
from .neurocore_p4_ablation import cached_dataset, per_class_recall

LABELS = tuple(label for label in DIAGNOSTIC_HYPOTHESES if label != "unknown")


def run_nengo_pes_pilot(output_dir="reports/neurocore-p4", *, step_seconds=0.01):
    import nengo

    training, testing = cached_dataset(1), cached_dataset(11)
    enabled = [0.0]
    teacher = np.zeros(len(LABELS))
    current = [np.zeros(7)]
    with nengo.Network(seed=7) as model:
        stimulus = nengo.Node(lambda t: current[0])
        target = nengo.Node(lambda t: teacher)
        gate = nengo.Node(lambda t, x: x * enabled[0], size_in=len(LABELS))
        neurons = nengo.Ensemble(150, dimensions=7, neuron_type=nengo.LIF())
        output = nengo.Node(size_in=len(LABELS))
        connection = nengo.Connection(
            neurons, output, function=lambda x: np.zeros(len(LABELS)),
            learning_rule_type=nengo.PES(learning_rate=1e-3),
        )
        nengo.Connection(stimulus, neurons, synapse=None)
        nengo.Connection(target, gate, synapse=None)
        nengo.Connection(output, gate, transform=-1, synapse=None)
        nengo.Connection(gate, connection.learning_rule, synapse=None)
        probe = nengo.Probe(output, synapse=0.005)
    rows = []
    started = time.perf_counter()
    with nengo.Simulator(model, dt=0.001, progress_bar=False) as simulator:
        for _ in range(2):
            for row in training:
                current[0] = np.asarray(row["signature"])
                teacher[:] = 0
                teacher[LABELS.index(row["truth"])] = 1
                enabled[0] = 1.0
                simulator.run(step_seconds, progress_bar=False)
        enabled[0] = 0.0
        teacher[:] = 0
        for row in testing:
            current[0] = np.asarray(row["signature"])
            simulator.run(step_seconds, progress_bar=False)
            prediction = LABELS[int(simulator.data[probe][-1].argmax())]
            rows.append(dict(row, predicted=prediction))
    report = {
        "component": "Nengo 4.1 PES with 150 LIF neurons",
        "training_seconds_including_inference": time.perf_counter() - started,
        "metrics": metrics(rows), "per_class_recall": per_class_recall(rows),
        "baseline_first_fusion": metrics([dict(row, predicted=row["baseline"] or row["predicted"]) for row in rows]),
        "scope": "one training/test seed; raw signatures without temporal history",
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "nengo_pes_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_nengo_pes_pilot()
