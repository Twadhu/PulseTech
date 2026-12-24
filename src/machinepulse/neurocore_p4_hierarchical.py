"""Pilot separate normality and fault-type local learning circuits."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .diagnostics import DIAGNOSTIC_HYPOTHESES
from .neurocore_p3_experiments import metrics
from .neurocore_p4_ablation import cached_dataset, per_class_recall
from .neurocore_p4_local_error import encoded_history

FAULTS = tuple(label for label in DIAGNOSTIC_HYPOTHESES if label not in ("normal", "unknown"))


def run_hierarchical_pilot(output_dir="reports/neurocore-p4"):
    training, testing = cached_dataset(1), cached_dataset(11)
    normal_count = sum(row["truth"] == "normal" for row in training)
    fault_count = len(training) - normal_count
    report = {"rule": "hierarchical local-error normality and fault-type circuits", "variants": {}}
    for history_length in (1, 4):
        for signed in (False, True):
            normal_weights = defaultdict(lambda: np.zeros((2, 84)))
            fault_weights = defaultdict(lambda: np.zeros((len(FAULTS), 84)))
            histories = defaultdict(lambda length=history_length: deque(maxlen=length))
            def vector(row, histories=histories, signed=signed):
                histories[row["context"]].append(row["signature"])
                return encoded_history(histories[row["context"]], signed)
            for _ in range(2):
                for row in training:
                    x = vector(row)
                    target = int(row["truth"] != "normal")
                    prediction = int((normal_weights[row["context"]] @ x).argmax())
                    if prediction != target:
                        error = np.zeros(2)
                        error[target], error[prediction] = 1.0, -1.0
                        count = fault_count if target else normal_count
                        gain = len(training) / (2 * count)
                        normal_weights[row["context"]] += 0.02 * gain * np.outer(error, x)
                    if target:
                        target_index = FAULTS.index(row["truth"])
                        scores = fault_weights[row["context"]] @ x
                        predicted_index = int(scores.argmax())
                        if predicted_index != target_index:
                            error = np.zeros(len(FAULTS))
                            error[target_index], error[predicted_index] = 1.0, -1.0
                            fault_weights[row["context"]] += 0.02 * np.outer(error, x)
            histories.clear()
            rows = []
            for row in testing:
                x = vector(row)
                is_fault = int((normal_weights[row["context"]] @ x).argmax())
                if is_fault:
                    prediction = FAULTS[int((fault_weights[row["context"]] @ x).argmax())]
                else:
                    prediction = "normal"
                rows.append(dict(row, predicted=prediction))
            name = f"history-{history_length}-signed-{int(signed)}"
            scores = metrics(rows)
            report["variants"][name] = {
                "metrics": scores, "per_class_recall": per_class_recall(rows),
                "baseline_first_fusion": metrics([dict(row, predicted=row["baseline"] or row["predicted"]) for row in rows]),
            }
            print(name, json.dumps(scores), flush=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "hierarchical_local_error_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    run_hierarchical_pilot()
