"""Fast feasibility pilots for Nengo-PES-inspired local error-modulated association."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .diagnostics import DIAGNOSTIC_HYPOTHESES
from .neurocore_p3_experiments import metrics
from .neurocore_p4_ablation import cached_dataset, per_class_recall


def encoded_history(history, signed):
    windows = np.asarray(history)
    ema = windows[0].copy()
    encoded = []
    for current in windows:
        delta = current - ema
        ema = 0.35 * current + 0.65 * ema
        if signed:
            encoded.extend((current - current.mean(), ema - ema.mean(), delta))
        else:
            encoded.extend((current, ema, delta))
    # Fixed four-window representation; absent past windows are zero.
    vector = np.concatenate(encoded)
    width = len(windows[0]) * 3 * 4
    return np.pad(vector, (0, width - len(vector)))


def run_local_error_pilot(output_dir="reports/neurocore-p4"):
    training, testing = cached_dataset(1), cached_dataset(11)
    counts = {label: sum(row["truth"] == label for row in training) for label in DIAGNOSTIC_HYPOTHESES}
    report = {"rule": "online local error-modulated Hebbian association feasibility pilot", "variants": {}}
    for history_length in (1, 4):
        for signed in (False, True):
            for balanced in (False, True):
                name = f"history-{history_length}-signed-{int(signed)}-balanced-{int(balanced)}"
                weights = defaultdict(lambda: np.zeros((len(DIAGNOSTIC_HYPOTHESES), 7 * 3 * 4)))
                histories = defaultdict(lambda length=history_length: deque(maxlen=length))
                def vector(row, histories=histories, signed=signed):
                    histories[row["context"]].append(row["signature"])
                    return encoded_history(histories[row["context"]], signed)
                for _ in range(2):
                    for row in training:
                        x = vector(row)
                        target = DIAGNOSTIC_HYPOTHESES.index(row["truth"])
                        scores = weights[row["context"]] @ x
                        predicted = int(scores.argmax())
                        if predicted != target:
                            error = np.zeros(len(DIAGNOSTIC_HYPOTHESES))
                            error[target], error[predicted] = 1.0, -1.0
                            gain = len(training) / (len(counts) * counts[row["truth"]]) if balanced else 1.0
                            weights[row["context"]] += 0.02 * gain * np.outer(error, x)
                            np.clip(weights[row["context"]], -2, 2, out=weights[row["context"]])
                histories.clear()
                rows = []
                for row in testing:
                    x = vector(row)
                    prediction = int((weights[row["context"]] @ x).argmax())
                    rows.append(dict(row, predicted=DIAGNOSTIC_HYPOTHESES[prediction]))
                scores = metrics(rows)
                report["variants"][name] = {"metrics": scores, "per_class_recall": per_class_recall(rows)}
                print(name, json.dumps(scores), flush=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "local_error_pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    run_local_error_pilot()
