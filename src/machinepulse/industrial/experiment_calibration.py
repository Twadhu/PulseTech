"""Uncertainty calibration and bootstrap confidence intervals for CWRU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cwru import load_cwru_windows
from .evaluation import scores
from .experiment_generalization import label_windows
from .features import fused_features


def bootstrap_balanced(y_true, y_pred, seed, repeats=500):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        indices = rng.integers(0, len(y_true), len(y_true))
        values.append(scores(y_true[indices], y_pred[indices])["balanced_accuracy"])
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 7, 42])
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-calibration")
    args = parser.parse_args()

    windows = load_cwru_windows(
        args.data_root, channel="DE", fault_sizes=(7, 14, 21),
        window_samples=4096, stride_samples=4096,
    )
    train = [window for window in windows if window.rpm in ("1772", "1797")]
    test = [window for window in windows if window.rpm in ("1730", "1750")]
    x_train = np.asarray([fused_features(window.signal) for window in train])
    x_test = np.asarray([fused_features(window.signal) for window in test])
    y_train = label_windows(train)
    y_test = label_windows(test)

    results = []
    for seed in args.seeds:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        )
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)
        prediction = model.classes_[probabilities.argmax(axis=1)]
        confidence = probabilities.max(axis=1)
        correct = prediction == y_test
        bins = np.linspace(0.0, 1.0, 11)
        bin_ids = np.digitize(confidence, bins) - 1
        ece = 0.0
        reliability = []
        for index in range(10):
            mask = bin_ids == index
            if not np.any(mask):
                continue
            accuracy = float(correct[mask].mean())
            mean_confidence = float(confidence[mask].mean())
            ece += mask.mean() * abs(accuracy - mean_confidence)
            reliability.append({
                "bin": index,
                "count": int(mask.sum()),
                "accuracy": accuracy,
                "mean_confidence": mean_confidence,
            })
        low, high = bootstrap_balanced(y_test, prediction, seed)
        results.append({
            "seed": seed,
            "metrics": scores(y_test, prediction),
            "ece": float(ece),
            "bootstrap_95_low": low,
            "bootstrap_95_high": high,
            "reliability": reliability,
        })

    report = {"dataset": "CWRU load-forward fused logistic calibration", "seeds": results}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "calibration.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
