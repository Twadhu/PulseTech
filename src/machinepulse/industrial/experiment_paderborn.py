"""Paderborn operating-condition-disjoint real-bearing benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import scores
from .features import fused_features
from .paderborn import bearing_code_label, load_paderborn_windows
from .snn import train_supervised_snn


def _condition(window) -> str:
    return window.operating_condition


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=r"C:\Users\My PC\NeuroLab\datasets\Paderborn\extracted")
    parser.add_argument("--held-condition", default="N15_M07_F10")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-paderborn")
    args = parser.parse_args()

    windows = load_paderborn_windows(
        args.root, channel="vibration", window_samples=4096, stride_samples=4096
    )
    train = [window for window in windows if _condition(window) != args.held_condition]
    test = [window for window in windows if _condition(window) == args.held_condition]
    x_train = np.asarray([fused_features(window.signal) for window in train])
    x_test = np.asarray([fused_features(window.signal) for window in test])
    y_train = np.asarray([bearing_code_label(window.bearing_code) for window in train])
    y_test = np.asarray([bearing_code_label(window.bearing_code) for window in test])

    report = {
        "dataset": "Paderborn K001 healthy + KI01 real inner-race damage",
        "held_condition": args.held_condition,
        "train_condition_ids": sorted({_condition(window) for window in train}),
        "test_condition_ids": sorted({_condition(window) for window in test}),
        "train_windows": len(train),
        "test_windows": len(test),
        "seed": args.seed,
        "models": {},
    }
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, class_weight="balanced", random_state=args.seed, n_jobs=-1
        ),
    }
    for name, model in models.items():
        model.fit(x_train, y_train)
        report["models"][name] = scores(y_test, model.predict(x_test))

    snn_prediction, resources = train_supervised_snn(
        x_train, y_train, x_test, seed=args.seed, hidden_size=32, steps=8, epochs=10
    )
    report["models"]["supervised_snn"] = {
        **scores(y_test, snn_prediction),
        **resources,
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "paderborn_benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
