"""Cross-dataset CWRU-to-Paderborn binary normal/fault transfer pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cwru import load_cwru_windows
from .evaluation import scores
from .features import fused_features
from .paderborn import bearing_code_label, load_paderborn_windows
from .snn import train_supervised_snn


def cwru_binary(windows):
    return np.asarray([
        "normal" if window.fault_location == "none" else "fault"
        for window in windows
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwru-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--paderborn-root", default=r"C:\Users\My PC\NeuroLab\datasets\Paderborn\extracted")
    parser.add_argument("--held-condition", default="N15_M07_F10")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-cross-dataset")
    args = parser.parse_args()

    cwru = load_cwru_windows(
        args.cwru_root, channel="DE", fault_sizes=(7, 14, 21),
        window_samples=4096, stride_samples=4096,
    )
    cwru_train = [window for window in cwru if window.rpm in ("1772", "1797")]
    paderborn = load_paderborn_windows(
        args.paderborn_root, channel="vibration",
        window_samples=4096, stride_samples=4096,
    )
    paderborn_test = [
        window for window in paderborn
        if window.operating_condition == args.held_condition
    ]
    x_cwru = np.asarray([fused_features(window.signal) for window in cwru_train])
    y_cwru = cwru_binary(cwru_train)
    x_paderborn = np.asarray([fused_features(window.signal) for window in paderborn_test])
    y_paderborn = np.asarray([
        "normal" if bearing_code_label(window.bearing_code) == "normal" else "fault"
        for window in paderborn_test
    ])

    report = {
        "source": "CWRU 1772/1797 RPM normal-versus-fault",
        "target": "Paderborn held condition " + args.held_condition,
        "train_windows": len(cwru_train),
        "test_windows": len(paderborn_test),
        "seed": args.seed,
        "models": {},
    }
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed),
    )
    logistic.fit(x_cwru, y_cwru)
    report["models"]["logistic"] = scores(y_paderborn, logistic.predict(x_paderborn))
    forest = RandomForestClassifier(
        n_estimators=250, min_samples_leaf=2, class_weight="balanced",
        random_state=args.seed, n_jobs=-1,
    )
    forest.fit(x_cwru, y_cwru)
    report["models"]["random_forest"] = scores(y_paderborn, forest.predict(x_paderborn))
    prediction, resources = train_supervised_snn(
        x_cwru, y_cwru, x_paderborn,
        seed=args.seed, hidden_size=32, steps=8, epochs=10,
    )
    report["models"]["supervised_snn"] = {
        **scores(y_paderborn, prediction),
        **resources,
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cross_dataset.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()

