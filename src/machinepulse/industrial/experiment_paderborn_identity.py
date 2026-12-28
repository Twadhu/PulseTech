"""Leave-one-Paderborn-bearing-out binary generalization experiment."""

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
from .features import fused_features, time_features
from .paderborn import bearing_code_label, load_paderborn_windows
from .snn import train_supervised_snn


def binary_label(code: str) -> str:
    return "normal" if bearing_code_label(code) == "normal" else "fault"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=r"C:\Users\My PC\NeuroLab\datasets\Paderborn\extracted")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--representation", choices=("time", "fused"), default="time")
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-paderborn-identity")
    args = parser.parse_args()

    windows = load_paderborn_windows(
        args.root, channel="vibration",
        window_samples=4096, stride_samples=8192,
    )
    identities = sorted({window.bearing_code for window in windows})
    transform = time_features if args.representation == "time" else fused_features
    report = {
        "dataset": "Paderborn leave-one-bearing-out binary normal/fault",
        "representation": args.representation,
        "seed": args.seed,
        "identities": identities,
        "folds": {},
    }

    for held in identities:
        train = [window for window in windows if window.bearing_code != held]
        test = [
            window for window in windows
            if window.bearing_code == held or window.bearing_code == "K001"
        ]
        x_train = np.asarray([transform(window.signal) for window in train])
        x_test = np.asarray([transform(window.signal) for window in test])
        y_train = np.asarray([binary_label(window.bearing_code) for window in train])
        y_test = np.asarray([binary_label(window.bearing_code) for window in test])
        if len(set(y_train.tolist())) < 2:
            report["folds"][held] = {
                "held_bearing": held,
                "held_damage_class": bearing_code_label(held),
                "train_windows": len(train),
                "test_windows": len(test),
                "status": "not_trainable_binary_fold",
                "models": {},
            }
            continue
        fold = {
            "held_bearing": held,
            "held_damage_class": bearing_code_label(held),
            "train_windows": len(train),
            "test_windows": len(test),
            "models": {},
        }
        logistic = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed),
        )
        logistic.fit(x_train, y_train)
        fold["models"]["logistic"] = scores(y_test, logistic.predict(x_test))
        forest = RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, class_weight="balanced",
            random_state=args.seed, n_jobs=-1,
        )
        forest.fit(x_train, y_train)
        fold["models"]["random_forest"] = scores(y_test, forest.predict(x_test))
        snn_prediction, resources = train_supervised_snn(
            x_train, y_train, x_test, seed=args.seed,
            hidden_size=32, steps=8, epochs=10,
        )
        fold["models"]["supervised_snn"] = {
            **scores(y_test, snn_prediction),
            **resources,
        }
        report["folds"][held] = fold
        print(json.dumps({"held": held, "fold": fold}, indent=2), flush=True)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"leave_one_bearing_{args.representation}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    main()
