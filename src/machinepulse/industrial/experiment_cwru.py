"""Lightweight CWRU benchmark for conventional, reservoir, anomaly, and supervised-SNN models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .cwru import load_cwru_windows, load_disjoint_split
from .evaluation import scores
from .features import fused_features, time_features
from .snn import predict_reservoir, train_supervised_snn


def labels_from_windows(windows):
    return np.asarray(["normal" if window.fault_location == "none" else {
        "inner": "inner_race",
        "ball": "ball",
        "outer": "outer_race",
    }[window.fault_location] for window in windows])


def evaluate(seed: int, root: Path, representation: str = "fused", train_rpm=("1797", "1772")):
    windows = load_cwru_windows(root, window_samples=4096, stride_samples=2048)
    train_windows, test_windows = load_disjoint_split(windows, train_rpm=train_rpm)
    if representation == "time":
        transform = time_features
    else:
        transform = fused_features
    x_train = np.asarray([transform(window.signal) for window in train_windows])
    x_test = np.asarray([transform(window.signal) for window in test_windows])
    y_train = labels_from_windows(train_windows)
    y_test = labels_from_windows(test_windows)

    models = {
        "nearest_centroid": make_pipeline(StandardScaler(), NearestCentroid()),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        ),
        "linear_svm": make_pipeline(
            StandardScaler(), SVC(kernel="linear", class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
    }
    report = {"seed": seed, "representation": representation,
              "train_windows": len(train_windows), "test_windows": len(test_windows),
              "train_rpm": sorted(train_rpm),
              "test_rpm": sorted({window.rpm for window in test_windows}),
              "models": {}, "resources": {}}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        latency = (time.perf_counter() - started) * 1000 / len(x_test)
        result = scores(y_test, prediction)
        result["mean_inference_ms_per_window"] = float(latency)
        report["models"][name] = result

    reservoir_prediction = predict_reservoir(x_train, y_train, x_test, seed=seed)
    report["models"]["spiking_reservoir"] = {
        **scores(y_test, reservoir_prediction),
        "reservoir_size": 256,
        "estimated_reservoir_synapses": int(x_train.shape[1] * 256),
    }

    snn_prediction, snn_resources = train_supervised_snn(
        x_train, y_train, x_test, seed=seed, hidden_size=64, steps=8, epochs=10
    )
    report["models"]["supervised_snn"] = {
        **scores(y_test, snn_prediction),
        **snn_resources,
    }

    normal_train = x_train[y_train == "normal"]
    anomaly = IsolationForest(n_estimators=250, contamination="auto", random_state=seed, n_jobs=-1)
    anomaly.fit(normal_train)
    anomaly_prediction = np.asarray([
        "normal" if value == 1 else "fault"
        for value in anomaly.predict(x_test)
    ])
    binary_truth = np.asarray(["normal" if value == "normal" else "fault" for value in y_test])
    report["models"]["normal_behavior_isolation_forest"] = scores(binary_truth, anomaly_prediction)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-cwru")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 7, 42])
    parser.add_argument("--representations", nargs="+", choices=("time", "fused"), default=["time", "fused"])
    args = parser.parse_args()

    reports = []
    for representation in args.representations:
        for seed in args.seeds:
            report = evaluate(seed, Path(args.data_root), representation)
            reports.append(report)
            print(json.dumps({
                "seed": seed,
                "representation": representation,
                "nearest_centroid": report["models"]["nearest_centroid"]["balanced_accuracy"],
                "logistic": report["models"]["logistic_regression"]["balanced_accuracy"],
                "spiking_reservoir": report["models"]["spiking_reservoir"]["balanced_accuracy"],
                "supervised_snn": report["models"]["supervised_snn"]["balanced_accuracy"],
            }), flush=True)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cwru_benchmark.json").write_text(
        json.dumps(reports, indent=2) + "\n", encoding="utf-8"
    )
    return reports


if __name__ == "__main__":
    main()
