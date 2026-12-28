"""CWRU unseen-fault-size, reversed-load, recording-level, ablation benchmark."""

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
from .features import (
    envelope_features,
    fft_features,
    fused_features,
    time_features,
    wavelet_features,
)
from .snn import train_supervised_ann, train_supervised_snn


def label_windows(windows):
    return np.asarray([
        "normal" if window.fault_location == "none" else {
            "inner": "inner_race",
            "ball": "ball",
            "outer": "outer_race",
        }[window.fault_location]
        for window in windows
    ])


def transform(name):
    return {
        "time": time_features,
        "fft": fft_features,
        "envelope": envelope_features,
        "wavelet": wavelet_features,
        "fused": fused_features,
    }[name]


def recording_split(windows, seed):
    ids = sorted({window.recording for window in windows})
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    held = set(ids[::2])
    return (
        [window for window in windows if window.recording not in held],
        [window for window in windows if window.recording in held],
    )


def evaluate_split(windows, train, test, representation, seed):
    function = transform(representation)
    x_train = np.asarray([function(window.signal) for window in train])
    x_test = np.asarray([function(window.signal) for window in test])
    y_train = label_windows(train)
    y_test = label_windows(test)
    report = {"representation": representation, "train_windows": len(train),
              "test_windows": len(test), "seed": seed, "models": {}}
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
    )
    logistic.fit(x_train, y_train)
    report["models"]["logistic"] = scores(y_test, logistic.predict(x_test))

    ann_prediction, ann_resources = train_supervised_ann(
        x_train, y_train, x_test, seed=seed, hidden_size=64, epochs=10
    )
    report["models"]["equivalent_ann"] = {
        **scores(y_test, ann_prediction),
        **ann_resources,
    }
    snn_prediction, snn_resources = train_supervised_snn(
        x_train, y_train, x_test, seed=seed, hidden_size=64, steps=8, epochs=10
    )
    report["models"]["snn"] = {
        **scores(y_test, snn_prediction),
        **snn_resources,
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-cwru-generalization")
    args = parser.parse_args()

    windows = load_cwru_windows(
        args.data_root, channel="DE", fault_sizes=(7, 14, 21),
        window_samples=4096, stride_samples=4096,
    )
    report = {"seed": args.seed, "splits": {}}

    forward = [window for window in windows if window.rpm in ("1772", "1797")]
    reverse_test = [window for window in windows if window.rpm in ("1730", "1750")]
    forward_test = [window for window in windows if window.rpm in ("1730", "1750")]
    reverse_train = [window for window in windows if window.rpm in ("1730", "1750")]
    reverse_test = [window for window in windows if window.rpm in ("1772", "1797")]
    report["splits"]["load_forward"] = evaluate_split(
        windows, forward, forward_test, "fused", args.seed
    )
    report["splits"]["load_reverse"] = evaluate_split(
        windows, reverse_train, reverse_test, "fused", args.seed
    )

    train_unseen = [window for window in windows if window.fault_size_mil in (7, 14, None)]
    test_unseen = [window for window in windows if window.fault_size_mil in (21, None)]
    report["splits"]["unseen_21_mil"] = evaluate_split(
        windows, train_unseen, test_unseen, "fused", args.seed
    )

    train_recording, test_recording = recording_split(windows, args.seed)
    report["splits"]["recording_level"] = evaluate_split(
        windows, train_recording, test_recording, "fused", args.seed
    )

    ablations = {}
    train = [window for window in windows if window.rpm in ("1772", "1797")]
    test = [window for window in windows if window.rpm in ("1730", "1750")]
    for representation in ("time", "fft", "envelope", "wavelet", "fused"):
        ablations[representation] = evaluate_split(
            windows, train, test, representation, args.seed
        )
    report["feature_ablation"] = ablations

    population_scaling = {}
    x_population_train = np.asarray([fused_features(window.signal) for window in train])
    y_population_train = label_windows(train)
    x_population_test = np.asarray([fused_features(window.signal) for window in test])
    y_population_test = label_windows(test)
    for hidden_size in (64, 32, 16, 8):
        snn_prediction, resources = train_supervised_snn(
            x_population_train,
            y_population_train,
            x_population_test,
            seed=args.seed,
            hidden_size=hidden_size,
            steps=8,
            epochs=10,
        )
        population_scaling[str(hidden_size)] = {
            **scores(y_population_test, snn_prediction),
            **resources,
        }
    report["population_scaling"] = population_scaling

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cwr_generalization.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
