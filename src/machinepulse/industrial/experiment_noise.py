"""CWRU additive-noise and sensor-shift robustness benchmark."""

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
from .snn import train_supervised_snn


def perturb(signal, rng, noise_std, amplitude_gain):
    rms = max(float(np.sqrt(np.mean(signal**2))), 1e-12)
    noisy = signal * amplitude_gain + rng.normal(0, noise_std * rms, signal.shape)
    return noisy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-noise")
    args = parser.parse_args()
    windows = load_cwru_windows(
        args.data_root, channel="DE", fault_sizes=(7, 14, 21),
        window_samples=4096, stride_samples=4096,
    )
    train_windows = [window for window in windows if window.rpm in ("1772", "1797")]
    test_windows = [window for window in windows if window.rpm in ("1730", "1750")]
    x_train = np.asarray([fused_features(window.signal) for window in train_windows])
    y_train = label_windows(train_windows)
    y_test = label_windows(test_windows)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed),
    )
    model.fit(x_train, y_train)
    report = {"dataset": "CWRU clean-trained load-forward robustness", "seed": args.seed, "variants": {}}
    for name, noise_std, gain in (
        ("clean", 0.0, 1.0),
        ("noise_20db_proxy", 0.1, 1.0),
        ("noise_10db_proxy", 0.316, 1.0),
        ("sensor_gain_0.8", 0.0, 0.8),
        ("sensor_gain_1.2", 0.0, 1.2),
    ):
        rng = np.random.default_rng(args.seed)
        x_test = np.asarray([
            fused_features(perturb(window.signal, rng, noise_std, gain))
            for window in test_windows
        ])
        logistic_prediction = model.predict(x_test)
        snn_prediction, snn_resources = train_supervised_snn(
            x_train, y_train, x_test,
            seed=args.seed, hidden_size=32, steps=8, epochs=10,
        )
        report["variants"][name] = {
            "logistic": scores(y_test, logistic_prediction),
            "snn": {**scores(y_test, snn_prediction), **snn_resources},
        }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "noise_robustness.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
