"""Sparse supervised-SNN resource and accuracy sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cwru import load_cwru_windows
from .evaluation import scores
from .experiment_generalization import label_windows
from .features import fused_features
from .snn import train_sparse_snn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-sparse-snn")
    args = parser.parse_args()
    windows = load_cwru_windows(
        args.data_root, channel="DE", fault_sizes=(7, 14, 21),
        window_samples=4096, stride_samples=4096,
    )
    train = [window for window in windows if window.rpm in ("1772", "1797")]
    test = [window for window in windows if window.rpm in ("1730", "1750")]
    x_train = np.asarray([fused_features(window.signal) for window in train])
    y_train = label_windows(train)
    x_test = np.asarray([fused_features(window.signal) for window in test])
    y_test = label_windows(test)

    report = {"dataset": "CWRU load-forward fused sparse SNN", "seed": args.seed, "variants": {}}
    for sparsity in (0.0, 0.5, 0.75, 0.90):
        prediction, resources = train_sparse_snn(
            x_train, y_train, x_test, seed=args.seed,
            hidden_size=32, sparsity=sparsity, steps=8, epochs=10,
        )
        report["variants"][str(sparsity)] = {
            **scores(y_test, prediction),
            **resources,
        }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "sparse_snn.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
