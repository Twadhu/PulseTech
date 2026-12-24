"""Shadow continual-adaptation experiment on an unseen CWRU load split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cwru import load_cwru_windows
from .evaluation import scores
from .experiment_generalization import label_windows
from .features import fused_features
from .snn import train_supervised_snn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--adapt-fraction", type=float, default=0.20)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-continual")
    args = parser.parse_args()

    windows = load_cwru_windows(
        args.data_root, channel="DE", fault_sizes=(7, 14, 21),
        window_samples=4096, stride_samples=4096,
    )
    source = [window for window in windows if window.rpm in ("1797", "1772")]
    target = [window for window in windows if window.rpm in ("1730", "1750")]
    rng = np.random.default_rng(args.seed)
    source_ids = np.arange(len(source))
    rng.shuffle(source_ids)
    source_holdout_count = max(1, int(len(source) * args.adapt_fraction))
    source_holdout = [source[index] for index in source_ids[:source_holdout_count]]
    source_replay = [source[index] for index in source_ids[source_holdout_count:]]
    target_ids = np.arange(len(target))
    rng.shuffle(target_ids)
    cut = max(1, int(len(target) * args.adapt_fraction))
    adaptation = [target[index] for index in target_ids[:cut]]
    test = [target[index] for index in target_ids[cut:]]

    source_train_windows = source_replay
    source_train_features = np.asarray([fused_features(window.signal) for window in source_train_windows])
    source_labels = label_windows(source_train_windows)
    base_prediction, base_resources = train_supervised_snn(
        source_train_features,
        source_labels,
        np.asarray([fused_features(window.signal) for window in test]),
        seed=args.seed,
        hidden_size=32,
        steps=8,
        epochs=10,
    )
    adapted_train = source_train_windows + adaptation
    adapted_prediction, adapted_resources = train_supervised_snn(
        np.asarray([fused_features(window.signal) for window in adapted_train]),
        label_windows(adapted_train),
        np.asarray([fused_features(window.signal) for window in test]),
        seed=args.seed,
        hidden_size=32,
        steps=8,
        epochs=10,
    )
    base_source_prediction, _ = train_supervised_snn(
        source_train_features,
        source_labels,
        np.asarray([fused_features(window.signal) for window in source_holdout]),
        seed=args.seed,
        hidden_size=32,
        steps=8,
        epochs=10,
    )
    adapted_source_prediction, _ = train_supervised_snn(
        np.asarray([fused_features(window.signal) for window in adapted_train]),
        label_windows(adapted_train),
        np.asarray([fused_features(window.signal) for window in source_holdout]),
        seed=args.seed,
        hidden_size=32,
        steps=8,
        epochs=10,
    )
    y_test = label_windows(test)
    report = {
        "dataset": "CWRU RPM adaptation",
        "source_rpm": ["1772", "1797"],
        "target_rpm": ["1730", "1750"],
        "adapt_fraction": args.adapt_fraction,
        "source_windows": len(source),
        "adaptation_windows": len(adaptation),
        "test_windows": len(test),
        "seed": args.seed,
        "base_snn": {**scores(y_test, base_prediction), **base_resources},
        "adapted_snn": {**scores(y_test, adapted_prediction), **adapted_resources},
        "source_holdout_windows": len(source_holdout),
        "base_source_holdout": scores(label_windows(source_holdout), base_source_prediction),
        "adapted_source_holdout": scores(label_windows(source_holdout), adapted_source_prediction),
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "continual_adaptation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
