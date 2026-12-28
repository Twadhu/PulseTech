"""Test dynamic int8 linear quantization on the equivalent ANN baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cwru import load_cwru_windows
from .evaluation import scores
from .experiment_generalization import label_windows
from .features import fused_features
from .snn import train_supervised_ann


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"C:\Users\My PC\NeuroLab\datasets\CWRU")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-quantization")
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

    prediction, resources, model, scaler = train_supervised_ann(
        x_train, y_train, x_test, seed=args.seed, hidden_size=32,
        epochs=10, return_artifacts=True,
    )
    quantized = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    quantized.eval()
    with torch.no_grad():
        transformed = torch.tensor(scaler.transform(x_test), dtype=torch.float32)
        quantized_prediction = quantized(transformed).argmax(dim=1).numpy()
    labels = resources["labels"]
    quantized_labels = np.asarray([labels[index] for index in quantized_prediction])

    fp32_bytes = sum(parameter.numel() * 4 for parameter in model.parameters())
    int8_bytes = resources["parameter_count"]
    report = {
        "dataset": "CWRU load-forward fused",
        "method": "PyTorch dynamic int8 quantization of equivalent ANN Linear layers",
        "float_scores": scores(y_test, prediction),
        "quantized_scores": scores(y_test, quantized_labels),
        "parameter_count": resources["parameter_count"],
        "fp32_weight_bytes": fp32_bytes,
        "int8_weight_estimate_bytes": int8_bytes,
        "memory_ratio": int8_bytes / fp32_bytes,
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "quantization.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
