"""NASA IMS chronological degradation anomaly and RUL experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .features import fused_features


def _chronological_files(root: Path) -> list[Path]:
    test_root = root / "2nd_test" / "2nd_test"
    if not test_root.exists():
        test_root = root / "2nd_test"
    if not test_root.exists():
        test_root = root
    return sorted(path for path in test_root.rglob("*") if path.is_file())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=r"C:\Users\My PC\NeuroLab\datasets\NASA_IMS\extracted\rar",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--normal-fraction", type=float, default=0.20)
    parser.add_argument("--max-files", type=int, default=984)
    parser.add_argument("--output", default=r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-IndustrialLab\reports\industrial-ims")
    args = parser.parse_args()

    files = _chronological_files(Path(args.root))[:args.max_files]
    features = []
    for path in files:
        try:
            values = np.loadtxt(path, dtype=np.float64)
            if values.ndim > 1:
                values = values[:, 0]
        except (OSError, ValueError):
            continue
        features.append(fused_features(values, sample_rate=20480.0))
    x = np.asarray(features)
    if len(x) < 20:
        raise ValueError("NASA IMS 2nd test did not produce enough readable records")
    normal_count = max(10, int(len(x) * args.normal_fraction))
    scaler = StandardScaler()
    train = scaler.fit_transform(x[:normal_count])
    test = scaler.transform(x)

    model = IsolationForest(
        n_estimators=250,
        contamination="auto",
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(train)
    raw = -model.score_samples(test)
    threshold = float(np.percentile(raw[:normal_count], 95))
    anomalous = raw > threshold
    first = int(np.flatnonzero(anomalous).min()) if np.any(anomalous) else len(raw)

    normal_mean = float(raw[:normal_count].mean())
    normal_std = max(float(raw[:normal_count].std()), 1e-12)
    standardized = (raw - normal_mean) / normal_std
    cusum_positive = np.zeros(len(raw))
    for index in range(1, len(raw)):
        cusum_positive[index] = max(0.0, cusum_positive[index - 1] + standardized[index] - 0.5)
    cusum_threshold = 5.0
    cusum_hits = np.flatnonzero(cusum_positive > cusum_threshold)
    cusum_first = int(cusum_hits.min()) if cusum_hits.size else len(raw)

    progress = np.arange(len(raw), dtype=np.float64) / max(len(raw) - 1, 1)
    report = {
        "dataset": "NASA IMS 2nd test",
        "channel": 0,
        "record_count": len(raw),
        "normal_fraction": args.normal_fraction,
        "normal_training_records": normal_count,
        "seed": args.seed,
        "threshold_95_normal": threshold,
        "first_anomaly_index": first,
        "fraction_to_failure_at_first_anomaly": float(progress[first]) if first < len(raw) else None,
        "cusum_threshold": cusum_threshold,
        "first_cusum_index": cusum_first,
        "fraction_to_failure_at_first_cusum": float(progress[cusum_first]) if cusum_first < len(raw) else None,
        "max_anomaly_score": float(raw.max()),
        "mean_first_half_anomaly_score": float(raw[:len(raw)//2].mean()),
        "mean_second_half_anomaly_score": float(raw[len(raw)//2:].mean()),
        "rul_proxy": {
            "definition": "normalized remaining fraction 1 - chronological progress",
            "first_index": 0,
            "last_index": len(raw) - 1,
            "not_physical_rul_claim": True,
        },
        "chronological_record_names": [path.name for path in files[:len(raw)]],
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "ims_chronological.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
