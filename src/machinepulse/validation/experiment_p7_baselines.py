"""P7 synthetic baseline smoke experiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import (
    LinearStateSpacePredictor,
    MovingAveragePredictor,
    OnlineAdaptiveLinearPredictor,
    PersistencePredictor,
)
from .metrics import prediction_metrics
from .synthetic_physical import SyntheticPhysicalEnvironment


def main():
    records = SyntheticPhysicalEnvironment(seed=17, machines=3).replay(
        steps=300,
        noise_std=0.02,
        dropout_probability=0.05,
    )
    rows = []
    for record in records:
        observed = np.asarray(record.observation, dtype=float)
        if np.isfinite(observed).all():
            rows.append((record, observed))
    clean = rows
    x = np.asarray([observed for _, observed in clean[:-1]])
    y = np.asarray([observed for _, observed in clean[1:]])
    train = len(clean) // 2
    report = {"environment": "SyntheticPhysicalEnvironment seed=17", "predictors": {}}
    for name, predictor in (
        ("persistence", PersistencePredictor()),
        ("moving_average", MovingAveragePredictor(window=5)),
        ("linear_state_space", LinearStateSpacePredictor(ridge=1e-3)),
        ("online_adaptive_linear", OnlineAdaptiveLinearPredictor(learning_rate=0.01)),
    ):
        predictor.fit(x[:train], y[:train])
        predicted = predictor.predict(x[train:])
        target = y[train:]
        report["predictors"][name] = prediction_metrics(target, predicted)
    output = Path(r"C:\Users\My PC\NeuroLab\worktrees\PulseTech-P7-Validation\reports\p7-baselines")
    output.mkdir(parents=True, exist_ok=True)
    (output / "synthetic_baselines.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
