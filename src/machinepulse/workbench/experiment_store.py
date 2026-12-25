"""P9 experiment persistence and reproducible runner."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path


def reproducible_baseline(frames: list, *, seed: int) -> dict:
    import numpy as np

    rng = np.random.default_rng(seed)
    speeds = np.asarray([frame.speed_rpm for frame in frames], dtype=float)
    loads = np.asarray([frame.load_nm for frame in frames], dtype=float)
    vibrations = np.asarray([
        np.nan if frame.vibration_g is None else frame.vibration_g
        for frame in frames
    ], dtype=float)
    split = len(frames) // 2
    moving_predictions = []
    persistence_predictions = []
    for index in range(split, len(vibrations)):
        history = vibrations[max(0, index - 5):index]
        history = history[np.isfinite(history)]
        moving_predictions.append(float(history.mean()) if len(history) else np.nan)
        persistence_predictions.append(
            float(vibrations[index - 1]) if np.isfinite(vibrations[index - 1]) else np.nan
        )
    moving_predictions = np.asarray(moving_predictions)
    persistence_predictions = np.asarray(persistence_predictions)
    targets = vibrations[split:]
    valid_both = np.isfinite(targets) & np.isfinite(moving_predictions)
    persistence_both = np.isfinite(targets) & np.isfinite(persistence_predictions)
    persistence_mae = float(abs(targets[persistence_both] - persistence_predictions[persistence_both]).mean()) if persistence_both.any() else float("nan")
    noise = float(rng.normal(0, 0.001))
    return {
        "seed": seed,
        "moving_average_mae": float(abs(targets[valid_both] - moving_predictions[valid_both]).mean()) if valid_both.any() else float("nan"),
        "persistence_mae": persistence_mae,
        "synthetic_noise_probe": noise,
        "split": {"train": split, "test": len(frames) - split},
        "speed_range": [float(speeds.min()), float(speeds.max())],
        "load_range": [float(loads.min()), float(loads.max())],
    }


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    dataset_id: str
    equipment_id: str
    seed: int
    model_name: str
    model_version: str
    hyperparameters: dict
    feature_config: dict
    split_manifest: dict

    def sha256(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


class ExperimentStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                config_sha256 TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL,
                started_ns INTEGER,
                completed_ns INTEGER
            );
            CREATE TABLE IF NOT EXISTS experiment_results (
                experiment_id TEXT NOT NULL,
                result_json TEXT NOT NULL,
                FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
            );
            """
        )
        self.connection.commit()

    def create(self, config: ExperimentConfig) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO experiments VALUES (?, ?, ?, 'created', ?, NULL)",
                (
                    config.experiment_id,
                    config.sha256(),
                    json.dumps(asdict(config), sort_keys=True),
                    time.time_ns(),
                ),
            )

    def complete(self, experiment_id: str, result: dict) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE experiments SET status='completed', completed_ns=? WHERE experiment_id=?",
                (time.time_ns(), experiment_id),
            )
            self.connection.execute(
                "INSERT INTO experiment_results VALUES (?, ?)",
                (experiment_id, json.dumps(result, sort_keys=True)),
            )

    def fail(self, experiment_id: str, error: str) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE experiments SET status='failed', completed_ns=? WHERE experiment_id=?",
                (time.time_ns(), experiment_id),
            )
            self.connection.execute(
                "INSERT INTO experiment_results VALUES (?, ?)",
                (experiment_id, json.dumps({"error": error}, sort_keys=True)),
            )

    def close(self) -> None:
        self.connection.close()
