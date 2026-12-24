"""Leakage-resistant experiment runner for NeuroCore and MachinePulse."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SplitSpec:
    train_recordings: tuple[str, ...]
    validation_recordings: tuple[str, ...]
    test_recordings: tuple[str, ...]
    train_entities: tuple[str, ...] = ()
    validation_entities: tuple[str, ...] = ()
    test_entities: tuple[str, ...] = ()
    train_conditions: tuple[str, ...] = ()
    validation_conditions: tuple[str, ...] = ()
    test_conditions: tuple[str, ...] = ()
    train_actions: tuple[str, ...] = ()
    validation_actions: tuple[str, ...] = ()
    test_actions: tuple[str, ...] = ()

    def validate(self) -> None:
        paired = (
            ("recordings", self.train_recordings, self.validation_recordings, self.test_recordings),
            ("entities", self.train_entities, self.validation_entities, self.test_entities),
            ("conditions", self.train_conditions, self.validation_conditions, self.test_conditions),
            ("actions", self.train_actions, self.validation_actions, self.test_actions),
        )
        for name, train, validation, test in paired:
            if not train and not validation and not test:
                continue
            groups = (set(train), set(validation), set(test))
            for index, group in enumerate(groups):
                for other_index in range(index + 1, len(groups)):
                    overlap = group & groups[other_index]
                    if overlap:
                        raise ValueError(
                            f"dataset split overlap in {name}: "
                            f"{sorted(overlap)}"
                        )


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    repeated_runs: int = 1
    horizon_steps: int = 1
    split: SplitSpec | None = None


def sha256_records(records: Iterable[Mapping[str, object]]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda row: json.dumps(row, sort_keys=True)):
        digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


class BenchmarkEngine:
    def __init__(self, output: str | Path):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        config: ExperimentConfig,
        records: list[Mapping[str, object]],
        predictor,
    ) -> dict:
        if config.split:
            config.split.validate()
        rng = np.random.default_rng(config.seed)
        manifest = {
            "name": config.name,
            "seed": config.seed,
            "repeated_runs": config.repeated_runs,
            "horizon_steps": config.horizon_steps,
            "record_count": len(records),
            "input_sha256": sha256_records(records),
        }
        runs = []
        for repetition in range(config.repeated_runs):
            run_seed = config.seed + repetition
            rng = np.random.default_rng(run_seed)
            result = predictor(records, rng=rng, horizon=config.horizon_steps)
            runs.append({"repetition": repetition, "seed": run_seed, "result": result})
        aggregate = {
            "name": config.name,
            "manifest": manifest,
            "runs": runs,
        }
        path = self.output / f"{config.name.replace(' ', '_')}.json"
        path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
        return aggregate
