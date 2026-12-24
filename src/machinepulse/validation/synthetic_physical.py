"""Deterministic synthetic physical environment for independent P7 validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticRecord:
    machine_id: str
    recording_id: str
    timestep: int
    action: tuple[float, float]
    state: tuple[float, float, float]
    observation: tuple[float, float, float]
    condition: str
    ground_truth_label: str
    sensor_quality: tuple[float, float, float]


class SyntheticPhysicalEnvironment:
    def __init__(self, seed: int = 7, machines: int = 3, dimensions: int = 3):
        self.seed = seed
        self.machines = machines
        self.dimensions = dimensions

    def replay(
        self,
        *,
        steps: int = 300,
        noise_std: float = 0.02,
        dropout_probability: float = 0.05,
        degradation_start: int = 180,
    ) -> list[SyntheticRecord]:
        rng = np.random.default_rng(self.seed)
        records: list[SyntheticRecord] = []
        base = rng.normal(0.5, 0.05, (self.machines, self.dimensions))
        velocity = np.zeros((self.machines, self.dimensions))
        degradation = np.zeros(self.machines)
        for timestep in range(steps):
            for machine in range(self.machines):
                load = 0.35 + 0.25 * np.sin(2 * np.pi * timestep / 80 + machine)
                command = 0.3 + 0.2 * np.cos(2 * np.pi * timestep / 110)
                action = np.array([load, command])
                nonlinear = np.sin(base[machine] * 2.0) * 0.03
                delayed = velocity[machine] * 0.18
                velocity[machine] = 0.85 * velocity[machine] + 0.15 * (action[0] - base[machine, 0])
                if timestep >= degradation_start:
                    degradation[machine] = min(1.0, (timestep - degradation_start) / max(1, steps - degradation_start))
                action_delta = np.zeros(self.dimensions)
                action_delta[:2] = 0.04 * (action - np.array([0.5, 0.5]))
                base[machine] = (
                    base[machine]
                    + action_delta
                    + nonlinear
                    + delayed
                    + 0.01 * degradation[machine]
                )
                base[machine] = np.clip(base[machine], 0.0, 1.0)
                observation = base[machine] + rng.normal(0, noise_std, self.dimensions)
                quality = np.ones(self.dimensions)
                for channel in range(self.dimensions):
                    if rng.random() < dropout_probability:
                        quality[channel] = 0.0
                        observation[channel] = np.nan
                if timestep % 260 == 260 - 1:
                    observation[0] += 0.35
                observed_label = (
                    "degrading" if degradation[machine] > 0.65
                    else "sudden" if timestep % 260 == 260 - 1
                    else "normal"
                )
                records.append(SyntheticRecord(
                    machine_id=f"machine-{machine}",
                    recording_id=f"machine-{machine}-seed-{self.seed}",
                    timestep=timestep,
                    action=(float(action[0]), float(action[1])),
                    state=tuple(float(value) for value in base[machine]),
                    observation=tuple(
                        float(value) if np.isfinite(value) else None
                        for value in observation
                    ),
                    condition="degrading" if degradation[machine] > 0.65 else "changing",
                    ground_truth_label=observed_label,
                    sensor_quality=tuple(float(value) for value in quality),
                ))
        return records
