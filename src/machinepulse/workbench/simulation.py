"""Deterministic P9 industrial simulation scenarios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationFrame:
    timestep: int
    timestamp_ns: int
    speed_rpm: float
    load_nm: float
    vibration_g: float | None
    current_a: float
    temperature_c: float
    context: str
    ground_truth: str
    sensor_quality: float


class P9Simulation:
    def __init__(self, seed: int = 17, equipment_id: str = "motor-p9-001"):
        self.seed = seed
        self.equipment_id = equipment_id

    def replay(
        self,
        *,
        scenario: str = "healthy",
        steps: int = 300,
        dt_ns: int = 100_000_000,
    ) -> list[SimulationFrame]:
        rng = np.random.default_rng(self.seed)
        frames = []
        for timestep in range(steps):
            speed = 1800.0 + 100.0 * np.sin(2 * np.pi * timestep / 150)
            load = 2.0 + 0.8 * np.sin(2 * np.pi * timestep / 100)
            vibration = 0.05 + 0.01 * load
            current = 5.0 + 0.4 * load
            temperature = 35.0 + 0.02 * timestep + 0.5 * load
            context = "startup" if timestep < 20 else "shutdown" if timestep > steps - 20 else "variable_load" if load > 2.5 else "normal"
            truth = "normal"
            sensor_quality = 1.0
            if scenario == "sensor_dropout" and timestep % 37 == 0:
                sensor_quality = 0.0
                vibration = None
                context = "unknown"
            if scenario == "gradual_degradation" and timestep > 180:
                if vibration is not None:
                    vibration += (timestep - 180) * 0.0008
                truth = "degrading"
            if scenario == "sudden_fault" and timestep >= 220:
                if vibration is not None:
                    vibration += 0.20
                current += 2.0
                truth = "fault"
            if scenario == "noise" and timestep % 3 == 0 and vibration is not None:
                vibration += float(rng.normal(0, 0.04))
            if vibration is not None:
                vibration += float(rng.normal(0, 0.002))
            frames.append(SimulationFrame(
                timestep=timestep,
                timestamp_ns=timestep * dt_ns,
                speed_rpm=float(speed),
                load_nm=float(load),
                vibration_g=None if vibration is None else float(vibration),
                current_a=float(current),
                temperature_c=float(temperature),
                context=context,
                ground_truth=truth,
                sensor_quality=sensor_quality,
            ))
        return frames
