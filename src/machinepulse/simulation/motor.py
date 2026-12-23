"""Deterministic motor-and-load simulation.

Electrical, thermal and vibration values come from this mathematical model. Only
speed represents mechanical motion. Gazebo, when available, is a separate source.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sin

import numpy as np

from ..contracts import MotorSample
from ..models import MotorModel

SCENARIOS = ("normal", "changing_load", "mechanical_resistance", "vibration_abnormality", "overheating", "speed_sensor_drift", "sensor_dropout", "reduced_actuator", "command_mismatch")


@dataclass(frozen=True)
class SimulationFrame:
    sample: MotorSample
    true_speed_rad_s: float
    injected_fault: str
    fault_active: bool


class MotorSimulator:
    def __init__(self, scenario: str = "normal", seed: int = 1, *, dt_s: float = 0.1, duration_s: float = 6.0, fault_onset_s: float = 2.0, command_rad_s: float = 60.0) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario}")
        if not 0 < dt_s < fault_onset_s <= duration_s or duration_s > 60:
            raise ValueError("invalid simulation timing")
        self.scenario, self.seed = scenario, int(seed)
        self.dt_s, self.duration_s, self.fault_onset_s = float(dt_s), float(duration_s), float(fault_onset_s)
        self.command_rad_s = float(command_rad_s)
        self.model = MotorModel()
        self.reset()

    def reset(self) -> None:
        self.time_s = 0.0
        self.speed_rad_s = 0.0
        self.temperature_c = self.model.parameters.ambient_c
        self._rng = np.random.default_rng(self.seed)
        self._emergency_stop = False

    def emergency_stop(self) -> None:
        self._emergency_stop = True

    def release_emergency_stop(self, *, confirmed: bool = False) -> None:
        if not confirmed:
            raise RuntimeError("emergency stop release requires explicit confirmation")
        self._emergency_stop = False

    def frames(self):
        self.reset()
        while self.time_s < self.duration_s - 1e-9:
            yield self.step()

    def step(self) -> SimulationFrame:
        t = self.time_s
        active = t >= self.fault_onset_s
        ramp = min(1.0, max(0.0, (t - self.fault_onset_s) / 2.0)) if active else 0.0
        load = 0.20 + (0.25 * (0.5 + 0.5 * sin(1.5 * t)) if self.scenario == "changing_load" else 0.0)
        extra_resistance = 0.45 * ramp if self.scenario == "mechanical_resistance" else 0.0
        actuator_gain = 1.0
        actual_command = 0.0 if self._emergency_stop else self.command_rad_s
        if active and self.scenario == "reduced_actuator":
            actuator_gain = 1.0 - 0.45 * ramp
        if active and self.scenario == "command_mismatch":
            actual_command *= 1.0 - 0.45 * ramp
        self.speed_rad_s, current, voltage = self.model.next_speed(self.speed_rad_s, actual_command, load, self.dt_s, actuator_gain=actuator_gain, extra_resistance_nm=extra_resistance)
        heat = 1.2 * ramp if self.scenario == "overheating" else 0.0
        self.temperature_c += self.dt_s * (0.0015 * current * current - 0.06 * (self.temperature_c - 25.0) + heat)
        vibration = 0.025 + 0.00015 * self.speed_rad_s + (0.28 * ramp if self.scenario == "vibration_abnormality" else 0.0)

        measured_speed: float | None = self.speed_rad_s + self._rng.normal(0, 0.12)
        quality = {name: 1.0 for name in ("speed", "current", "voltage", "temperature", "vibration", "load", "command")}
        if active and self.scenario == "speed_sensor_drift":
            measured_speed += 18.0 * ramp
        if active and self.scenario == "sensor_dropout":
            measured_speed, quality["speed"] = None, 0.0
        sample = MotorSample(
            timestamp_s=t,
            speed_rad_s=measured_speed,
            current_a=current + self._rng.normal(0, 0.025),
            voltage_v=voltage + self._rng.normal(0, 0.015),
            temperature_c=self.temperature_c + self._rng.normal(0, 0.03),
            vibration_g=max(0.0, vibration + self._rng.normal(0, 0.002)),
            load_nm=max(0.0, load + self._rng.normal(0, 0.003)),
            command_rad_s=self.command_rad_s,
            quality=quality,
            source="python_simulation",
        )
        frame = SimulationFrame(sample, self.speed_rad_s, self.scenario, active)
        self.time_s += self.dt_s
        return frame
