"""A transparent first-order DC electric-drive model, not a calibrated asset model."""

from dataclasses import dataclass
from math import isfinite

from ..contracts import MotorExpectation


@dataclass(frozen=True)
class MotorParameters:
    resistance_ohm: float = 0.8
    back_emf_vs: float = 0.12
    torque_nm_per_a: float = 0.20
    damping_nm_s: float = 0.04
    inertia_kg_m2: float = 0.02
    ambient_c: float = 25.0

    def validate(self) -> None:
        values = (self.resistance_ohm, self.back_emf_vs, self.torque_nm_per_a, self.damping_nm_s, self.inertia_kg_m2)
        if any(not isfinite(value) or value <= 0 for value in values) or not isfinite(self.ambient_c):
            raise ValueError("motor parameters must be finite and positive")


class MotorModel:
    def __init__(self, parameters: MotorParameters | None = None) -> None:
        self.parameters = parameters or MotorParameters()
        self.parameters.validate()

    def command_voltage(self, command_rad_s: float, load_nm: float) -> float:
        p = self.parameters
        return p.back_emf_vs * command_rad_s + p.resistance_ohm * (p.damping_nm_s * command_rad_s + load_nm) / p.torque_nm_per_a

    def expected(self, command_rad_s: float, load_nm: float, temperature_c: float = 25.0) -> MotorExpectation:
        if not all(isfinite(value) for value in (command_rad_s, load_nm, temperature_c)) or load_nm < 0:
            raise ValueError("expected-state inputs must be finite with non-negative load")
        voltage = self.command_voltage(command_rad_s, load_nm)
        current = (self.parameters.damping_nm_s * command_rad_s + load_nm) / self.parameters.torque_nm_per_a
        return MotorExpectation(command_rad_s, current, voltage, temperature_c)

    def next_speed(self, speed_rad_s: float, command_rad_s: float, load_nm: float, dt_s: float, *, actuator_gain: float = 1.0, extra_resistance_nm: float = 0.0) -> tuple[float, float, float]:
        """Return next speed, current and applied voltage for the simulation."""

        p = self.parameters
        if min(dt_s, actuator_gain) < 0 or not all(isfinite(v) for v in (speed_rad_s, command_rad_s, load_nm, dt_s, actuator_gain, extra_resistance_nm)):
            raise ValueError("invalid motor dynamics input")
        voltage = self.command_voltage(command_rad_s, load_nm) * actuator_gain
        current = (voltage - p.back_emf_vs * speed_rad_s) / p.resistance_ohm
        acceleration = (p.torque_nm_per_a * current - p.damping_nm_s * speed_rad_s - load_nm - extra_resistance_nm) / p.inertia_kg_m2
        return max(0.0, speed_rad_s + acceleration * dt_s), current, voltage

    def speed_from_electrical(self, current_a: float, voltage_v: float) -> float:
        p = self.parameters
        if not isfinite(current_a) or not isfinite(voltage_v):
            raise ValueError("electrical inputs must be finite")
        return (voltage_v - p.resistance_ohm * current_a) / p.back_emf_vs
