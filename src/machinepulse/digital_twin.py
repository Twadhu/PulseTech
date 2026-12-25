"""Defensible low-voltage DC motor digital twin."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DCMotorParameters:
    resistance_ohm: float
    inductance_h: float
    back_emf_constant_v_s_rad: float
    torque_constant_nm_a: float
    inertia_kg_m2: float
    friction_nm_s_rad: float
    thermal_resistance_c_per_w: float
    thermal_capacitance_j_per_c: float
    ambient_c: float = 25.0

    def validate(self) -> None:
        for name, value in (
            ("resistance_ohm", self.resistance_ohm),
            ("inductance_h", self.inductance_h),
            ("back_emf_constant_v_s_rad", self.back_emf_constant_v_s_rad),
            ("torque_constant_nm_a", self.torque_constant_nm_a),
            ("inertia_kg_m2", self.inertia_kg_m2),
            ("friction_nm_s_rad", self.friction_nm_s_rad),
            ("thermal_resistance_c_per_w", self.thermal_resistance_c_per_w),
            ("thermal_capacitance_j_per_c", self.thermal_capacitance_j_per_c),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class DCMotorState:
    current_a: float
    angular_velocity_rad_s: float
    angle_rad: float
    temperature_c: float


@dataclass(frozen=True)
class DCMotorFault:
    resistance_scale: float = 1.0
    friction_scale: float = 1.0
    load_torque_nm: float = 0.0
    imbalance_nm: float = 0.0
    thermal_scale: float = 1.0

    def validate(self) -> None:
        if self.resistance_scale <= 0 or self.friction_scale <= 0:
            raise ValueError("fault scales must be positive")
        if not math.isfinite(self.load_torque_nm) or not math.isfinite(self.imbalance_nm):
            raise ValueError("invalid fault torque")


class DCMotorTwin:
    def __init__(self, parameters: DCMotorParameters):
        parameters.validate()
        self.parameters = parameters

    def derivative(
        self,
        state: DCMotorState,
        voltage_v: float,
        fault: DCMotorFault,
    ) -> DCMotorState:
        p = self.parameters
        fault.validate()
        resistance = p.resistance_ohm * fault.resistance_scale
        friction = p.friction_nm_s_rad * fault.friction_scale
        current_dot = (
            voltage_v - resistance * state.current_a - p.back_emf_constant_v_s_rad * state.angular_velocity_rad_s
        ) / p.inductance_h
        imbalance = fault.imbalance_nm * math.sin(state.angle_rad)
        velocity_dot = (
            p.torque_constant_nm_a * state.current_a
            - friction * state.angular_velocity_rad_s
            - fault.load_torque_nm
            - imbalance
        ) / p.inertia_kg_m2
        electrical_heat = state.current_a**2 * resistance
        dissipated = (
            state.temperature_c - p.ambient_c
        ) / p.thermal_resistance_c_per_w
        temperature_dot = (electrical_heat - dissipated) * fault.thermal_scale / p.thermal_capacitance_j_per_c
        return DCMotorState(current_dot, velocity_dot, state.angular_velocity_rad_s, temperature_dot)

    def step_rk4(
        self,
        state: DCMotorState,
        *,
        dt_s: float,
        voltage_v: float,
        fault: DCMotorFault,
    ) -> DCMotorState:
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("invalid integration timestep")
        k1 = self.derivative(state, voltage_v, fault)
        k2 = self.derivative(
            DCMotorState(
                state.current_a + 0.5 * dt_s * k1.current_a,
                state.angular_velocity_rad_s + 0.5 * dt_s * k1.angular_velocity_rad_s,
                state.angle_rad + 0.5 * dt_s * k1.angle_rad,
                state.temperature_c + 0.5 * dt_s * k1.temperature_c,
            ),
            voltage_v,
            fault,
        )
        k3 = self.derivative(
            DCMotorState(
                state.current_a + 0.5 * dt_s * k2.current_a,
                state.angular_velocity_rad_s + 0.5 * dt_s * k2.angular_velocity_rad_s,
                state.angle_rad + 0.5 * dt_s * k2.angle_rad,
                state.temperature_c + 0.5 * dt_s * k2.temperature_c,
            ),
            voltage_v,
            fault,
        )
        k4 = self.derivative(
            DCMotorState(
                state.current_a + dt_s * k3.current_a,
                state.angular_velocity_rad_s + dt_s * k3.angular_velocity_rad_s,
                state.angle_rad + dt_s * k3.angle_rad,
                state.temperature_c + dt_s * k3.temperature_c,
            ),
            voltage_v,
            fault,
        )
        return DCMotorState(
            state.current_a + dt_s * (k1.current_a + 2*k2.current_a + 2*k3.current_a + k4.current_a) / 6,
            state.angular_velocity_rad_s + dt_s * (k1.angular_velocity_rad_s + 2*k2.angular_velocity_rad_s + 2*k3.angular_velocity_rad_s + k4.angular_velocity_rad_s) / 6,
            state.angle_rad + dt_s * (k1.angle_rad + 2*k2.angle_rad + 2*k3.angle_rad + k4.angle_rad) / 6,
            state.temperature_c + dt_s * (k1.temperature_c + 2*k2.temperature_c + 2*k3.temperature_c + k4.temperature_c) / 6,
        )

    def steady_state(
        self,
        *,
        voltage_v: float,
        load_torque_nm: float,
        fault: DCMotorFault,
    ) -> tuple[float, float]:
        p = self.parameters
        resistance = p.resistance_ohm * fault.resistance_scale
        friction = p.friction_nm_s_rad * fault.friction_scale
        # omega = (Kt * I - Tl - b*omega)/J, I=(V-Ke*omega)/R
        denominator = resistance * friction + p.torque_constant_nm_a * p.back_emf_constant_v_s_rad
        if denominator <= 0:
            raise ValueError("invalid steady-state denominator")
        omega = (
            p.torque_constant_nm_a * voltage_v - resistance * load_torque_nm
        ) / denominator
        current = (voltage_v - p.back_emf_constant_v_s_rad * omega) / resistance
        return current, omega
