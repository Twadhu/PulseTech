"""P11 isolated virtual intervention simulation."""

from __future__ import annotations

from dataclasses import dataclass

from .digital_twin import DCMotorFault, DCMotorParameters, DCMotorState, DCMotorTwin


@dataclass(frozen=True)
class InterventionResult:
    intervention: dict
    initial: DCMotorState
    final_no_intervention: DCMotorState
    final_with_intervention: DCMotorState
    constraints: tuple[str, ...]


def virtual_intervention(
    parameters: DCMotorParameters,
    initial: DCMotorState,
    *,
    steps: int,
    dt_s: float,
    voltage_v: float,
    load_torque_nm: float,
    cooling_scale: float = 1.0,
) -> InterventionResult:
    if steps < 1 or dt_s <= 0:
        raise ValueError("invalid intervention simulation")
    twin = DCMotorTwin(parameters)
    reference = initial
    intervention = initial
    for _ in range(steps):
        reference = twin.step_rk4(
            reference,
            dt_s=dt_s,
            voltage_v=voltage_v,
            fault=DCMotorFault(load_torque_nm=load_torque_nm),
        )
        intervention = twin.step_rk4(
            intervention,
            dt_s=dt_s,
            voltage_v=voltage_v,
            fault=DCMotorFault(
                load_torque_nm=load_torque_nm * cooling_scale,
                friction_scale=1.0,
            ),
        )
    constraints = []
    if intervention.current_a > 20:
        constraints.append("current_limit")
    if intervention.temperature_c > 100:
        constraints.append("temperature_limit")
    if intervention.angular_velocity_rad_s > 500:
        constraints.append("speed_limit")
    return InterventionResult(
        {"voltage_v": voltage_v, "load_torque_nm": load_torque_nm, "cooling_scale": cooling_scale},
        initial,
        reference,
        intervention,
        tuple(constraints),
    )
