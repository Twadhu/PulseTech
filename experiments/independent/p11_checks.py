"""Reproduce three model defects in the P11 lab (run with PYTHONPATH=<P11 checkout>/src)."""

import json

import numpy as np
from machinepulse.digital_twin import DCMotorFault, DCMotorParameters, DCMotorState, DCMotorTwin
from machinepulse.intervention_lab import virtual_intervention
from machinepulse.parameter_identification import estimate_dc_electrical_parameters


def motor(resistance, capacitance=100.0):
    return DCMotorParameters(resistance, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, capacitance)


out = {"resistance_bias": {}}
for resistance in (1.5, 2.0, 2.5):
    twin, state, rows = DCMotorTwin(motor(resistance)), DCMotorState(0, 0, 0, 25.0), []
    for step in range(300):
        volts, before = float(12 + 0.5 * np.sin(step / 30)), state
        fault = DCMotorFault(friction_scale=1.5 if step > 200 else 1.0, load_torque_nm=0.02)
        state = twin.step_rk4(state, dt_s=0.001, voltage_v=volts, fault=fault)
        rows.append((volts, state.current_a, state.angular_velocity_rad_s,
                     (state.current_a - before.current_a) / 0.001,
                     (state.current_a + before.current_a) / 2,
                     (state.angular_velocity_rad_s + before.angular_velocity_rad_s) / 2))
    v, i, w, slope, mid_i, mid_w = np.array(rows).T
    p11 = estimate_dc_electrical_parameters(v, i, w)
    fixed = np.linalg.lstsq(np.c_[mid_i, mid_w], v - 0.01 * slope, rcond=None)[0][0]
    out["resistance_bias"][resistance] = {
        "p11_estimate": p11.resistance_ohm, "p11_reported_sd": p11.uncertainty[0],
        "with_inductive_term": float(fixed)}

# thermal_scale multiplies heating and cooling alike, so it cannot represent worse cooling.
out["steady_temperature_by_thermal_scale"] = {}
for scale in (1.0, 0.5, 2.0):
    twin, state = DCMotorTwin(motor(2.0, capacitance=0.2)), DCMotorState(0, 0, 0, 25.0)
    for _ in range(8000):
        state = twin.step_rk4(state, dt_s=0.001, voltage_v=6.0, fault=DCMotorFault(thermal_scale=scale))
    out["steady_temperature_by_thermal_scale"][scale] = state.temperature_c

result = virtual_intervention(motor(2.0), DCMotorState(0, 0, 0, 25.0), steps=500, dt_s=0.001,
                              voltage_v=12.0, load_torque_nm=0.2, cooling_scale=0.5)
out["cooling_scale_changes_speed"] = {
    "reference_speed": result.final_no_intervention.angular_velocity_rad_s,
    "cooling_scale_0.5_speed": result.final_with_intervention.angular_velocity_rad_s}
print(json.dumps(out, indent=1))
