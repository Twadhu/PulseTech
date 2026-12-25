"""P11 deterministic machine physical challenge benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .digital_twin import DCMotorFault, DCMotorParameters, DCMotorState, DCMotorTwin
from .fault_hypothesis import rank_hypotheses
from .parameter_identification import estimate_dc_electrical_parameters


def run(seed: int = 17) -> dict:
    results = []
    for resistance in (1.5, 2.0, 2.5):
        parameters = DCMotorParameters(
            resistance_ohm=resistance,
            inductance_h=0.01,
            back_emf_constant_v_s_rad=0.1,
            torque_constant_nm_a=0.1,
            inertia_kg_m2=0.01,
            friction_nm_s_rad=0.02,
            thermal_resistance_c_per_w=2.0,
            thermal_capacitance_j_per_c=100.0,
        )
        twin = DCMotorTwin(parameters)
        state = DCMotorState(0.0, 0.0, 0.0, 25.0)
        voltages = []
        currents = []
        speeds = []
        for step in range(300):
            voltage = 12.0 + 0.5 * np.sin(step / 30)
            fault = DCMotorFault(
                friction_scale=1.5 if step > 200 else 1.0,
                load_torque_nm=0.02,
            )
            state = twin.step_rk4(
                state,
                dt_s=0.001,
                voltage_v=float(voltage),
                fault=fault,
            )
            voltages.append(float(voltage))
            currents.append(float(state.current_a))
            speeds.append(float(state.angular_velocity_rad_s))
        estimate = estimate_dc_electrical_parameters(
            np.asarray(voltages),
            np.asarray(currents),
            np.asarray(speeds),
            inductance_h=parameters.inductance_h,
            sample_period_s=0.001,
        )
        _, status = rank_hypotheses(
            speed_residual=state.angular_velocity_rad_s - 20.0,
            current_residual=state.current_a - 5.0,
            temperature_residual=state.temperature_c - 35.0,
            sensor_health={"speed": 1.0, "current": 1.0, "temperature": 1.0},
        )
        results.append({
            "true_resistance": resistance,
            "estimated_resistance": estimate.resistance_ohm,
            "identifiability": estimate.identifiability,
            "hypothesis_status": status,
        })
    return {"seed": seed, "machines": results}


def main():
    report = run(seed=17)
    path = Path(r"C:\Users\My PC\NeuroLab\worktrees\MachinePulse-P11-PhysicalLab\reports\p11_challenge.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
