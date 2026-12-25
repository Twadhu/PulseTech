import numpy as np

from machinepulse.digital_twin import DCMotorFault, DCMotorParameters, DCMotorState, DCMotorTwin
from machinepulse.fault_hypothesis import rank_hypotheses
from machinepulse.health_tracking import HealthTracker
from machinepulse.intervention_lab import virtual_intervention
from machinepulse.machine_memory import MachineMemoryStore
from machinepulse.parameter_identification import estimate_dc_electrical_parameters
from machinepulse.residual_engine import residual


def test_machine_memory_is_isolated_and_checkpointed(tmp_path):
    store = MachineMemoryStore(tmp_path / "memory.db")
    store.add_fact("machine-a", 1, kind="observed", key="resistance", value=2.0, observed=True, source="test")
    store.add_fact("machine-b", 1, kind="inferred", key="friction", value=0.01, observed=False, source="test")
    checkpoint_a = store.checkpoint("machine-a")
    checkpoint_b = store.checkpoint("machine-b")
    restored_a = store.restore("machine-a")
    restored_b = store.restore("machine-b")
    assert checkpoint_a["machine_id"] == "machine-a"
    assert checkpoint_b["machine_id"] == "machine-b"
    assert restored_a["machine_id"] == "machine-a"
    assert restored_b["machine_id"] == "machine-b"
    store.close()


def test_missing_sensor_residual_is_zero():
    evidence = residual("temperature", 80.0, 40.0, 5.0, 0.0)
    assert evidence.residual == 0.0
    assert evidence.normalized_residual == 0.0


def test_parameter_identification_recovers_known_dc_parameters():
    rng = np.random.default_rng(7)
    resistance = 2.0
    back_emf = 0.1
    current = rng.uniform(0.5, 5.0, 100)
    speed = rng.uniform(10.0, 100.0, 100)
    voltage = resistance * current + back_emf * speed
    estimate = estimate_dc_electrical_parameters(voltage, current, speed)
    assert estimate.identifiability == "identifiable"
    assert abs(estimate.resistance_ohm - resistance) < 0.05
    assert abs(estimate.back_emf_constant - back_emf) < 0.05


def test_fault_hypothesis_abstains_when_ambiguous():
    _, status = rank_hypotheses(
        speed_residual=-0.01,
        current_residual=0.01,
        temperature_residual=0.01,
        sensor_health={"speed": 1.0, "current": 1.0, "temperature": 1.0},
        unknown_threshold=0.15,
        ambiguity_margin=0.20,
    )
    assert status in ("unknown_or_insufficient_evidence", "ambiguous")


def test_virtual_intervention_reports_constraints():
    parameters = DCMotorParameters(2.0, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0)
    result = virtual_intervention(
        parameters,
        DCMotorState(0.0, 0.0, 0.0, 25.0),
        steps=100,
        dt_s=0.001,
        voltage_v=50.0,
        load_torque_nm=0.0,
    )
    assert result.constraints


def test_health_tracker_degradation_direction():
    tracker = HealthTracker(alpha=0.5)
    first, _ = tracker.update(0.1)
    second, direction = tracker.update(0.3)
    assert second > first
    assert direction == "degrading"


def test_parameter_identification_removes_known_inductive_voltage():
    for resistance in (1.5, 2.0, 2.5):
        parameters = DCMotorParameters(resistance, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0)
        twin = DCMotorTwin(parameters)
        state = DCMotorState(0.0, 0.0, 0.0, 25.0)
        voltages, currents, speeds = [], [], []
        for step in range(300):
            voltage = float(12.0 + 0.5 * np.sin(step / 30))
            fault = DCMotorFault(friction_scale=1.5 if step > 200 else 1.0, load_torque_nm=0.02)
            state = twin.step_rk4(state, dt_s=0.001, voltage_v=voltage, fault=fault)
            voltages.append(voltage)
            currents.append(state.current_a)
            speeds.append(state.angular_velocity_rad_s)
        estimate = estimate_dc_electrical_parameters(
            np.asarray(voltages),
            np.asarray(currents),
            np.asarray(speeds),
            inductance_h=parameters.inductance_h,
            sample_period_s=0.001,
        )
        assert abs(estimate.resistance_ohm - resistance) < 0.01


def test_temperature_dependent_resistance_enters_electrical_dynamics():
    parameters = DCMotorParameters(2.0, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0)
    twin = DCMotorTwin(parameters)
    state = DCMotorState(2.0, 10.0, 0.0, 85.0)
    expected_resistance = 2.0 * (1.0 + 0.00393 * (85.0 - 25.0))
    assert twin.resistance_at_temperature(85.0, DCMotorFault()) == expected_resistance
    derivative = twin.derivative(state, 12.0, DCMotorFault())
    expected_current_dot = (12.0 - expected_resistance * 2.0 - 0.1 * 10.0) / 0.01
    assert abs(derivative.current_a - expected_current_dot) < 1e-12


def test_thermal_scale_changes_cooling_conductance_and_steady_temperature():
    parameters = DCMotorParameters(
        2.0, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0,
        resistance_temperature_coefficient_per_c=0.0,
    )
    twin = DCMotorTwin(parameters)
    electrical_heat_w = 2.0**2 * 2.0
    for cooling_scale in (0.5, 1.0, 2.0):
        steady_temperature = 25.0 + electrical_heat_w * 2.0 / cooling_scale
        state = DCMotorState(2.0, 0.0, 0.0, steady_temperature)
        derivative = twin.derivative(
            state,
            4.0,
            DCMotorFault(thermal_scale=cooling_scale),
        )
        assert abs(derivative.temperature_c) < 1e-12


def test_cooling_does_not_directly_change_mechanical_load_or_speed():
    parameters = DCMotorParameters(2.0, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0)
    twin = DCMotorTwin(parameters)
    state = DCMotorState(2.0, 30.0, 0.0, 60.0)
    reduced = twin.derivative(state, 12.0, DCMotorFault(load_torque_nm=0.2, thermal_scale=0.5))
    increased = twin.derivative(state, 12.0, DCMotorFault(load_torque_nm=0.2, thermal_scale=2.0))
    assert reduced.current_a == increased.current_a
    assert reduced.angular_velocity_rad_s == increased.angular_velocity_rad_s
    assert reduced.temperature_c > increased.temperature_c


def test_friction_heat_is_friction_power_times_thermal_efficiency():
    efficiency = 0.5
    parameters = DCMotorParameters(
        2.0, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0,
        friction_heat_efficiency=efficiency,
    )
    twin = DCMotorTwin(parameters)
    speed = 10.0
    state = DCMotorState(0.0, speed, 0.0, 25.0)
    derivative = twin.derivative(state, 1.0, DCMotorFault())
    friction_power_w = parameters.friction_nm_s_rad * speed**2
    expected_temperature_dot = efficiency * friction_power_w / parameters.thermal_capacitance_j_per_c
    assert abs(derivative.temperature_c - expected_temperature_dot) < 1e-12
