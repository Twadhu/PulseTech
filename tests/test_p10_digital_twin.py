import numpy as np

from machinepulse.acquisition_lab import AcquisitionPacket
from machinepulse.digital_twin import DCMotorFault, DCMotorParameters, DCMotorState, DCMotorTwin
from machinepulse.p10_neurocore_contract import MockNeuroCoreAdapter, NeuroCoreObservation
from machinepulse.reference_methods import cusum, ewma
from machinepulse.signal_lab import sine_spectrum, windowed_rms
from machinepulse.workbench.simulation import P9Simulation


def test_dc_motor_steady_state_matches_closed_form():
    parameters = DCMotorParameters(
        resistance_ohm=2.0,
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
    for _ in range(10000):
        state = twin.step_rk4(
            state,
            dt_s=0.001,
            voltage_v=12.0,
            fault=DCMotorFault(load_torque_nm=0.05),
        )
    current, omega = twin.steady_state(
        voltage_v=12.0,
        load_torque_nm=0.05,
        fault=DCMotorFault(),
        temperature_c=state.temperature_c,
    )
    assert abs(state.current_a - current) < 0.05
    assert abs(state.angular_velocity_rad_s - omega) < 1.0


def test_dc_motor_friction_fault_reduces_speed():
    parameters = DCMotorParameters(2.0, 0.01, 0.1, 0.1, 0.01, 0.02, 2.0, 100.0)
    twin = DCMotorTwin(parameters)
    state = DCMotorState(0.0, 0.0, 0.0, 25.0)
    healthy = state
    faulty = state
    for _ in range(5000):
        healthy = twin.step_rk4(healthy, dt_s=0.001, voltage_v=12.0, fault=DCMotorFault())
        faulty = twin.step_rk4(faulty, dt_s=0.001, voltage_v=12.0, fault=DCMotorFault(friction_scale=3.0))
    assert faulty.angular_velocity_rad_s < healthy.angular_velocity_rad_s


def test_packet_validator_rejects_duplicate_and_out_of_order():
    validator = __import__("machinepulse.acquisition_lab", fromlist=["PacketValidator"]).PacketValidator()
    first = AcquisitionPacket("motor-a", 100, 1, "vibration", 0.1, "g", 1.0, "serial")
    duplicate = AcquisitionPacket("motor-a", 100, 1, "vibration", 0.1, "g", 1.0, "serial")
    assert validator.validate(first) == ()
    assert "duplicate_or_out_of_order_sequence" in validator.validate(duplicate)


def test_sine_spectrum_and_rms_are_analytically_valid():
    peak, rms = sine_spectrum(50.0, sampling_hz=1000.0, samples=4096)
    assert abs(peak - 50.0) < 1.0
    assert abs(rms - 2**-0.5) < 0.02
    assert abs(windowed_rms(np.array([3.0, 4.0])) - 3.5355339) < 0.01


def test_reference_methods_return_finite():
    ewma_result = ewma(np.arange(100))
    cusum_result = cusum(np.arange(100))
    assert np.isfinite(ewma_result).all()
    assert np.isfinite(cusum_result).all()


def test_p10_mock_neurocore_remains_shadow_only():
    adapter = MockNeuroCoreAdapter()
    result = adapter.process(NeuroCoreObservation(
        "motor-a",
        1,
        (0.1, 0.2, 0.3),
        (1.0, 1.0, 0.0),
        "normal",
        (0.5,),
    ))
    assert result.shadow_only
    assert result.adaptation_status == "inactive"


def test_p9_sensor_dropout_is_missing_not_zero(tmp_path):
    frames = P9Simulation(seed=17).replay(scenario="sensor_dropout", steps=300)
    dropped = [frame for frame in frames if frame.sensor_quality == 0]
    assert dropped
    assert all(frame.vibration_g is None for frame in dropped)
