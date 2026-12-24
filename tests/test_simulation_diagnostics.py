import pytest

from machinepulse.diagnostics import DiagnosticEngine
from machinepulse.models import MotorModel
from machinepulse.signals import RollingSignalFeatures
from machinepulse.simulation import SCENARIOS, MotorSimulator


def diagnose(scenario, seed=3):
    simulator = MotorSimulator(scenario, seed)
    engine = DiagnosticEngine(seed=seed)
    features = RollingSignalFeatures()
    model = MotorModel()
    rows = []
    for frame in simulator.frames():
        sample = frame.sample
        current_features = features.update(sample)
        expected = model.expected(sample.command_rad_s, sample.load_nm or 0)
        result = engine.process(sample, expected, current_features)
        rows.append((frame, result))
    return rows


def test_all_supported_scenarios_generate_valid_samples():
    for scenario in SCENARIOS:
        frames = list(MotorSimulator(scenario, 1, duration_s=2.5).frames())
        assert len(frames) == 25
        assert all(not frame.sample.validation_errors() for frame in frames)
        assert all(frame.sample.source == "python_simulation" for frame in frames)


@pytest.mark.parametrize("scenario", ["normal", "changing_load"])
def test_normal_and_changing_load_do_not_create_fault_hypotheses(scenario):
    rows = diagnose(scenario)
    late = [result for frame, result in rows if frame.sample.timestamp_s >= 3]
    assert all(not result.detected for result in late)


@pytest.mark.parametrize("scenario,label", [
    ("mechanical_resistance", "mechanical_resistance"),
    ("vibration_abnormality", "vibration_abnormality"),
    ("overheating", "overheating"),
    ("speed_sensor_drift", "speed_sensor_fault"),
    ("sensor_dropout", "speed_sensor_fault"),
    ("reduced_actuator", "actuator_degradation"),
    ("command_mismatch", "actuator_degradation"),
])
def test_progressive_conditions_create_testable_hypotheses(scenario, label):
    rows = diagnose(scenario)
    assert any(label in {item.name for item in result.hypotheses} for frame, result in rows if frame.fault_active)


def test_neuromorphic_and_reference_methods_share_evidence_and_can_abstain():
    rows = diagnose("vibration_abnormality")
    assert any(result.neural is not None for _, result in rows)
    assert set(rows[-1][1].references) == {"threshold", "ewma", "cusum", "physics"}
    assert rows[-1][1].evidence.channels["physics"] is not rows[-1][1].evidence.channels["temporal"]
