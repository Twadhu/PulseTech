from dataclasses import replace

import pytest
from neurocore import OperatingMode

from machinepulse import MachinePulseEdge
from machinepulse.simulation import MotorSimulator


def test_edge_runs_normal_simulation_and_exposes_real_telemetry(tmp_path):
    log = tmp_path / "edge.jsonl"
    edge = MachinePulseEdge(seed=4, log_path=log)
    frames = list(MotorSimulator("normal", 4, duration_s=3.0).frames())
    rows = [edge.process(frame.sample) for frame in frames]
    assert rows[-1]["signals"]["speed"] == pytest.approx(frames[-1].sample.speed_rad_s)
    assert rows[-1]["machine_health"] is not None
    assert any(row["approved_simulation_action"] and row["approved_simulation_action"]["name"] == "continue" for row in rows)
    assert log.read_text().count("\n") == len(rows)


def test_virtual_sensor_compensation_is_applied_within_simulation_limits():
    edge = MachinePulseEdge(seed=2)
    rows = [edge.process(frame.sample) for frame in MotorSimulator("sensor_dropout", 2).frames()]
    compensated = [row for row in rows if row["compensation"]["action"] == "use_virtual_sensor"]
    assert compensated
    assert any(row["approved_simulation_action"] and row["approved_simulation_action"]["name"] == "use_virtual_sensor" for row in compensated)
    assert all(row["approved_simulation_action"]["demand"] <= 0.5 for row in compensated if row["approved_simulation_action"])


def test_observation_mode_never_approves_an_action():
    edge = MachinePulseEdge(mode=OperatingMode.OBSERVATION)
    rows = [edge.process(frame.sample) for frame in MotorSimulator("normal", 1, duration_s=2).frames()]
    assert all(row["approved_simulation_action"] is None for row in rows)
    assert all(row["safety"]["decision"] == "observed" for row in rows)


def test_emergency_stop_latches_and_requires_explicit_reset():
    edge = MachinePulseEdge(seed=1)
    simulator = MotorSimulator("normal", 1)
    for frame in simulator.frames():
        if frame.sample.timestamp_s >= 2.5:
            edge.emergency_stop()
        row = edge.process(frame.sample)
        if frame.sample.timestamp_s >= 2.5:
            assert row["approved_simulation_action"] is None
    with pytest.raises(RuntimeError):
        edge.reset(6.0)
    edge.reset(6.0, emergency_cleared=True)
    assert not edge.safety.gate.latched


def test_invalid_and_stale_signals_are_rejected_not_replaced_with_fake_live_data():
    edge = MachinePulseEdge()
    simulator = MotorSimulator("normal", 1)
    frame = next(simulator.frames())
    invalid = replace(frame.sample, current_a=float("nan"))
    row = edge.process(invalid)
    assert "invalid_current" in row["validation_errors"] and row["approved_simulation_action"] is None
    stale = replace(frame.sample, timestamp_s=5.0, timestamps_s={"current": 0.0})
    row = edge.process(stale)
    assert "stale_signal:current" in row["safety"]["reasons"]
