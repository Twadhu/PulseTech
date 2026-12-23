from dataclasses import replace

import pytest

from machinepulse.compensation import VirtualSensor
from machinepulse.simulation import MotorSimulator


def test_virtual_sensor_reconstructs_dropout_with_bounded_error():
    simulator = MotorSimulator("sensor_dropout", 4)
    observer = VirtualSensor()
    errors = []
    for frame in simulator.frames():
        estimate = observer.estimate(frame.sample, sensor_suspect=frame.fault_active)
        if frame.fault_active:
            assert estimate.independent_support
            assert estimate.speed_rad_s is not None
            errors.append(abs(estimate.speed_rad_s - frame.true_speed_rad_s))
    assert sum(errors) / len(errors) < 2.0


def test_loss_of_independent_support_prevents_compensation():
    simulator = MotorSimulator("sensor_dropout", 2, duration_s=2.5)
    observer = VirtualSensor()
    frame = None
    for frame in simulator.frames():
        pass
    assert frame is not None
    broken = replace(frame.sample, current_a=None, quality={**frame.sample.quality, "current": 0.0})
    estimate = observer.estimate(broken, sensor_suspect=True)
    assert not estimate.independent_support and estimate.confidence == 0
    # The full policy check is exercised through Edge; the observer itself never invents a value.
    assert estimate.speed_rad_s is None


def test_observer_rejects_invalid_electrical_values():
    simulator = MotorSimulator("normal", 1)
    next(simulator.frames())
    observer = VirtualSensor()
    with pytest.raises(ValueError):
        observer.model.speed_from_electrical(float("nan"), 1.0)
