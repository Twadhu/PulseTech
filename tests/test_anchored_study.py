import inspect

import numpy as np
import pytest

from machinepulse.anchored import motor_monitor, motor_plant, oscillator_monitor
from machinepulse.anchored.motor_identifiability import FAULTS as SYMBOLS
from machinepulse.anchored.motor_identifiability import analyse
from machinepulse.anchored.motor_monitor import MotorMonitor, commission
from machinepulse.anchored.motor_plant import draw_machines, simulate
from machinepulse.anchored.oscillator_information import drive_sequence, trajectory_jacobian
from machinepulse.industrial.p8_2_information import LOADS, make_splits


def test_published_generator_ignored_context_and_fix_is_opt_in():
    old, new = make_splits(3, 64), make_splits(3, 64, honor_context=True)
    for a, b in zip(old["train"], new["train"]):
        assert a.load[a.load_health > 0].mean() == pytest.approx(2.25, abs=0.05)
        assert b.load[b.load_health > 0].mean() == pytest.approx(LOADS[b.context_id], abs=0.05)


def test_plant_is_not_rank_deficient_for_load_fault_bias():
    jac = trajectory_jacobian("entity-a", drive_sequence(np.random.default_rng(0), 128), onset=0)
    s = np.linalg.svd(jac.reshape(-1, 9)[:, [1, 0, 5]], compute_uv=False)
    assert s[-1] / s[0] > 1e-3


def test_oscillator_transition_jacobian():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 12)) * 0.2
    x[0, oscillator_monitor.LOAD] = 1.3
    u, base = np.array([[0.5, 0.6]]), np.array([[1.0, 1.2, 0.2, 0.9]])
    law = oscillator_monitor.Settings().law
    _, F = oscillator_monitor.transition(x, u, base, 1.0, law)
    for j in range(12):
        d = np.zeros((1, 12))
        d[0, j] = 1e-6
        plus = oscillator_monitor.transition(x + d, u, base, 1.0, law)[0]
        minus = oscillator_monitor.transition(x - d, u, base, 1.0, law)[0]
        assert np.allclose((plus - minus)[0] / 2e-6, F[0, :, j], atol=1e-6)


def test_friction_load_separation_needs_friction_heat():
    case = {"unknown": ("Tc", "B"), "outputs": ("i", "w", "Th"), "load": "arbitrary"}
    assert analyse(**case)["deficiency"] == 0
    assert analyse(**case, friction_heat=False)["not_identifiable"] == ["Tc", "B"]


def test_torque_sensor_restores_full_rank():
    assert analyse(SYMBOLS, ("i", "w", "Th"), "arbitrary")["deficiency"] == 1
    assert analyse(SYMBOLS, ("i", "w", "Th"), "known")["deficiency"] == 0


def test_monitors_cannot_see_labels_or_truth():
    for module in (motor_monitor, oscillator_monitor):
        source = inspect.getsource(module)
        for word in ("motor_plant", ".label", ".onset", ".scenario", ".deviation", "PARAMETERS["):
            assert word not in source


@pytest.fixture(scope="module")
def small_run():
    machines = draw_machines(np.random.default_rng(5), 2)
    run = simulate(machines, [(0, "commissioning"), (1, "commissioning")], 1440, 6, commissioning=True)
    names = ("healthy_novel_load", "resistance_abrupt", "encoder_scale")
    records = simulate(machines, [(m, s) for m in (0, 1) for s in names], 900, 7)
    return machines, commission(run), records


def test_commissioning_recovers_electrical_parameters(small_run):
    machines, model, _ = small_run
    seen = np.exp(model["theta"][:, 0]) / (machines["R"] * machines["gV"] / machines["gi"])
    assert model["accepted"].all() and np.allclose(seen, 1, atol=0.05)


def test_motor_end_to_end_and_causality(small_run):
    _, model, records = small_run
    monitor = MotorMonitor()
    statistic, mean, cov = monitor.score(records, model)
    assert not (statistic[[0, 3], 60:] > 4).any()
    assert monitor.diagnose(mean[1, -1], cov[1, -1]).candidates == (("resistance",),)
    assert set(monitor.diagnose(mean[2, -1], cov[2, -1]).candidates) == {("magnet",), ("speed_sensor",)}
    # Changing the future must not change the past.
    for channel in records.data.values():
        channel[:, 700:] += 1.0
    again = monitor.score(records, model)[0]
    assert np.array_equal(again[:, :700], statistic[:, :700])


def test_plant_labels_healthy_wear_as_healthy():
    machines = draw_machines(np.random.default_rng(0), 1)
    records = simulate(machines, [(0, "healthy_tolerated_wear")], 30, 1)
    assert not records.label.any() and "healthy_tolerated_wear" in motor_plant.HEALTHY
