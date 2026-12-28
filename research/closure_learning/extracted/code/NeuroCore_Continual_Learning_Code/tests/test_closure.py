"""Tests of the mechanism, its guarantees and its reduction to the frozen monitor."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from closure import baselines as BL  # noqa: E402
from closure import learner as L  # noqa: E402
from closure import plant, theory  # noqa: E402
from closure.frozen.motor_monitor import MotorMonitor, commission  # noqa: E402

BEARING = tuple(f == "friction" for f in L.FAULTS)


@pytest.fixture(scope="module")
def world():
    machines = plant.draw_machines(np.random.default_rng(5), 2)
    crec = plant.commission_run(machines, 5, 2)
    model = commission(crec)
    sessions = [("base", 1200), ("cold", 1200), ("base", 1200)]
    fault = np.zeros((7, 3600))
    fault[2] = 0.8 * np.clip((np.arange(3600) - 600) / 2000, 0, 1)
    plans = [{"machine": m, "seed": [5, 9, m], "sessions": sessions, "fault": f}
             for f in (np.zeros((7, 3600)), fault) for m in range(2)]
    return machines, crec, model, plant.simulate(machines, plans), plans


def test_reduces_to_frozen_monitor_without_a_map(world):
    _, _, model, rec, _ = world
    ours = L.run(rec, model, L.FROZEN, keep=1)
    theirs, mean, cov = MotorMonitor(L.FROZEN.base).score(rec, model)
    assert np.abs(ours.mean - mean).max() < 1e-5
    ours_stat = L.statistic(ours.mean, ours.cov, L.FROZEN.base.margin)
    assert np.mean((ours_stat > 4) != (theirs > 4)) < 1e-3


def test_learning_never_uses_truth(world):
    machines, _, model, rec, plans = world
    again = plant.simulate(machines, plans)
    again.fault[:] = 99
    again.drag[:] = np.nan
    again.rha[:] = np.nan
    again.context = None
    a, b = L.run(rec, model, L.Settings()), L.run(again, model, L.Settings())
    assert np.array_equal(a.mean, b.mean) and np.array_equal(a.ref, b.ref)


def test_learner_is_causal(world):
    machines, crec, model, rec, plans = world
    cut = 2000
    changed = plant.simulate(machines, plans)
    for c in changed.data:
        changed.data[c][:, cut:] *= 1.1
    a, b = L.run(rec, model, L.Settings()), L.run(changed, model, L.Settings())
    assert np.array_equal(a.mean[:, : cut // 5], b.mean[:, : cut // 5])


def test_healthy_context_is_learned_and_fault_is_not(world):
    _, crec, model, rec, _ = world
    monitor = L.ClosureMonitor().commission(crec, model)
    stat = monitor.score(rec)
    assert (stat[:2] > 4).mean() < 0.02
    assert (stat[2:, -60:] > 4).all()
    learned = monitor.results[0].ref[:, 460, 2]  # cold session, friction coordinate
    assert np.all(learned[:2] > 0.05)
    # Same context for both twins; the fault itself heats the motor, so own contexts differ.
    phi = L.features(rec)[:2, 3000]
    snap = monitor.results[0].snap_x[:, -1]
    know = [snap[r, L.O0 + 2] + snap[r, L.W0:L.W0 + 5] @ phi[r % 2] for r in range(4)]
    # Hard case: 33 minutes from sound to 80% extra friction, bracketing a single cold visit.
    assert np.all(np.abs(np.subtract(know[2:], know[:2])) < 0.15 * np.log(1.8))


def test_verified_maintenance_opens_only_the_named_part(world):
    _, crec, model, rec, _ = world
    k = L.learn_commissioning(crec, model, L.Settings())
    plain = L.run(rec, model, L.Settings(), knowledge=k, snap_every=2400)
    fixed = L.run(rec, model, L.Settings(), knowledge=k, snap_every=2400, maintenance=[[(2399, BEARING)]] * 4)
    before, after = plain.snap_P[0, 0], fixed.snap_P[0, 0]
    o = L.O0
    assert after[o + 2, o + 2] > 0.03 and before[o + 2, o + 2] < 0.03
    assert after[o + 3, o + 3] == pytest.approx(before[o + 3, o + 3], abs=1e-3)


def test_unreported_recovery_is_latched():
    alarm = np.r_[np.zeros(50), np.ones(80), np.zeros(100)].astype(bool)
    assert L.supervise(alarm)[-1] == 2
    assert L.supervise(alarm, maintenance=[150])[-1] == 0
    assert L.supervise(np.r_[np.ones(10), np.zeros(50)].astype(bool))[-1] == 0


def test_learning_status_levels():
    assert L.learning_status([0.3, 0.1, 0.02], 0.35, 0.13).tolist() == ["unknown", "provisional", "consolidated"]


def test_covariance_stays_valid_in_single_precision(world):
    _, crec, model, rec, _ = world
    k = L.learn_commissioning(crec, model, L.Settings())
    single = L.run(rec, model, L.Settings(), knowledge=k, dtype=np.float32)
    double = L.run(rec, model, L.Settings(), knowledge=k)
    assert min(np.linalg.eigvalsh(P).min() for P in single.snap_P[:, -1]) > -1e-6
    assert np.abs(single.mean[..., 2] - double.mean[..., 2]).max() < 0.02


def test_gated_baseline_does_not_learn_during_alarm():
    class R:
        mean = np.zeros((1, 480, 7))
        cov = np.tile(1e-6 * np.eye(7), (1, 480, 1, 1))
    R.mean[0, :, 2] = 1.0
    phi = np.zeros((1, 2400, 5))
    margin = L.FROZEN.base.margin
    _, held, _ = BL.follow(R, phi, margin, **BL.CONVENTIONAL["gated"])
    _, moved, _ = BL.follow(R, phi, margin, **BL.CONVENTIONAL["unrestricted"])
    assert held[0, -1, 2] == 0 and moved[0, -1, 2] > 0.5


def test_absorption_reduces_to_the_scalar_law():
    one = np.ones((5, 1))
    A = theory.absorption_operator(one, np.eye(1), one, 3 * np.eye(1), 1e-10 * np.eye(5))
    assert A[0, 0] == pytest.approx(0.25, abs=1e-6)


def test_monotone_certificate_is_a_tight_bound():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(1, 12))
    bound = theory.monotone_certificate(g)[0]
    f = np.sort(rng.random((5000, 12)), 1)
    assert np.abs(f @ g[0]).max() <= bound
    assert np.isclose(np.abs(np.triu(np.ones((12, 12))) @ g[0]).max(), bound)


def test_no_learner_beats_the_confusion_floor_when_signatures_match():
    J, R = np.ones((10, 1)), np.eye(10)
    assert theory.confusion_floor(J, np.ones(1), J, np.ones(1), R) == pytest.approx(1.0)
    assert theory.confusion_floor(J, np.ones(1), -J, np.ones(1), 0.01 * R) < 1e-6


def test_safe_functionals_exclude_the_level_of_a_persistent_fault():
    phi = np.array([0, 1, 0, 2.0])
    basis = theory.safe_functionals(np.stack([np.ones(4), phi], 1), np.ones((4, 1)))
    assert basis.shape == (1, 2) and abs(basis[0, 0]) < 1e-9


def test_context_knowledge_never_gets_less_certain():
    phi = np.random.default_rng(1).normal(size=(12, 3))
    at = np.ones((1, 3))
    sd = [theory.session_gains(phi[:k], np.eye(3), 1e-3, 0.1, 0.01, at)[1][0] for k in range(1, 13)]
    assert np.all(np.diff(sd) <= 1e-12)


def test_baselines_accept_a_maintenance_report():
    class R:
        mean = np.zeros((1, 960, 7))
        cov = np.tile(1e-6 * np.eye(7), (1, 960, 1, 1))
    R.mean[0, 100:480, 2] = 1.0
    R.mean[0, 480:, 2] = 0.3
    phi = np.zeros((1, 4800, 5))
    for name in ("gated", "context_gated", "dual_memory"):
        stat, ref, _ = BL.follow(R, phi, L.FROZEN.base.margin, resets=[[(2400, BEARING)]], **BL.CONVENTIONAL[name])
        assert abs(ref[0, -1, 2] - 0.3) < 0.05 and stat[0, -1] < 4, name
