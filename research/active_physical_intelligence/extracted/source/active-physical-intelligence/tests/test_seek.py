import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from seek import infer as F, policies as Q, study
from seek.menu import PASSIVE, menu
from seek.model import BASE, I, N, Setup, noise_covariance
from seek.plant import KEYS, P, Machine, draw_machine
from seek.safety import Envelope, Proposal, duty_warning, screen
from seek.witness import make_pair, plan

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/noise.json").read_text())
CLEAN = dict(oi=0.0, gi=0.0, gw=0.0, bT=0.0, gV=0.0, stribeck=0.0, grease=0.0, convection=0.0, wander=0.0, ripple=0.0, form=1.0)


def clean_machine(seed=1):
    rng = np.random.default_rng(seed)
    q = {**draw_machine(rng), **CLEAN}
    return q, Machine(q, rng)


def test_plant_conserves_energy():
    """Supplied energy = stored heat + kinetic energy + heat to air + shaft work + friction heat outside the housing."""
    q, m = clean_machine()
    q.update(Gha=1e-12, eta=1.0, load=0.0)
    m = Machine(q, np.random.default_rng(0))
    m.state[1] = 0.0
    t0 = m.state[2:4].copy()
    m._segment(0, False, [60.0], [1.0], [0.0])
    stored = q["Cw"] * (m.state[2] - t0[0]) + q["Ch"] * (m.state[3] - t0[1]) + .5 * q["J"] * m.state[1] ** 2
    assert stored == pytest.approx(m.energy, rel=2e-3)


def test_inductive_voltage_is_present():
    q, m = clean_machine()
    big = Machine({**q, "L": q["L"] * 50}, np.random.default_rng(0))
    small = Machine(q, np.random.default_rng(0))
    a = big._segment(0, False, [.05] * 4, [1.0] * 4, [0.0] * 4)[:, 0]
    b = small._segment(0, False, [.05] * 4, [1.0] * 4, [0.0] * 4)[:, 0]
    assert a[0] < .7 * b[0]


def test_cooling_changes_temperature_not_load_current():
    q, _ = clean_machine()
    out = []
    for scale in (1.0, .5):
        m = Machine({**q, "Gha": q["Gha"] * scale, "kb": 0.0}, np.random.default_rng(0), ambient=25.0)
        y = m._segment(0, True, [3000.0], [1.0], [0.0])
        out.append((m.state[3] - 25.0, m.state[0]))
    assert out[1][0] > 1.8 * out[0][0]
    assert out[1][1] == pytest.approx(out[0][1], rel=1e-3)


@pytest.mark.parametrize("e", [PASSIVE] + menu(), ids=lambda e: e.name)
def test_inference_model_matches_plant_when_physics_agree(e):
    q, m = clean_machine()
    base, theta = np.array([q[k] for k in BASE]), np.zeros(N)
    theta[I["load"]], theta[I["kappa"]] = q["load"], q["kappa"]
    context = dict(duty=q["duty"], Ta=m.ambient, Th=m.state[3], gap=2.0)
    F.run(m, PASSIVE, context, F.Data(base, CFG))
    y = m.execute(e)
    s = Setup(e, context, y)
    y0, _, A = s.linear(base, theta)
    r = s.observed(y) - y0
    assert r @ np.linalg.solve(noise_covariance(s, A, CFG), r) / len(r) < 2.0


def test_encoder_gauge_holds_in_the_simulator():
    """Encoder error = magnet, inertia, friction and load change. Same voltage and current, different machine."""
    q, _ = clean_machine()
    k = 1.06
    twin = {**q, "K": q["K"] / k, "J": q["J"] / k**2, "JL": q["JL"] / k**2, "b": q["b"] / k**2, "tc": q["tc"] / k}
    at_duty = q["load"] * (1 + q["kappa"] * (1 / k - 1)) / k  # the same load curve, seen through the wrong speed scale
    twin["load"], twin["kappa"] = at_duty, q["load"] * q["kappa"] / k**2 / at_duty
    faulty = {**q, "gw": k - 1}
    out = []
    for p in (twin, faulty):
        m = Machine(p, np.random.default_rng(0), ambient=25.0)
        x = m._segment(0, True, [20.0] * 5, [1, .8, 1.1, 1, .9], [0.0] * 5)
        out.append(np.c_[x[:, 0], x[:, 1], x[:, 2] * (1 + p["gw"]), x[:, 3]])
    assert np.allclose(out[0], out[1], rtol=2e-3)


def random_pairs(rng, experiments, count):
    out = []
    for _ in range(count):
        pred = []
        for _ in range(experiments):
            n = 3
            pred.append((rng.normal(size=n) * 2, rng.normal(size=(n, N)), rng.normal(size=n) * 2, rng.normal(size=(n, N)), np.eye(n) * rng.uniform(.5, 3)))
        A = rng.normal(size=(N, N)) * .15
        out.append(make_pair(0, 1, 0.0, pred, A @ A.T + .01 * np.eye(N), A.T @ A + .01 * np.eye(N)))
    return out


def test_witness_value_is_the_predictive_mahalanobis_distance():
    rng = np.random.default_rng(3)
    y, S, z, T, W = rng.normal(size=4), rng.normal(size=(4, N)), rng.normal(size=4), rng.normal(size=(4, N)), np.diag([1.0, 2, 3, 4])
    A, B = rng.normal(size=(N, N)), rng.normal(size=(N, N))
    Pa, Pb = A @ A.T / 9 + np.eye(N) * .1, B @ B.T / 9 + np.eye(N) * .1
    D, w = make_pair(0, 1, 0, [(y, S, z, T, W)], Pa, Pb).worst([1.0])
    d = y - z
    assert D == pytest.approx(d @ np.linalg.solve(np.linalg.inv(W) + (S @ Pa @ S.T + T @ Pb @ T.T) / 2, d))


@pytest.mark.parametrize("seed", range(6))
def test_planner_is_exact(seed):
    """Against brute force over every plan with up to two runs of six experiments."""
    rng = np.random.default_rng(seed)
    pairs, cost = random_pairs(rng, 6, 3), rng.uniform(1, 5, 6)
    for p in pairs:
        p.target = .6 * p.worst(np.full(6, 2.0))[0]
    best = min(cost @ np.array(n) for n in itertools.product(range(3), repeat=6) if all(p.worst(n)[0] >= p.target * (1 - 1e-6) for p in pairs))
    got = plan(pairs, cost, np.ones(6, bool), 2)
    assert got.proven and got.cost == pytest.approx(best)
    assert got.lower_bound == pytest.approx(best)


def test_two_useless_experiments_can_be_decisive_together():
    """Separation is not submodular: y1 = fault + friction, y2 = friction, friction unknown."""
    S1, S2 = np.zeros((1, N)), np.zeros((1, N))
    S1[0, 0] = S2[0, 0] = 1.0
    W = np.eye(1) * 100.0
    P0 = np.eye(N) * 1e6
    p = make_pair(0, 1, 0, [(np.ones(1), S1, np.zeros(1), S1, W), (np.zeros(1), S2, np.zeros(1), S2, W)], P0, P0)
    assert p.worst([1, 0])[0] < 1e-5 and p.worst([0, 1])[0] < 1e-5
    assert p.worst([1, 1])[0] > 45


def test_separation_never_falls_when_evidence_is_added():
    p = random_pairs(np.random.default_rng(5), 5, 1)[0]
    n = np.zeros(5)
    last = 0.0
    for k in (0, 3, 3, 1, 4, 2):
        n[k] += 1
        value = p.worst(n)[0]
        assert value >= last - 1e-9
        last = value


def test_proposal_cannot_authorise_itself():
    assert Proposal("x", "", 0.0, 1.0).authorised is False
    with pytest.raises(ValueError):
        Proposal("x", "", 0.0, 1.0, authorised=True)


def test_envelope_removes_hot_experiments():
    q, anchor, _ = study.commissioned(101, CFG)
    machine, _ = study.episode(q, "healthy", 101, 0)
    data, context, belief = Q.passive_phase(machine, anchor, CFG)
    setups = [Setup(e, context) for e in menu()]
    assert screen(setups, anchor.base, belief, Envelope()).sum() > 15
    tight = screen(setups, anchor.base, belief, Envelope(speed_rad_s=anchor.duty * 1.05))
    names = [e.name for e, ok in zip(menu(), tight) if not ok]
    assert "speed +10%, 1 min" in names and "speed dither 15%" in names and "standstill zero" not in names


def test_investigation_is_deterministic():
    out = []
    for _ in range(2):
        q, anchor, _ = study.commissioned(102, CFG)
        machine, _ = study.episode(q, "magnet", 102, 5)
        start = Q.passive_phase(machine, anchor, CFG)
        r = Q.investigate(Q.Witness(), machine, anchor, CFG, menu(), start)
        out.append((r["cause"], r["cost"], [t["name"] for t in r["trace"]]))
    assert out[0] == out[1]
    assert out[0][0] == frozenset({"magnet"})


def test_commissioning_measures_the_magnet_temperature_law():
    """The defect of round 1: this machine is a third above the nominal coefficient."""
    q, anchor, _ = study.commissioned(3039, CFG)
    assert q["kb"] > 1.3 * .0015
    assert anchor.base[10] == pytest.approx(q["kb"], rel=.1)


def test_warning_when_normal_duty_overheats():
    out = {}
    for scenario in ("healthy", "friction + new load"):
        q, anchor, _ = study.commissioned(3036, CFG)
        machine, _ = study.episode(q, scenario, 3036, list(study.SCENARIOS).index(scenario))
        _, context, belief = Q.passive_phase(machine, anchor, CFG)
        out[scenario] = duty_warning(anchor.base, belief, context, Envelope())[0]
    assert out == {"healthy": False, "friction + new load": True}


def test_screen_allows_for_an_encoder_that_reads_low():
    """Near the limit, a speed step passes a screen that trusts the encoder and fails the default one."""
    q, anchor, _ = study.commissioned(101, CFG)
    machine, _ = study.episode(q, "healthy", 101, 0)
    _, context, belief = Q.passive_phase(machine, anchor, CFG)
    setups = [Setup(e, context) for e in menu()]
    fast = [e.name for e in menu()].index("speed +10%, 1 min")
    limit = dict(winding_c=500.0, current_a=50.0, voltage_v=100.0, speed_rad_s=anchor.duty * 1.18)
    assert screen(setups, anchor.base, belief, Envelope(**limit, encoder_margin=0.0), floor=.05)[fast]
    assert not screen(setups, anchor.base, belief, Envelope(**limit), floor=.05)[fast]
