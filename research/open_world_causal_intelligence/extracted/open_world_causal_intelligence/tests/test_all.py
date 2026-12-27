import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from openw import faults, policy as Q, worlds_study  # noqa: E402
from openw import baselines as B  # noqa: E402
from openw.evidence import Data, Engine, marginalise  # noqa: E402
from openw.laws import DIM, build  # noqa: E402
from openw.physics import covariance  # noqa: E402
from openw.safety import Envelope  # noqa: E402
from openw.world_b import MachineB  # noqa: E402
from openw.worlds import Machine  # noqa: E402
from seek import study  # noqa: E402
from seek.plant import Machine as OldMachine  # noqa: E402

CFG = json.loads((ROOT / "configs/noise.json").read_text())
MENU = {e.name: e for e in Q.menu()}


@pytest.fixture(scope="module")
def case():
    return worlds_study.commissioned(101, CFG)


def test_world_a_without_hooks_is_the_old_plant(case):
    q, anchor, _, _ = case
    n = next(k for k, f in enumerate(faults.KNOWN) if f.name == "magnet")
    old, _ = study.episode(q, "magnet", 101, n)
    new, _ = faults.episode(q, faults.KNOWN[n], 101, n)
    assert isinstance(old, OldMachine) and isinstance(new, Machine)
    for name in ("speed dither 5%", "idle coast-down", "standstill zero"):
        a, b = old.execute(MENU[name]), new.execute(MENU[name])
        for k in ("i", "V", "w", "Th"):
            np.testing.assert_allclose(a[k], b[k], rtol=1e-9)


@pytest.mark.parametrize("cls", [Machine, MachineB])
def test_energy_balance(case, cls):
    """supply = heat to the air + shaft work + lost friction + change of stored energy, to 1 %."""
    m = cls(case[0], np.random.default_rng(0), warm=True)
    if cls is Machine:
        m.p = np.array(m.p, float)
        m.p[13], m.p[14] = 1.0, 0.0  # ripple heating and iron heating come from the inverter, outside the d.c. book
    m._segment(0, True, np.full(5, 10.0), np.ones(5), np.zeros(5))
    p, before, e0, b0 = np.array(m.p, float), m.state.copy(), m.energy, m.book.copy()
    n = 60
    m._segment(0, True, np.full(n, 10.0), np.where(np.arange(n) < 30, 1.0, .9), np.zeros(n))
    after, J, Ch, Cw = m.state, p[3] + p[18], p[8], p[9]
    stored = .5 * J * (after[1] ** 2 - before[1] ** 2) + Cw * (after[2] - before[2]) + Ch * (after[3] - before[3])
    if cls is MachineB:
        stored += .35 * Cw * (after[7] - before[7])
    supply, book = m.energy - e0, m.book - b0
    assert supply == pytest.approx(stored + book[0] + book[1] + book[2] - book[3], rel=.01)


def test_marginal_evidence_equals_direct_gaussian(case):
    q, anchor, _, _ = case
    e = Engine(anchor, CFG)
    m, _ = faults.episode(q, faults.KNOWN[0], 101, 0)
    d, _ = Q.begin(m, anchor, CFG)
    x = e.mean.copy()
    H, g, c, n = d.normal(x, variant=0)
    M = marginalise(H, g, c, x, e.mean, e.P0)
    S, C, r = [], [], []
    for s, z in d.items:
        y0, G, A = s.linear(anchor.base, x)
        S.append(G); C.append(covariance(s, A, CFG)); r.append(z - y0)
    k = sum(map(len, r)); V = np.zeros((k, k)); a = 0
    for c_ in C:
        V[a:a + len(c_), a:a + len(c_)] = c_; a += len(c_)
    S, r = np.vstack(S), np.concatenate(r)
    V = V + S @ e.P0 @ S.T
    assert M.c == pytest.approx(r @ np.linalg.solve(V, r) + np.linalg.slogdet(V)[1], rel=1e-6)


def test_hypothesis_count_and_ids():
    labels = build(True)
    assert len(labels) == 663
    assert len(build(False)) < len(labels)


def test_no_claim_while_a_rival_is_alive(case):
    q, anchor, _, _ = case
    e = Engine(anchor, CFG)
    m, _ = faults.episode(q, faults.KNOWN[0], 101, 0)
    d, _ = Q.begin(m, anchor, CFG)
    b = e.update(d)
    v = Q.claims(b, Q.SETTINGS, True, ())
    assert v["kind"] == "ambiguous" and v["live"]  # one passive window cannot clear nine components


def test_certificate_refuses_everything_that_turns_the_shaft_in_a_tight_envelope(case):
    import dataclasses
    q, anchor, _, _ = case
    e = Engine(anchor, CFG)
    m, _ = faults.episode(q, faults.KNOWN[0], 101, 0)
    d, c = Q.begin(m, anchor, CFG)
    b = e.update(d)
    st = Q.State(e, Q.menu(), c, b, d, dataclasses.replace(Envelope(), speed_rad_s=1.0), Q.SETTINGS, c["log"])
    assert not any(ok for x, ok in zip(Q.menu(), st.allowed) if x.name in ("speed dither 5%", "speed +10%, 1 min", "idle, two speeds"))


def test_held_out_families_are_not_in_development():
    dev = {f.name for f in faults.FAMILIES if f.split == "development"}
    assert not dev & {f.name for f in faults.FAMILIES if f.split == "held-out"} and len(dev) == 5


def test_folded_memory_size(case):
    assert B.Folded(Engine(case[1], CFG)).bytes() < 20000
