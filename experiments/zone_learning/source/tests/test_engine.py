"""The engine against an independent linear program over the whole history."""

import numpy as np
import pytest
from scipy.optimize import linprog

from zone import engine as E


def history_program(obs, cells, prior, growth, objective):
    """min objective over (h_1..h_K, f_1..f_T) subject to every constraint ever stated. None if infeasible."""
    T, n = len(obs), cells + len(obs)
    A, b = [], []

    def add(terms, bound):
        row = np.zeros(n)
        for i, v in terms:
            row[i] += v
        A.append(row)
        b.append(bound)

    for t, (c, lo, hi) in enumerate(obs):
        f = cells + t
        add([(c, 1), (f, 1)], hi)
        add([(c, -1), (f, -1)], -lo)
        add([(f, -1)], 0)
        if t:
            add([(f, -1), (f - 1, 1)], 0)
            add([(f, 1), (f - 1, -1)], growth)
        else:
            add([(f, 1)], growth)
    for c in range(cells):
        for d in range(cells):
            if c != d:
                add([(c, 1), (d, -1)], prior[c][d])
        add([(c, 1)], prior[c][c])
        add([(c, -1)], prior[c][c])
    cost = np.zeros(n)
    for i, v in objective(T):
        cost[i] += v
    r = linprog(cost, np.array(A), b, bounds=(None, None), method="highs")
    return None if r.status == 2 else round(r.fun)


@pytest.mark.parametrize("seed", range(25))
def test_zone_is_the_exact_feasible_set(seed):
    rng = np.random.default_rng(seed)
    cells, growth = 3, int(rng.integers(5, 60))
    prior = np.full((cells, cells), 80)
    D = E.fresh_zone(2 + cells)
    n = 2 + cells
    for c in range(cells):
        D[2 + c, 0] = D[0, 2 + c] = 80
        for d in range(cells):
            if c != d:
                D[2 + c, 2 + d] = 80
    E.close(D, n)
    truth_h, f, kept = rng.integers(-35, 35, cells), 0, []
    for _ in range(9):
        E.elapse(D, n, growth)
        f += int(rng.integers(0, growth))
        c = int(rng.integers(cells))
        y = int(truth_h[c] + f + rng.integers(-10, 11))
        if rng.random() < 0.15:
            y += int(rng.integers(-150, 150))  # a lie the zone may have to refuse
        trial = kept + [(c, y - 10, y + 10)]
        feasible = history_program(trial, cells, prior, growth, lambda T: []) is not None
        assert E.observe(D, n, c, y - 10, y + 10) == feasible
        if not feasible:
            return  # refusal leaves an elapsed zone, which the simple program below does not describe
        kept = trial
        last = lambda T: cells + T - 1  # noqa: E731
        assert -D[0, 1] == history_program(kept, cells, prior, growth, lambda T: [(last(T), 1)])
        assert -D[1, 0] == history_program(kept, cells, prior, growth, lambda T: [(last(T), -1)])
        for k in range(cells):
            assert -D[2 + k, 0] == history_program(kept, cells, prior, growth, lambda T, k=k: [(k, 1)])
            assert -D[0, 2 + k] == history_program(kept, cells, prior, growth, lambda T, k=k: [(k, -1)])


def random_run(rng, steps, eps=10, cells=4, shift=0, growth=E.INF):
    n = 2 + cells
    D = E.fresh_zone(n)
    for c in range(cells):
        D[2 + c, 0] = D[0, 2 + c] = 400
        for d in range(cells):
            if c != d:
                D[2 + c, 2 + d] = 800
    E.close(D, n)
    h, f, trace = rng.integers(-100, 100, cells), 0, []
    for _ in range(steps):
        E.elapse(D, n, growth)
        f += int(rng.integers(0, 8))
        c = int(rng.integers(cells))
        y = int(h[c] + f + rng.integers(-eps, eps + 1))
        assert E.observe(D, n, c, y - eps - shift, y + eps + shift)
        trace.append((D.copy(), h, f, c, y))
    return trace


def test_truth_is_never_excluded_and_knowledge_never_decays():
    for seed in range(20):
        old = None
        for D, h, f, _, _ in random_run(np.random.default_rng(seed), 60):
            assert -D[0, 1] <= f <= D[1, 0]
            g = D[2:, 0] + D[0, 2:]
            assert (-D[2:, 0] <= h).all() and (h <= D[0, 2:]).all()
            assert old is None or (g <= old).all()  # interval widths are a common Lyapunov function
            old = g


def test_matrix_stays_closed():
    for D, *_ in random_run(np.random.default_rng(3), 80):
        again = D.copy()
        E.close(again, len(D))
        assert (again == D).all()


def test_bracket_bound():
    """base, new context, base: the new level is known to 6 eps + base width + growth in between."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        n, eps = 4, 10
        D = E.fresh_zone(n)
        D[2, 0] = D[0, 2] = 15
        D[3, 0] = D[0, 3] = 5000
        D[2, 3] = D[3, 2] = 5015
        E.close(D, n)
        base, new, f = int(rng.integers(-15, 16)), int(rng.integers(-300, 300)), np.sort(rng.integers(0, 200, 3))
        for c, h, now in ((0, base, f[0]), (1, new, f[1]), (0, base, f[2])):
            E.elapse(D, n, E.INF)
            y = int(h + now + rng.integers(-eps, eps + 1))
            assert E.observe(D, n, c, y - eps, y + eps)
        assert D[3, 0] + D[0, 3] <= 4 * eps + 2 * eps + 2 * 15 + (f[2] - f[0])


def test_retained_leak_keeps_closure_and_forget_keeps_healthy_knowledge():
    D = random_run(np.random.default_rng(1), 30)[-1][0]
    healthy = D[np.ix_([0, 2, 3, 4, 5], [0, 2, 3, 4, 5])].copy()
    E.forget_fault(D, len(D))
    again = D.copy()
    E.close(again, len(D))
    assert (again == D).all() and D[0, 1] == 0
    assert (D[np.ix_([0, 2, 3, 4, 5], [0, 2, 3, 4, 5])] == healthy).all()


def test_values_fit_int16():
    assert 2 * E.INF < 2**16 and E.INF < 2**15
    assert max(np.abs(D).max() for D, *_ in random_run(np.random.default_rng(2), 60)) < 2**15


def test_bounded_influence_of_a_uniformly_wrong_bound():
    """If every stated bound is loosened by delta, no certified entry moves by more than 2 K delta."""
    for seed in range(10):
        a = random_run(np.random.default_rng(seed), 40)
        b = random_run(np.random.default_rng(seed), 40, shift=3)
        for (D, *_), (E2, *_) in zip(a, b, strict=True):
            finite = (D < E.INF) & (E2 < E.INF)
            assert (E2 >= D).all() and (E2 - D)[finite].max() <= 2 * 4 * 3


def test_detection_bound():
    for seed in range(20):
        for D, h, f, c, _ in random_run(np.random.default_rng(seed), 40):
            width = D[2 + c, 0] + D[0, 2 + c]
            assert -D[0, 1] >= f - 2 * 10 - width


def test_one_accepted_outlier_is_permanent():
    """The strongest counterexample: a single reading below its bound poisons the healthy level for good."""
    D = E.fresh_zone(3)
    D[2, 0] = D[0, 2] = 100
    E.close(D, 3)
    E.elapse(D, 3, E.INF)
    assert E.observe(D, 3, 0, -60, -40)  # truth is 0 with |e| <= 10; this reading is wrong by 50
    for _ in range(200):
        E.elapse(D, 3, E.INF)
        assert E.observe(D, 3, 0, -10, 10)
    assert -D[0, 1] >= 30  # a fault of zero is "proven" to exceed 30, and no healthy data can undo it
