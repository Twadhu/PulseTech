"""Witness-cut planning: the cheapest set of experiments that separates every relevant pair of hypotheses.

For hypotheses a, b with current modes m_a, m_b and covariances P_a, P_b, a *witness* is a pair of parameter vectors,
one per hypothesis. For a plan U the least separation over all witnesses is

    D_ab(U) = min over (p, q) of  2 |p|^2_{P_a^-1} + 2 |q|^2_{P_b^-1} + sum_{u in U} n_u | h_u(m_a + p) - h_u(m_b + q) |^2_{N_u^-1}

(h linearised at the modes). Two facts are used:
  * D_ab(U) is the Mahalanobis separation of the two predictive laws with averaged covariance, so the pairwise error
    of the Bayes test is at most sqrt(pi_a pi_b) exp(-D_ab(U) / 8);
  * for a fixed witness the sum is additive over experiments, so each witness gives one linear inequality that every
    adequate plan must satisfy.
The planner alternates a covering problem over the witnesses found so far with a search for the worst new witness.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .model import N


@dataclass
class Pair:
    a: int
    b: int
    target: float
    H: np.ndarray = field(repr=False)  # experiments x 2N x 2N
    g: np.ndarray = field(repr=False)
    c: np.ndarray = field(repr=False)
    Q: np.ndarray = field(repr=False)  # quadratic cost of leaving the modes

    def worst(self, times):
        """Least separation of a plan (number of runs per experiment) and the witness that attains it."""
        n = np.asarray(times, float)
        g = n @ self.g
        z = -np.linalg.solve(self.Q + np.tensordot(n, self.H, 1), g)
        return float(n @ self.c + g @ z), z

    def cut(self, z):
        """Separation of this witness under each experiment, and the price of moving there."""
        return np.einsum("i,uij,j->u", z, self.H, z) + 2 * self.g @ z + self.c, float(z @ self.Q @ z)


def make_pair(a, b, target, predictions, Pa, Pb):
    """predictions: per experiment (y_a, S_a, y_b, S_b, inverse noise covariance)."""
    H, g, c = [], [], []
    for ya, Sa, yb, Sb, W in predictions:
        G, d = np.hstack([Sa, -Sb]), ya - yb
        H.append(G.T @ W @ G), g.append(G.T @ (W @ d)), c.append(d @ W @ d)
    Q = np.zeros((2 * N, 2 * N))
    Q[:N, :N], Q[N:, N:] = 2 * np.linalg.inv(Pa), 2 * np.linalg.inv(Pb)
    return Pair(a, b, target, np.array(H), np.array(g), np.array(c), Q)


@dataclass
class Plan:
    times: np.ndarray  # runs of each experiment
    cost: float
    lower_bound: float
    cuts: int
    rounds: int
    proven: bool


def cover(cost, rows, rhs, repeats):
    """min cost n subject to rows n >= rhs, 0 <= n <= repeats, n integer."""
    scale = np.maximum(np.array(rhs), 1e-9)
    A = np.minimum(np.array(rows), scale[:, None]) / scale[:, None]
    out = milp(cost, constraints=LinearConstraint(A, 1.0, np.inf), integrality=np.ones(len(cost)), bounds=Bounds(0, repeats))
    if out.x is None:
        return None, np.inf
    n = np.round(out.x)
    return n, float(cost @ n)


def plan(pairs, cost, allowed, repeats=3, max_rounds=60):
    """Exact cheapest plan within ``allowed`` that meets every pair target. Targets must be attainable."""
    index = np.flatnonzero(allowed)
    rows, rhs, bound = [], [], 0.0
    times = np.zeros(len(cost))
    for r in range(1, max_rounds + 1):
        violated = 0
        for p in pairs:
            value, z = p.worst(times)
            if value < p.target * (1 - 1e-6) - 1e-9:
                gain, price = p.cut(z)
                rows.append(np.maximum(gain[index], 0)), rhs.append(p.target - price)
                violated += 1
        if not violated:
            return Plan(times, float(cost @ times), bound, len(rows), r, True)
        n, bound = cover(cost[index], rows, rhs, repeats)
        if n is None:
            return None
        times = np.zeros(len(cost))
        times[index] = n
    return Plan(times, float(cost @ times), bound, len(rows), max_rounds, False)
