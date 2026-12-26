"""Hypotheses, commissioning and Bayesian comparison. Shared unchanged by every policy.

A hypothesis fixes the prior of the parameter vector: healthy tolerances everywhere, plus a shifted and widened
prior for each fault it contains. Unknown load is a wide nuisance in every hypothesis. Evidence is Laplace's
approximation at the posterior mode, so a hypothesis pays for flexibility it does not need.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.special import logsumexp

from .model import I, LOAD0, N, THETA, Setup, noise_covariance

# mode: (parameter, design size in model coordinates, prior odds against healthy). The odds are deliberately high: an
# investigation starts because someone asked, and "healthy" must be earned by evidence instead of by a low base rate.
MODES = {
    "resistance": ("R", np.log(1.25), .08), "magnet": ("K", np.log(.90), .08), "friction": ("friction", np.log(1.8), .08),
    "cooling": ("Gha", np.log(.62), .08), "current offset+": ("oi", .20, .04), "current offset-": ("oi", -.20, .04),
    "current gain+": ("gi", .08, .04), "current gain-": ("gi", -.08, .04), "encoder scale+": ("gw", .06, .04),
    "encoder scale-": ("gw", -.06, .04), "thermistor+": ("bT", 6.0, .04), "thermistor-": ("bT", -6.0, .04),
    "warm surroundings": ("env", 6.0, .15),
}
CAUSE = {m: m.rstrip("+-") for m in MODES}
BENIGN = ("warm surroundings",)
FAULTS = tuple(dict.fromkeys(c for c in CAUSE.values() if c not in BENIGN))


def cause_set(label):
    return frozenset(CAUSE[m] for m in label if CAUSE[m] not in BENIGN)


LABELS = [()] + [(m,) for m in MODES] + [c for c in combinations(MODES, 2) if MODES[c[0]][0] != MODES[c[1]][0]]
CLASS = [cause_set(label) for label in LABELS]
LOG_PRIOR = np.array([sum(np.log(MODES[m][2]) for m in label) for label in LABELS])
LOG_PRIOR -= logsumexp(LOG_PRIOR)

TOLERANCE = np.zeros(N)  # allowed healthy change since commissioning, one standard deviation
for _k, _v in dict(R=.02, K=.01, friction=.08, viscous=.05, J=.01, Gwh=.05, Gha=.05, Ch=.03, Cw=.03, oi=.015, gi=.006,
                   gw=.003, bT=.5, env=1.0, load=.03, kappa=.6, JL=.2).items():
    TOLERANCE[I[_k]] = _v
CENTER = np.zeros(N)
CENTER[I["load"]], CENTER[I["kappa"]] = LOAD0, 1.0
TRUST = np.full(N, .25)  # largest Gauss-Newton move per step
for _k, _v in dict(friction=.35, oi=.15, gi=.05, gw=.04, bT=4.0, env=4.0, load=.04, kappa=.6, JL=.3).items():
    TRUST[I[_k]] = _v
WIDTH = 0.4  # fault sizes are spread by 40 % of the design size


@dataclass
class Anchor:
    """Commissioned machine: base parameters plus covariance of what commissioning left uncertain."""

    base: np.ndarray
    cov: np.ndarray
    duty: float
    mean: np.ndarray = field(default_factory=lambda: CENTER.copy())
    labels: tuple = tuple(range(len(LABELS)))

    def without_friction_baseline(self):
        """After re-greasing or a bearing change: friction has no valid reference, so it cannot be judged either."""
        cov = self.cov.copy()
        cov[I["friction"], I["friction"]] += .5**2
        cov[I["viscous"], I["viscous"]] += .3**2
        keep = tuple(j for j in range(len(LABELS)) if "friction" not in LABELS[j])
        return Anchor(self.base, cov, self.duty, self.mean, keep)

    def prior(self, label):
        m, P = self.mean.copy(), self.cov + np.diag(TOLERANCE**2)
        for mode in label:
            name, size, _ = MODES[mode]
            m[I[name]] += size
            P[I[name], I[name]] += (WIDTH * size) ** 2
        return m, P


class Data:
    """Executed experiments of one episode."""

    def __init__(self, base, cfg, correlated=True):
        self.base, self.cfg, self.correlated = base, cfg, correlated
        self.items = []

    def add(self, setup, y):
        self.items.append((setup, setup.observed(y)))

    def normal(self, theta, items=None):
        """Gauss-Newton information, gradient and cost of all data at ``theta``."""
        H, g, cost, count = np.zeros((N, N)), np.zeros(N), 0.0, 0
        for s, z in items or self.items:
            y0, S, A = s.linear(self.base, theta)
            r = z - y0
            W = np.linalg.inv(noise_covariance(s, A, self.cfg, self.correlated))
            H += S.T @ W @ S
            g += S.T @ (W @ r)
            cost += r @ W @ r
            count += len(r)
        return H, g, cost, count


def solve(H, g, theta, m0, P0):
    """One Gauss-Newton step with a Gaussian prior; returns mode, covariance."""
    Q = np.linalg.inv(P0)
    P = np.linalg.inv(H + Q)
    return P @ (H @ theta + g + Q @ m0), P, Q


@dataclass
class Belief:
    index: list  # positions in LABELS
    prob: np.ndarray
    mean: list
    cov: list
    chi2: float
    count: int

    def classes(self):
        out = {}
        for j, p in zip(self.index, self.prob):
            out[CLASS[j]] = out.get(CLASS[j], 0.0) + p
        return dict(sorted(out.items(), key=lambda q: -q[1]))


def advance(t, new):
    return t + np.clip(new - t, -TRUST, TRUST)


def compare(data, anchor, keep=10, steps=6, labels=None):
    """Posterior over hypotheses: linear screening of all labels, then refinement of the leading ones."""
    labels = anchor.labels if labels is None else labels
    theta = anchor.mean.copy()
    broad = anchor.prior(())[1]
    for name, size, _ in MODES.values():
        broad[I[name], I[name]] = max(broad[I[name], I[name]], size * size)
    for _ in range(4):
        H, g, cost, _n = data.normal(theta)
        theta = advance(theta, solve(H, g, theta, anchor.mean, broad)[0])
    H, g, cost, _n = data.normal(theta)
    score = {}
    for j in labels:
        m0, P0 = anchor.prior(LABELS[j])
        m, P, Q = solve(H, g, theta, m0, P0)
        d = m - theta
        fit = cost - 2 * g @ d + d @ H @ d + (m - m0) @ Q @ (m - m0)
        score[j] = LOG_PRIOR[j] - .5 * (fit + np.linalg.slogdet(np.eye(N) + H @ P0)[1])
    best = sorted(score, key=score.get, reverse=True)[:keep]
    logs, means, covs, chis = [], [], [], []
    for j in best:
        m0, P0 = anchor.prior(LABELS[j])
        t = advance(theta, solve(H, g, theta, m0, P0)[0])
        for _ in range(steps):
            h, k, c, n = data.normal(t)
            new, P, Q = solve(h, k, t, m0, P0)
            move = np.max(np.abs(new - t) / np.sqrt(np.diag(P)))
            t = advance(t, new)
            if move < .05:
                break
        h, k, c, n = data.normal(t)
        P = np.linalg.inv(h + Q)
        fit = c + (t - m0) @ Q @ (t - m0)
        logs.append(LOG_PRIOR[j] - .5 * (fit + np.linalg.slogdet(np.eye(N) + h @ P0)[1]))
        means.append(t), covs.append((P + P.T) / 2), chis.append(fit)
    logs = np.array(logs)
    prob = np.exp(logs - logsumexp(logs))
    order = np.argsort(-prob)
    return Belief([best[o] for o in order], prob[order], [means[o] for o in order], [covs[o] for o in order],
                  float(min(chis)), n)


NOMINAL = dict(R=.9, K=.052, tc=.0088, b=2.5e-5, J=2e-4, Gwh=1 / 1.2, Gha=1 / 3, Ch=180.0, Cw=40.0, alpha=.0039, kb=.0015,
               eta=.85, JL=2e-4)
COMMISSION_SD = dict(R=.15, K=.12, friction=.4, viscous=.4, J=.25, Gwh=.25, Gha=.2, Ch=.25, Cw=.25, oi=.05, gi=.02, gw=.01,
                     bT=1.0, env=1.0, load=.03, kappa=1.0, JL=.4)


def commission(machine, experiments, cfg, duty):
    """Identify a healthy machine from a declared commissioning programme that includes reference instruments."""
    base = np.array(list(NOMINAL.values()))
    data = Data(base, cfg)
    context = dict(duty=duty, Ta=machine.ambient, Th=machine.ambient, gap=0.0)
    for e in experiments:
        run(machine, e, context, data)
    P0 = np.diag([(cfg["kb_sd"] if k == "kb" else COMMISSION_SD[k]) ** 2 for k in THETA])
    theta = CENTER.copy()
    for _ in range(12):
        H, g, cost, n = data.normal(theta)
        new, P, Q = solve(H, g, theta, CENTER, P0)
        theta = theta + np.clip(new - theta, -.15, .15)
    new = base.copy()
    for k, name in enumerate(("R", "K", "tc", "b", "J", "Gwh", "Gha", "Ch", "Cw")):
        shift = theta[I["friction"]] if name == "tc" else theta[I["friction"]] + theta[I["viscous"]] if name == "b" else theta[I[name]]
        new[k] *= np.exp(shift)
    new[12] *= np.exp(theta[I["JL"]])
    new[10] *= np.exp(theta[I["kb"]])
    mean = np.zeros(N)
    for name in ("oi", "gi", "gw", "bT"):
        mean[I[name]] = theta[I[name]]
    mean[I["load"]], mean[I["kappa"]] = LOAD0, 1.0
    for name in ("env", "load", "kappa", "JL"):  # properties of the day, not of the machine
        P[I[name], :] = P[:, I[name]] = 0
    return Anchor(new, (P + P.T) / 2, duty, mean), cost / n, data, theta


def run(machine, e, context, data):
    """Execute, record, and update what is known about the thermal start condition of the next experiment."""
    y = machine.execute(e)
    data.add(Setup(e, context, y), y)
    context["Th"], context["Ta"] = float(y["Th"][-1]), y["Ta"]
    _, end = Setup(e, context, y).predict(data.base, CENTER if "theta" not in context else context["theta"])
    i = y["i"][-3:].mean() if e.kind == 0 else 0.0
    if e.kind == 0:
        if e.coupled:
            context["amps"] = float(y["i"].mean())
        context["gap"] = float(data.base[0] * 1.05 * i * i / data.base[5])
    else:
        context["gap"] *= float(np.exp(-e.seconds / 45.0))
    return y
