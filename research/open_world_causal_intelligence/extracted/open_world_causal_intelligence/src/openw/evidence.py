"""Evidence for hundreds of open and closed hypotheses from one marginal information matrix, and component exoneration.

Linear-Gaussian fact used throughout: after the healthy nuisances are integrated out, the data enter the evidence of *every*
hypothesis only through (H~, g~, c~) of the extended state. A hypothesis then costs one small solve (1 to 9 dimensions).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seek.infer import TRUST
from seek.model import I, N

from .laws import DIM, HEALTHY_VAR, LAW, M, FEATURES, build
from .physics import ALL, VARIANTS, covariance, variants

REACH = np.concatenate([TRUST, [abs(v[1]) for v in LAW.values()]])
BASE_ACTIVE = np.arange(N)
LOG2PI = np.log(2 * np.pi)


def lse(a):
    a = np.asarray(a, float)
    return -np.inf if a.size == 0 else float(np.logaddexp.reduce(a))


class Data:
    def __init__(self, base, cfg):
        self.base, self.cfg, self.items = base, cfg, []

    def add(self, setup, y):
        self.items.append((setup, setup.observed(y)))

    def normal(self, x, active=ALL, variant=None):
        """Information, gradient, cost + log det of the covariance, count. All variants at once when ``variant`` is None."""
        k = len(VARIANTS) if variant is None else 1
        H, g, c, count = np.zeros((k, DIM, DIM)), np.zeros((k, DIM)), np.zeros(k), 0
        for s, z in self.items:
            y0, S, A = s.linear(self.base, x, active)
            C = covariance(s, A, self.cfg)
            Cs = variants(s, S, C, self.cfg) if variant is None else [C] if variant == 0 else [variants(s, S, C, self.cfg)[variant]]
            r = z - y0
            for j, C in enumerate(Cs):
                L = np.linalg.cholesky(C)
                Z = np.linalg.solve(L, np.column_stack([S[:, active], r]))
                G = Z.T @ Z
                H[j][np.ix_(active, active)] += G[:-1, :-1]
                g[j, active] += G[:-1, -1]
                c[j] += G[-1, -1] + 2 * np.log(np.diag(L)).sum()
            count += len(z)
        return (H, g, c, count) if variant is None else (H[0], g[0], c[0], count)


@dataclass
class Marginal:
    """Everything the data say about departures from the commissioned machine, healthy drift integrated out."""

    H: np.ndarray
    g: np.ndarray
    c: float


def marginalise(H, g, c, x0, mean, P0):
    """Shift the expansion point to the prior mean and integrate the healthy prior N(mean, P0) of the extended state."""
    d = mean - x0
    c = c - 2 * g @ d + d @ H @ d
    g = g - H @ d
    A = np.linalg.solve(np.eye(DIM) + P0 @ H, P0)
    A = (A + A.T) / 2
    c = c - g @ A @ g + np.linalg.slogdet(np.eye(DIM) + H @ P0)[1]
    return Marginal(H - H @ A @ H, g - H @ (A @ g), float(c))


def evidence(m, labels):
    """log evidence (up to a common constant) of every label from the marginals of the noise variants."""
    out = np.empty(len(labels))
    groups = {}
    for j, h in enumerate(labels):
        groups.setdefault((h.variant, len(h.index)), []).append(j)
    for (v, k), js in groups.items():
        q = m[VARIANTS.index(v)]
        if not k:
            out[js] = -.5 * q.c
            continue
        idx = np.array([labels[j].index for j in js])
        mu, var = np.array([labels[j].mean for j in js]), np.array([labels[j].var for j in js])
        J = q.H[idx[:, :, None], idx[:, None, :]]
        Jm = np.einsum("jab,jb->ja", J, mu)
        g = q.g[idx] - Jm
        c = q.c - 2 * np.einsum("ja,ja->j", q.g[idx], mu) + np.einsum("ja,ja->j", mu, Jm)
        r = np.sqrt(var)
        B = np.eye(k) + r[:, :, None] * J * r[:, None, :]
        u = r * g
        c = c - np.einsum("ja,ja->j", u, np.linalg.solve(B, u[:, :, None])[:, :, 0]) + np.linalg.slogdet(B)[1]
        out[js] = -.5 * c
    return out


@dataclass
class Belief:
    labels: list
    log: np.ndarray  # log evidence of every label
    prob: np.ndarray
    lead: list  # refined labels, best first
    mean: dict
    cov: dict
    chi2: float
    count: int
    marginal: list

    def group(self, key):
        """Posterior mass per value of key(label)."""
        out = {}
        for h, p in zip(self.labels, self.prob):
            k = key(h)
            out[k] = out.get(k, 0.0) + p
        return dict(sorted(out.items(), key=lambda q: -q[1]))

    def open_classes(self):
        """log e-value against every class (known causes, open component): evidence of all other hypotheses over the class.

        Both sides are fixed prior mixtures, so each ratio is a non-negative martingale under its class mixture, for every
        choice of experiments that depends on past data only. A claim must reject each contradicting class on its own, so the
        true class has to be rejected for a false claim and no correction for the number of classes is needed.
        """
        keys = sorted({h.key for h in self.labels if h.key[1] is not None and h.key[1] != "anything"}, key=str)
        at = {k: n for n, k in enumerate(keys)}
        lp = np.array([h.logprior for h in self.labels])
        out = {}
        slot = np.array([at.get(h.key, -1) for h in self.labels])
        for k, n in at.items():
            inside = slot == n
            a, w = lse((self.log + lp)[inside]), np.exp(lse(lp[inside]))
            rest = lse((self.log + lp)[~inside])
            out[k] = (rest - np.log1p(-w)) - (a - np.log(w))
        return out


class Outside(Exception):
    """The model makes no prediction here."""


def safe(f, x, active, v):
    try:
        with np.errstate(all="ignore"):
            out = f(x, active, v)
        if np.isfinite(out[2]) and np.isfinite(out[0]).all():
            return out
    except (np.linalg.LinAlgError, ZeroDivisionError):
        pass
    return None, None, np.inf, 0


def usable(data, x, active):
    """Normal equations of all noise variants, or None where the model or a covariance breaks down."""
    try:
        with np.errstate(all="ignore"):
            out = data.normal(x, active)
        return out if all(np.isfinite(q).all() for q in out[:3]) else None
    except (np.linalg.LinAlgError, ZeroDivisionError):
        return None


def advance(x, new):
    return x + np.clip(new - x, -REACH, REACH)


class Engine:
    def __init__(self, anchor, cfg, open_world=True, refine=8):
        self.anchor, self.cfg, self.labels, self.k = anchor, cfg, build(open_world), refine
        self.P0 = np.diag(HEALTHY_VAR if open_world else np.concatenate([HEALTHY_VAR[:N], np.zeros(M)]))
        self.P0[:N, :N] += anchor.cov
        self.mean = np.concatenate([anchor.mean, np.zeros(M)])
        self.open = open_world
        self.x = None
        self.broken = 0  # updates with a non-finite evidence; reported, never repaired silently

    def prior(self, h):
        """Mean and covariance on the active coordinates of a label."""
        active = ALL if self.open else BASE_ACTIVE
        m, P = self.mean.copy(), self.P0.copy()
        m[h.index] += h.mean
        P[h.index, h.index] += h.var
        return active, m[active], P[np.ix_(active, active)]

    def prior_mean(self, h):
        x = self.mean.copy()
        x[h.index] += h.mean
        return x

    def broad(self, data):
        """Expansion point: joint fit with every departure allowed at its material size."""
        P = self.P0.copy()
        for h in self.labels:
            for j, mu, v in zip(h.index, h.mean, h.var):
                P[j, j] = max(P[j, j], (.5 if j >= N else 1.0) * (mu * mu + v))
        active = ALL if self.open else BASE_ACTIVE
        Q = np.linalg.inv(P[np.ix_(active, active)])
        m = self.mean[active]
        x = self.mean.copy() if self.x is None else self.x.copy()
        for _ in range(4 if self.x is None else 2):
            H, g, c, _ = safe(data.normal, x, active, 0)
            if not np.isfinite(c):  # never seen on the way in, only after an over-long step
                x = (x + self.mean) / 2
                continue
            H, g = H[np.ix_(active, active)], g[active]
            new = x.copy()
            new[active] = np.linalg.solve(H + Q, H @ x[active] + g + Q @ m)
            x = advance(x, new)
        if not np.isfinite(safe(data.normal, x, active, 0)[2]):
            x = self.mean.copy()
        self.x = x
        return x

    def refined(self, data, h, x):
        """Laplace evidence on the non-linear model."""
        active, m, P = self.prior(h)
        Q = np.linalg.inv(P)
        v = VARIANTS.index(h.variant)
        damp, keep, level = 0.0, None, np.inf
        x = x.copy()
        for it in range(24):  # damped Gauss-Newton: the coast to standstill has a kink that plain steps cannot pass
            H, g, c, n = safe(data.normal, x, active, v)
            now = c + (x[active] - m) @ Q @ (x[active] - m)
            if keep is None and not np.isfinite(now):
                raise Outside
            if now < level - 1e-9:
                gain, level = level - now, now
                Ha, ga = H[np.ix_(active, active)], g[active]
                S = np.linalg.inv(Ha + Q)
                keep = Ha, S, c, n, x
                target = Ha @ x[active] + ga + Q @ m
                damp = damp / 8 if damp > 1e-3 else 0.0
                if gain < .02:
                    break
            else:
                damp = max(8 * damp, .02)
                if damp > 1e4:
                    break
            Ha, S, _, _, x0 = keep
            if damp:
                D = damp * np.diag(np.diag(Ha + Q))
                step = np.linalg.solve(Ha + Q + D, target - (Ha + Q) @ x0[active])
            else:
                step = S @ target - x0[active]
                if np.max(np.abs(step) / np.sqrt(np.diag(S))) < .1:
                    break
            new = x0.copy()
            new[active] += step
            x = advance(x0, new)
        Ha, S, c, n, x = keep
        d = x[active] - m
        fit = c + d @ Q @ d
        cov = np.zeros((DIM, DIM))
        cov[np.ix_(active, active)] = (S + S.T) / 2
        return -.5 * (fit + np.linalg.slogdet(np.eye(len(m)) + Ha @ P)[1]), x, cov, fit, n

    def start(self, h, marginal, x0):
        """Linear estimate of the extended state under a label, used to start its refinement."""
        x = self.mean.copy()
        q = marginal[VARIANTS.index(h.variant)]
        if len(h.index):
            J = q.H[np.ix_(h.index, h.index)]
            f = h.mean + np.linalg.solve(np.eye(len(h.mean)) + h.var[:, None] * J, h.var * (q.g[h.index] - J @ h.mean))
            x[h.index] += f
        return x

    def update(self, data, refine=True):
        x0 = self.broad(data)
        active = ALL if self.open else BASE_ACTIVE
        out = usable(data, x0, active)
        if out is None:
            self.x = x0 = self.mean.copy()
            out = data.normal(x0, active)
        H, g, c, n = out
        marg = [marginalise(H[v], g[v], c[v], x0, self.mean, self.P0) for v in range(len(VARIANTS))]
        log = evidence(marg, self.labels)
        lp = np.array([h.logprior for h in self.labels])
        mean, cov, chis, lead = {}, {}, {}, []
        if refine:
            post = log + lp
            chosen = list(np.argsort(-post)[:self.k])
            for comp in {h.key for h in self.labels}:  # the best label of every class that is still alive
                js = [j for j, h in enumerate(self.labels) if h.key == comp]
                j = max(js, key=lambda q: post[q])
                if j not in chosen and post[j] > post[chosen[0]] - 9 and log[j] > log[chosen[0]] - 6:
                    chosen.append(j)
            chosen = sorted(chosen, key=lambda j: -post[j])[:self.k + 8]
            # the linear screen is unreliable far from its expansion point: never dismiss 'healthy' or a single known cause by it
            for comp in {h.key for h in self.labels if len(h.known) <= 1 and h.key[1] is None}:
                js = [j for j, h in enumerate(self.labels) if h.key == comp]
                if not any(j in chosen for j in js):
                    chosen.append(max(js, key=lambda q: post[q]))
            shifts = {}
            for j in chosen:
                try:
                    value, x, C, fit, _ = self.refined(data, self.labels[j], self.start(self.labels[j], marg, x0))
                except Outside:  # the linear estimate is outside the model: start from the prior mean instead
                    value = -np.inf
                if value < log[j] - 3 or value < -1e300 or shifts and value < max(shifts[k] + log[k] for k in shifts) - 8:
                    try:  # poor fit: a second start guards against a local optimum
                        again = self.refined(data, self.labels[j], self.prior_mean(self.labels[j]))
                        if again[0] > value:
                            value, x, C, fit, _ = again
                    except Outside:
                        pass
                if not np.isfinite(value):
                    continue
                shifts[j] = value - log[j]
                mean[j], cov[j], chis[j] = x, C, fit
            for j in shifts:
                log[j] += shifts[j]
            if shifts:  # screen the others a second time from the best fit; a class is dismissed only if both screens dismiss it
                xb = mean[max(shifts, key=lambda j: log[j])]
                out = usable(data, xb, active)
                H, g, c, _ = out if out is not None else data.normal(x0, active)
                if out is None:
                    xb = x0
                second = evidence([marginalise(H[v], g[v], c[v], xb, self.mean, self.P0) for v in range(len(VARIANTS))], self.labels)
                other = np.array([j not in shifts for j in range(len(log))])
                log[other] = np.maximum(log[other], second[other])
                late = [j for j in np.argsort(-(log + lp))[:4] if other[j]]
                for j in late:
                    try:
                        value, x, C, fit, _ = self.refined(data, self.labels[j], self.start(self.labels[j], marg, x0))
                        log[j], mean[j], cov[j], chis[j] = value, x, C, fit
                    except Outside:
                        pass
        self.broken += not np.isfinite(log).all()
        post = log + lp
        prob = np.exp(post - lse(post))
        lead = sorted(mean, key=lambda j: -post[j])
        nominal = [chis[j] for j in lead if self.labels[j].variant == "nominal"]
        return Belief(self.labels, log, prob, lead, mean, cov, min(nominal) if nominal else np.nan, n, marg)
