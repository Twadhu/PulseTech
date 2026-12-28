"""Rivals and ablations. Thresholds are calibrated on development seeds with healthy and known-fault episodes only."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from seek.infer import CAUSE, MODES
from seek.model import I, N

from .evidence import Data, Marginal, advance, evidence, marginalise
from .laws import DIM, FI, HOME, LAW, M
from .physics import VARIANTS, covariance, variants
from .policy import Falsify, State, claims, divergence

PARAM = {MODES[m][0]: CAUSE[m] for m in MODES}  # R -> resistance ...
MODES_OF = {I[p]: p for p in PARAM}


def misfit(data, x, mean, P0):
    """Standardised chi-square of the data at x, healthy or not: the usual goodness-of-fit statistic."""
    chi, n = 0.0, 0
    for s, z in data.items:
        y0, S, A = s.linear(data.base, x)
        r = z - y0
        chi += r @ np.linalg.solve(covariance(s, A, data.cfg), r)
        n += len(r)
    return (chi - n) / np.sqrt(2 * n)


def healthy_marginal(engine, data):
    x = engine.mean.copy()
    H, g, c, n = data.normal(x, variant=0)
    return marginalise(H, g, c, x, engine.mean, engine.P0), n


def gain(m, F):
    F = list(F)
    J = m.H[np.ix_(F, F)] + 1e-9 * np.eye(len(F))
    f = np.linalg.solve(J, m.g[F])
    return float(m.g[F] @ f), f


def verdict_of(known, extra, comps, kind, **k):
    return dict(kind=kind, top=(frozenset(known), extra), components=frozenset(comps), p=1.0, law=k.get("law"), live=[], against={}, unverified=[])


def refit(engine, data, F, rounds=4):
    """Gauss-Newton for the parameters F (free) and the healthy tolerances (prior); returns the goodness of fit there."""
    x, P = engine.mean.copy(), engine.P0.copy()
    for j in F:
        P[j, j] += .25
    best = np.inf
    for _ in range(rounds):
        H, g, _, _ = data.normal(x, variant=0)
        x = np.clip(x + np.linalg.solve(np.eye(DIM) + P @ H, P @ g + engine.mean - x), engine.mean - .7, engine.mean + .7)
        try:
            best = min(best, misfit(data, x, engine.mean, engine.P0))
        except (np.linalg.LinAlgError, ZeroDivisionError):
            break
    return best


def residual_bank(engine, data, detect, reject):
    """Classical residual-based diagnosis: alarm on the largest likelihood ratio, isolate by the best single or double known
    fault (BIC penalty), re-estimate that fault and reject the diagnosis if the residuals still do not fit."""
    m, n = healthy_marginal(engine, data)
    single = {p: gain(m, [I[p]])[0] for p in PARAM}
    stat = max(single[p] for p in PARAM if p != "env")
    ranked = [((I[p],), t - np.log(n)) for p, t in single.items()]
    ranked += [((I[a], I[b]), gain(m, [I[a], I[b]])[0] - 2 * np.log(n)) for a, b in combinations(PARAM, 2)]
    F = max(ranked, key=lambda q: q[1])[0]
    fit = refit(engine, data, F)
    if stat < detect:
        return verdict_of((), None, (), "healthy"), stat, fit
    if fit > reject:
        return verdict_of((), None, (), "outside"), stat, fit
    known = [PARAM[MODES_OF[j]] for j in F if MODES_OF[j] != "env"]
    if not known:
        return verdict_of((), None, (), "healthy"), stat, fit
    return verdict_of(known, None, (HOME[c] for c in known), "known"), stat, fit


def sparse_identification(engine, data, terms=3):
    """Forward selection with the Bayesian information criterion over all physical terms (known parameters and open laws)."""
    m, n = healthy_marginal(engine, data)
    pool = {I[p]: ("known", c) for p, c in PARAM.items()} | {FI[k]: ("open", k) for k in LAW}
    chosen, value = [], 0.0
    while len(chosen) < terms:
        t, j = max((gain(m, chosen + [j])[0], j) for j in pool if j not in chosen)
        if t - value < np.log(n):
            break
        chosen, value = chosen + [j], t
    known = {pool[j][1] for j in chosen if pool[j][0] == "known" and pool[j][1] != "warm surroundings"}
    laws = [pool[j][1] for j in chosen if pool[j][0] == "open"]
    comps = {HOME[c] for c in known} | {LAW[k][0] for k in laws}
    if not comps:
        return verdict_of((), None, (), "healthy")
    if not laws:
        return verdict_of(known, None, comps, "known")
    return verdict_of(known, LAW[laws[0]][0], comps, "open", law=laws[0])


def change_detector(engine, data):
    """Sequential generalised likelihood ratio against the commissioned machine. Statistic after every experiment."""
    out = []
    for k in range(1, len(data.items) + 1):
        d = Data(data.base, data.cfg)
        d.items = data.items[:k]
        m, _ = healthy_marginal(engine, d)
        out.append(max(gain(m, [j])[0] for j in [*(I[p] for p in PARAM if p != "env"), *FI.values()]))
    return out


class LookAhead(Falsify):
    """Ablation: value the best pair among the eight most promising experiments, run the better half first."""

    name = "look-ahead"

    def choose(self, st):
        v = self.values(st)
        goals = self.targets(st)
        ok = np.flatnonzero(st.allowed)
        if not goals or len(ok) < 2:
            return super().choose(st)
        slots = sorted({g[1] for g in goals} | {g[2] for g in goals}, key=lambda j: st.belief.lead.index(j))
        at = {j: k for k, j in enumerate(slots)}
        base, b = st.engine.anchor.base, st.belief
        parts = []
        for s in st.setups:
            _, S, A = s.linear(base, b.mean[slots[0]])
            Cs = variants(s, S, covariance(s, A, st.engine.cfg), st.engine.cfg)
            parts.append((S, [(s.predict(base, b.mean[j])[0], Cs[VARIANTS.index(b.labels[j].variant)]) for j in slots]))
        single = np.array([[divergence((parts[u][1][at[a]][0], parts[u][1][at[a]][1] + parts[u][0] @ b.cov[a] @ parts[u][0].T),
                                       (parts[u][1][at[r]][0], parts[u][1][at[r]][1] + parts[u][0] @ b.cov[r] @ parts[u][0].T)) for _, a, r, _ in goals] for u in ok])
        short = set(np.argsort(-(v[ok] / st.cost[ok]))[:5]) | {int(np.argmax(single[:, g] / st.cost[ok])) for g in range(len(goals))}
        short = sorted(short)[:8]
        best = (0.0, None)
        for x in short:
            best = max(best, (v[ok[x]] / st.cost[ok[x]], int(ok[x])), key=lambda q: q[0])
        for x, y in combinations(short, 2):
            u, w = ok[x], ok[y]
            S = np.vstack([parts[u][0], parts[w][0]])
            law = {}
            for j in slots:
                (m1, C1), (m2, C2) = parts[u][1][at[j]], parts[w][1][at[j]]
                C = np.zeros((len(S), len(S)))
                C[:len(m1), :len(m1)], C[len(m1):, len(m1):] = C1, C2
                law[j] = (np.concatenate([m1, m2]), C + S @ b.cov[j] @ S.T)
            value = sum(q * min(divergence(law[a], law[r]), 1.5 * gap) / gap for q, a, r, gap in goals) / (st.cost[u] + st.cost[w])
            if value > best[0]:
                best = (value, int(u if v[u] / st.cost[u] >= v[w] / st.cost[w] else w))
        return best[1]


def safe_all(d, x):
    try:
        out = d.normal(x)
        return out if np.isfinite(out[2]).all() else None
    except (np.linalg.LinAlgError, ZeroDivisionError):
        return None


class Folded:
    """Bounded memory: every experiment is linearised once at the current estimate and added to one matrix per noise variant."""

    def __init__(self, engine):
        self.e, k = engine, len(VARIANTS)
        self.H, self.g, self.c = np.zeros((k, DIM, DIM)), np.zeros((k, DIM)), np.zeros(k)
        self.x = engine.mean.copy()

    def bytes(self):
        return 4 * len(VARIANTS) * (DIM * (DIM + 1) // 2 + DIM + 1)

    def fold(self, setup, z):
        d = Data(self.e.anchor.base, self.e.cfg)
        d.items = [(setup, z)]
        x, wide = self.x, self.e.P0 + np.diag(self.reach())
        out = safe_all(d, x)
        if out is None:
            x = self.e.mean.copy()
            out = d.normal(x)
        for _ in range(3):  # the new data may move the expansion point, the old ones are already folded
            H, g = out[0][0], out[1][0]
            new = advance(x, np.linalg.solve(np.eye(DIM) + wide @ (self.H[0] + H), self.e.mean + wide @ (self.g[0] + g + H @ x)))
            trial = safe_all(d, new)
            if trial is None:
                break
            x, out = new, trial
        H, g, c, _ = out
        for v in range(len(self.c)):
            self.c[v] += c[v] + 2 * g[v] @ x + x @ H[v] @ x
            self.g[v] += g[v] + H[v] @ x
            self.H[v] += H[v]
        self.x = x

    def reach(self):
        out = np.zeros(DIM)
        for h in self.e.labels:
            for j, mu, v in zip(h.index, h.mean, h.var):
                out[j] = max(out[j], .5 * (mu * mu + v))
        return out

    def belief(self):
        from .evidence import Belief, lse
        zero = np.zeros(DIM)
        marg = [marginalise(self.H[v], self.g[v], self.c[v], zero, self.e.mean, self.e.P0) for v in range(len(self.c))]
        log = evidence(marg, self.e.labels)
        post = log + np.array([h.logprior for h in self.e.labels])
        return Belief(self.e.labels, log, np.exp(post - lse(post)), [], {}, {}, np.nan, 0, marg)
