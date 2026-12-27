"""Policies that differ only in which experiment they ask for next. Belief, stopping and verdict are shared."""
from __future__ import annotations

import time

import numpy as np

from . import infer as F
from .infer import CLASS, LABELS, MODES, compare
from .menu import PASSIVE
from .model import N, Setup, noise_covariance
from .safety import Envelope, Proposal, screen
from .witness import make_pair, plan

SETTINGS = dict(confidence=.95, misfit=4.0, max_steps=6, budget=40.0, pair_error=.02, floor=.003, survivors=8, partial=.7, useful=2.0, repeats=3, reserve=1.5, certify=0)


def cost_of(setups, base, theta):
    out = []
    for s in setups:
        _, end = s.predict(base, theta)
        out.append(s.e.handling + (s.e.seconds + 12) / 60 + max(end[5], 0) / 5000)
    return np.array(out)


class State:
    """What a policy may look at."""

    def __init__(self, anchor, cfg, experiments, context, belief, data, rng, settings):
        self.__dict__.update(anchor=anchor, cfg=cfg, menu=experiments, context=context, belief=belief, data=data, rng=rng, set=settings)
        self.setups = [Setup(e, context) for e in experiments]
        self.cost = cost_of(self.setups, anchor.base, belief.mean[0])
        self.allowed = screen(self.setups, anchor.base, belief, settings.get("envelope", Envelope()), settings["floor"])
        self.used = [s.e.name for s, _ in data.items]

    def predictions(self, slots):
        """Linear prediction of every experiment under the hypotheses in ``slots`` and a common noise inverse."""
        table = []
        for s in self.setups:
            rows = [s.linear(self.anchor.base, self.belief.mean[k]) for k in slots]
            C = noise_covariance(s, rows[0][2], self.cfg, self.data.correlated)
            table.append(([(y, S) for y, S, _ in rows], C))
        return table


def survivors(belief, settings):
    return [k for k in range(len(belief.prob)) if belief.prob[k] >= settings["floor"]][:settings["survivors"]]


# --- proposed mechanism --------------------------------------------------------------------------------------------
class Witness:
    name = "witness"

    def __init__(self):
        self.log = []

    def pairs(self, st):
        b, keep = st.belief, survivors(st.belief, st.set)
        table = st.predictions(keep)
        inverse = [np.linalg.inv(C) for _, C in table]
        leader = next(iter(b.classes()))
        if st.set["certify"]:  # ablation: symmetric certificate for every pair
            couples = [(x, y, 8 * np.log(np.sqrt(b.prob[keep[x]] * b.prob[keep[y]]) / st.set["pair_error"]))
                       for x in range(len(keep)) for y in range(x) if CLASS[b.index[keep[x]]] != CLASS[b.index[keep[y]]]]
        else:  # enough expected evidence to confirm the leader against every rival, if the leader is true
            top = next((x for x, k in enumerate(keep) if CLASS[b.index[k]] == leader), None)
            if top is None:
                return []
            rivals = [y for y, k in enumerate(keep) if CLASS[b.index[k]] != leader]
            odds = st.set["confidence"] / (1 - st.set["confidence"]) * max(len(rivals), 1)
            couples = [(top, y, 2 * st.set["reserve"] * np.log(odds * b.prob[keep[y]] / b.prob[keep[top]])) for y in rivals]
        out = []
        for x, y, target in couples:
            if target <= 0:
                continue
            i, j = keep[x], keep[y]
            pred = [(rows[x][0], rows[x][1], rows[y][0], rows[y][1], W) for (rows, _), W in zip(table, inverse)]
            out.append(make_pair(i, j, target, pred, b.cov[i], b.cov[j]))
        return out

    @staticmethod
    def refine(st, pair, times, rounds=5):
        """Least separation on the non-linear model, found by re-linearising at the witness.

        Any explicit witness is a valid upper bound on what the plan can guarantee, so the smallest value met is
        returned together with its two states. The linear value alone is not a certificate.
        """
        ma, mb = st.belief.mean[pair.a], st.belief.mean[pair.b]
        run = np.flatnonzero(times)
        base, half = st.anchor.base, pair.Q
        z, best = pair.worst(times)[1], None
        scale = np.concatenate([np.sqrt(np.diag(st.belief.cov[pair.a])), np.sqrt(np.diag(st.belief.cov[pair.b]))])
        for _ in range(rounds):
            z = np.clip(z, -4 * scale, 4 * scale)
            H, g, value = pair.Q.copy(), np.zeros(2 * N), float(z @ half @ z)
            for u in run:
                s = st.setups[u]
                ya, Sa, A = s.linear(base, ma + z[:N])
                yb, Sb, _ = s.linear(base, mb + z[N:])
                W = np.linalg.inv(noise_covariance(s, A, st.cfg, st.data.correlated))
                G, d = np.hstack([Sa, -Sb]), ya - yb
                value += times[u] * float(d @ W @ d)
                H += times[u] * G.T @ W @ G
                g += times[u] * G.T @ (W @ (d - G @ z))
            if best is None or value < best[0]:
                best = (value, z.copy())
            z = -np.linalg.solve(H, g)
        return best

    def choose(self, st):
        pairs = self.pairs(st)
        everything, record = st.allowed * float(st.set["repeats"]), dict(pairs=len(pairs), impossible=[], blocked=[])
        active = []
        for p in pairs:
            best, z = p.worst(everything)
            if best < p.target:
                linear, (best, z) = best, self.refine(st, p, everything)
                if best >= p.target:  # the linear model was too pessimistic: no certificate, keep trying
                    p.target = st.set["partial"] * linear
                    active.append(p)
                    continue
                names = [LABELS[st.belief.index[k]] for k in (p.a, p.b)]
                free, _ = self.refine(st, p, np.full(len(st.cost), float(st.set["repeats"])))
                record["impossible" if free < p.target else "blocked"].append((names, round(best, 2), round(p.target, 2)))
                if best < st.set["useful"]:
                    continue
                p.target = st.set["partial"] * linear
            active.append(p)
        self.log.append(record)
        if not active:
            return None
        result = plan(active, st.cost, st.allowed, st.set["repeats"])
        if result is None:
            return None
        record.update(cost=result.cost, bound=result.lower_bound, cuts=result.cuts, rounds=result.rounds, proven=result.proven,
                      plan=[[st.menu[k].name, int(result.times[k])] for k in np.flatnonzero(result.times)])
        inside = np.flatnonzero(result.times)
        weight = [np.sqrt(st.belief.prob[p.a] * st.belief.prob[p.b]) for p in active]
        single = np.eye(len(st.cost))
        gain = np.array([sum(w * min(p.worst(single[k])[0] / p.target, 1.0) for w, p in zip(weight, active)) for k in inside])
        return int(inside[np.argmax((gain + 1e-6) / st.cost[inside])])


# --- rivals --------------------------------------------------------------------------------------------------------
class Passive:
    name = "passive"

    def choose(self, st):
        return None


class Fixed:
    """A declared self-test programme in fixed order. ``early`` allows it to stop when the verdict is clear."""

    def __init__(self, order, early):
        self.order, self.early = order, early
        self.name = "fixed+stop" if early else "fixed"

    def choose(self, st):
        for n in self.order:
            if n not in st.used:
                for k, e in enumerate(st.menu):
                    if e.name == n and st.allowed[k]:
                        return k
        return None


class Heuristic:
    """Shake it harder: speed and load excitation in order of size, then anything else at random."""

    name = "heuristic"
    order = ("speed dither 15%", "speed -15%, 1 min", "speed +10%, 1 min", "known extra load", "loaded coast-down", "speed +10%, 10 min")

    def choose(self, st):
        return Fixed(self.order, True).choose(st)


class Cheapest:
    """Cheapest unused experiment first."""

    name = "cheapest"

    def choose(self, st):
        c = np.where(st.allowed & np.array([e.name not in st.used for e in st.menu]), st.cost, np.inf)
        return int(np.argmin(c)) if np.isfinite(c.min()) else None


class DOptimal:
    """Classical sequential D-optimal design: largest gain in log det of the full parameter information per cost."""

    name = "D-optimal"

    def choose(self, st):
        H = st.data.normal(st.belief.mean[0])[0]
        broad = st.anchor.prior(())[1]
        for name, size, _ in MODES.values():
            broad[F.I[name], F.I[name]] = max(broad[F.I[name], F.I[name]], size * size)
        P = np.linalg.inv(H + np.linalg.inv(broad))
        score = []
        for (rows, C) in st.predictions([0]):
            S = rows[0][1]
            score.append(.5 * (np.linalg.slogdet(C + S @ P @ S.T)[1] - np.linalg.slogdet(C)[1]))
        score = np.where(st.allowed, np.array(score) / st.cost, -np.inf)
        return int(np.argmax(score)) if np.isfinite(score.max()) else None


class Greedy:
    """Myopic Bayesian design: largest expected information about the cause per cost (pairwise-distance estimate)."""

    name = "greedy information"

    def values(self, st):
        b, keep = st.belief, survivors(st.belief, st.set)
        w = b.prob[keep] / b.prob[keep].sum()
        out = []
        for rows, C in st.predictions(keep):
            cov = [C + S @ b.cov[k] @ S.T for (y, S), k in zip(rows, keep)]
            logdet = [np.linalg.slogdet(c)[1] for c in cov]
            info = 0.0
            for x in range(len(keep)):
                mix = 0.0
                for y in range(len(keep)):
                    if CLASS[b.index[keep[x]]] == CLASS[b.index[keep[y]]]:
                        mix += w[y]
                        continue
                    M = (cov[x] + cov[y]) / 2
                    d = rows[x][0] - rows[y][0]
                    B = d @ np.linalg.solve(M, d) / 8 + .5 * (np.linalg.slogdet(M)[1] - .5 * (logdet[x] + logdet[y]))
                    mix += w[y] * np.exp(-B)
                info -= w[x] * np.log(mix)
            out.append(info)
        return np.array(out)

    def choose(self, st):
        v = np.where(st.allowed, self.values(st) / st.cost, -np.inf)
        return int(np.argmax(v)) if np.isfinite(v.max()) else None


FIXED_ORDER = ("standstill zero", "idle, two speeds", "idle coast-down", "locked rotor, 1.5 A", "watch 10 min", "reference tachometer")


def policies():
    return {p.name: p for p in (Passive(), Fixed(FIXED_ORDER, False), Fixed(FIXED_ORDER, True), Heuristic(), Cheapest(), DOptimal(),
                                Greedy(), Witness())}


def verdict(belief, settings):
    classes = belief.classes()
    top, p = next(iter(classes.items()))
    misfit = (belief.chi2 - belief.count) / np.sqrt(2 * belief.count)
    if misfit > settings["misfit"]:
        return "unexplained", None, classes, misfit
    if p >= settings["confidence"]:
        return "resolved", top, classes, misfit
    return "ambiguous", None, classes, misfit


def entropy(classes):
    p = np.array(list(classes.values()))
    return float(-(p * np.log(np.maximum(p, 1e-300))).sum())


def passive_phase(machine, anchor, cfg, correlated=True):
    data = F.Data(anchor.base, cfg, correlated)
    context = dict(duty=anchor.duty, Ta=machine.ambient, Th=machine.ambient, gap=2.0, R=float(anchor.base[0]) * 1.07)
    F.run(machine, PASSIVE, context, data)
    return data, context, compare(data, anchor)


def investigate(policy, machine, anchor, cfg, experiments, start, settings=SETTINGS, rng=None, keep=False):
    """Advisory loop in simulation. The 'approval' here is the simulated stand-in for a person."""
    data0, context0, belief = start
    data = F.Data(anchor.base, cfg, data0.correlated)
    data.items = list(data0.items)
    context = dict(context0)
    state, classes = verdict(belief, settings)[0], belief.classes()
    trace, spent, think = [], 0.0, 0.0
    machine.energy = machine.seconds = 0.0
    machine.peak[:] = (-1e9, 0, 0)
    always = getattr(policy, "early", None) is False
    while len(trace) < settings["max_steps"] and (state == "ambiguous" or always):
        t = time.perf_counter()
        st = State(anchor, cfg, experiments, context, belief, data, rng, settings)
        k = policy.choose(st)
        think += time.perf_counter() - t
        if k is None or spent + st.cost[k] > settings["budget"]:
            break
        proposal = Proposal(experiments[k].name, "", 0.0, float(st.cost[k]))
        before, used = entropy(classes), (machine.energy, machine.seconds)
        F.run(machine, experiments[k], context, data)
        belief = compare(data, anchor)
        state, _, classes, _ = verdict(belief, settings)
        spent += float(st.cost[k])
        trace.append(dict(name=proposal.experiment, cost=proposal.cost, information=before - entropy(classes),
                          energy=machine.energy - used[0], seconds=machine.seconds - used[1]))
    kind, cause, classes, misfit = verdict(belief, settings)
    extra = dict(final=(data, context, belief)) if keep else {}
    return dict(**extra, kind=kind, cause=cause, classes=classes, misfit=float(misfit), trace=trace, cost=spent, energy=machine.energy,
                seconds=machine.seconds, peak=machine.peak.tolist(), entropy=entropy(classes), think=think)
