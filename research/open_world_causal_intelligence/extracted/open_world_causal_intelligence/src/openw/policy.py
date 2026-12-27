"""Open-world investigation: which experiment next, when to stop, and what may be claimed."""
from __future__ import annotations

import time

import numpy as np

from seek.menu import COAST, RUN, Experiment, hold, menu as old_menu
from seek.menu import COAST, PASSIVE

from . import safety
from .evidence import Data, Engine
from .laws import ERRATIC, HOME, LAW
from .physics import VARIANTS, VOLTMETER, Setup, covariance, variants

SETTINGS = dict(confidence=.95, alpha=.05, exonerate=True, max_steps=6, budget=40.0, once=True)
VOLT = Experiment("reference voltmeter", RUN, True, np.array(hold(1, 30, 3), float), 4, VOLTMETER, needs="tool")


def menu(allow=("uncouple", "lock", "tool"), voltmeter=True):
    return old_menu(allow) + ([VOLT] if voltmeter and "tool" in allow else [])


def contradicts(key, claim):
    """Must the claim reject this open class? ``key`` is (known causes, open component).

    A claim is false if it blames a component that works, and 'healthy' is false if anything is at fault. An additional silent
    fault does not falsify a claim about a cause; it is reported as not verified. The guarantee covers truths with one unknown
    mechanism, alone or together with causes that the claim names. Compensating pairs of faults are left to the posterior.
    """
    if not key[0] <= claim[0]:
        return False
    if claim == (frozenset(), None):
        return True
    return not where_key(claim) <= where_key(key)


def claims(b, settings, open_world=True, hopeless=(), final=False):
    """Turn a belief into the strongest statement that the evidence supports.

    healthy / known: exact causes. open: component whose law is not on the list. localised: the component is clear, its nature
    is not. outside: no structured hypothesis fits. ambiguous: the live classes are returned. qualified: only when the budget is
    spent: no fault found, with at most three components listed as not verified and not favoured by the data.
    """
    need = np.log(1 / settings["alpha"])
    keys = b.group(lambda h: h.key)
    top, p = next(iter(keys.items()))
    out = dict(top=top, p=p, live=[], against={}, components=None, law=None, unverified=[])
    live = []
    if open_world:
        out["against"] = against = b.open_classes()
        live = out["live"] = [k for k, e in against.items() if e < need] if settings["exonerate"] else []
        inside = max(l for h, l in zip(b.labels, b.log) if h.variant != "anything")
        nothing = max(l for h, l in zip(b.labels, b.log) if h.variant == "anything")
        if nothing - inside >= need:
            return dict(out, kind="outside")
    known, extra = top
    rivals = [k for k in live if contradicts(k, top)]
    if extra is None:
        if known:  # extra unknown faults that the data do not favour are not verified, and do not count against the claim
            own = against_level(b, top)
            silent = [k for k in keys if k[0] == known and k[1] and k[1] != "anything" and against_level(b, k) < own]
        else:  # 'healthy' may be stated with a list of what no permitted experiment can verify
            silent = [k for k in rivals if k in hopeless]
            rivals = [k for k in rivals if k not in hopeless]
            if final and rivals:
                own = against_level(b, top)
                weak = [k for k in rivals if against_level(b, k) < own]
                if len(weak) == len(rivals) and len(frozenset().union(*map(where_key, weak + silent))) <= 3:
                    silent, rivals, out["qualified"] = silent + weak, [], True
        out["unverified"] = silent
        p = out["p"] = p / (1 - sum(keys[k] for k in silent))
    if p >= settings["confidence"] and not rivals:
        if extra is None:
            return dict(out, kind="known" if known else "qualified" if out.get("qualified") else "healthy", components=frozenset(HOME[c] for c in known))
        laws = {}
        for h, q in zip(b.labels, b.prob):
            if h.key == top:
                laws[h.law] = laws.get(h.law, 0) + q
        law, share = max(laws.items(), key=lambda q: q[1])
        named = share / sum(laws.values()) >= settings["confidence"] and law in LAW
        return dict(out, kind="open", law=law if named else None, laws=laws, components=frozenset(HOME[c] for c in known) | place(extra))
    # component level: known and open hypotheses at the same component support the same statement
    comps = b.group(where)
    who, pc = next(iter(comps.items()))
    if who and pc >= settings["confidence"] and not [k for k in live if k[0] <= known and not who <= where_key(k)]:
        return dict(out, kind="localised", components=who)
    return dict(out, kind="ambiguous")


def against_level(b, key):
    """Average evidence of a class (prior-weighted mixture)."""
    js = [j for j, h in enumerate(b.labels) if h.key == key]
    lp = np.array([b.labels[j].logprior for j in js])
    return float(np.logaddexp.reduce(b.log[js] + lp) - np.logaddexp.reduce(lp))


def place(name):
    return ERRATIC.get(name) or frozenset({name})


def where_key(key):
    return frozenset(HOME[c] for c in key[0]) | (place(key[1]) if key[1] and key[1] != "anything" else frozenset())


def where(h):
    return where_key(h.key)


class State:
    def __init__(self, engine, experiments, context, belief, data, envelope, settings, evidence=None):
        self.__dict__.update(engine=engine, menu=experiments, context=context, belief=belief, data=data, set=settings)
        self.setups = [Setup(e, context) for e in experiments]
        base, x = engine.anchor.base, belief.mean[belief.lead[0]]
        self.cost = np.array([s.e.handling + (s.e.seconds + 12) / 60 + max(s.predict(base, x)[1][6], 0) / 5000 for s in self.setups])
        self.allowed = safety.certified(self.setups, engine, belief, envelope, evidence)
        if settings["once"]:  # the model error of an experiment repeats with it, so a repetition is not independent evidence
            used = {s.e.name for s, _ in data.items}
            self.allowed &= np.array([e.name not in used for e in experiments])

    def predictive(self, slots):
        """Mean and covariance of every experiment's data under each label in ``slots``."""
        base, b = self.engine.anchor.base, self.belief
        table = []
        for s in self.setups:
            _, S, A = s.linear(base, b.mean[slots[0]])
            C = covariance(s, A, self.engine.cfg)
            Cs = variants(s, S, C, self.engine.cfg)
            table.append([(s.predict(base, b.mean[j])[0], Cs[VARIANTS.index(b.labels[j].variant)] + S @ b.cov[j] @ S.T) for j in slots])
        return table


def divergence(p, q):
    """KL(p || q) for Gaussian predictive laws: expected log-evidence gained against q if p is true."""
    (mp, Cp), (mq, Cq) = p, q
    d = mp - mq
    A = np.linalg.solve(Cq, np.column_stack([Cp, d]))
    return .5 * (np.trace(A[:, :-1]) - len(d) + d @ A[:, -1] + np.linalg.slogdet(Cq)[1] - np.linalg.slogdet(Cp)[1])


class Falsify:
    """Proposed selection rule: most progress towards rejecting every live rival class, per cost.

    For a leading class L and every rival class r that a claim of L would still have to exclude, the deficit is the evidence
    missing. An experiment is worth sum_L pi_L sum_r min(KL(L || r), deficit) / deficit. Prior odds of open classes do not
    enter, so a mechanism that nobody listed as likely is still tested.
    """

    name = "falsify"

    def targets(self, st):
        """(weight of the leader, leader, rival, missing evidence) for every rival that a claim of the leader must reject."""
        b, need = st.belief, np.log(1 / st.set["alpha"])
        rep = {}
        for j in b.lead:
            rep.setdefault(b.labels[j].key, j)
        mass, against = b.group(lambda h: h.key), b.open_classes()
        leaders = [k for k in mass if k in rep][:3]
        total = sum(mass[k] for k in leaders)
        out = []
        for L in leaders:
            for r, j in rep.items():
                if r == L:
                    continue
                gap = np.log(st.set["confidence"] / (1 - st.set["confidence"])) - np.log(mass[L]) + np.log(max(mass[r], 1e-300))
                if r in against and contradicts(r, L):
                    gap = max(gap, need + .3 - against[r])
                if gap > 0:
                    out.append((mass[L] / total, rep[L], j, gap))
        return out

    def values(self, st):
        goals = self.targets(st)
        self.hopeless = []
        if not goals:
            return np.zeros(len(st.menu))
        slots = sorted({g[1] for g in goals} | {g[2] for g in goals}, key=lambda j: st.belief.lead.index(j))
        table = st.predictive(slots)
        at = {j: k for k, j in enumerate(slots)}
        gains = np.array([[divergence(row[at[a]], row[at[r]]) for _, a, r, _ in goals] for row in table])  # experiments x goals
        gap = np.array([g[3] for g in goals])
        weight = np.array([g[0] for g in goals])
        # a rival that all permitted experiments together would not reject is not worth chasing
        reach = (gains * st.allowed[:, None]).sum(0)
        for (w, a, r, g), z in zip(goals, reach):
            if a == st.belief.lead[0] and z < g and st.belief.log[r] < st.belief.log[a] + 1:
                self.hopeless.append(st.belief.labels[r].key)
        return (weight * np.minimum(gains, 1.5 * gap) / gap * (reach >= gap)).sum(1)

    def choose(self, st):
        v = np.where(st.allowed, self.values(st) / st.cost, -np.inf)
        self.last = v
        return int(np.argmax(v)) if np.isfinite(v.max()) and v.max() > 1e-3 else None


class Information:
    """Greedy expected information about the class (the best rule of the previous study), on whatever library the engine has."""

    name = "greedy information"

    def choose(self, st):
        b = st.belief
        slots = [j for j in b.lead if b.prob[j] >= .003][:8] or b.lead[:1]
        w = b.prob[slots] / b.prob[slots].sum()
        table = st.predictive(slots)
        out = []
        for row in table:
            ld = [np.linalg.slogdet(C)[1] for _, C in row]
            info = 0.0
            for x in range(len(slots)):
                mix = 0.0
                for y in range(len(slots)):
                    if b.labels[slots[x]].key == b.labels[slots[y]].key:
                        mix += w[y]
                        continue
                    Cm = (row[x][1] + row[y][1]) / 2
                    d = row[x][0] - row[y][0]
                    mix += w[y] * np.exp(-(d @ np.linalg.solve(Cm, d) / 8 + .5 * (np.linalg.slogdet(Cm)[1] - .5 * (ld[x] + ld[y]))))
                info -= w[x] * np.log(mix)
            out.append(info)
        v = np.where(st.allowed, np.array(out) / st.cost, -np.inf)
        return int(np.argmax(v)) if np.isfinite(v.max()) else None


class Fixed:
    name = "fixed"
    order = ("standstill zero", "idle, two speeds", "idle coast-down", "locked rotor, 1.5 A", "watch 10 min", "reference tachometer")

    def choose(self, st):
        used = [s.e.name for s, _ in st.data.items]
        for n in self.order:
            for k, e in enumerate(st.menu):
                if e.name == n and n not in used and st.allowed[k]:
                    return k
        return None


CREEP = .25


def record(machine, e, context, data, base):
    y = machine.execute(e)
    s = Setup(e, context, y)
    if e.kind == COAST:
        # The drag law is not a model of the last moments before standstill (dry friction, kink at zero speed). Reading stops with the
        # first bin below a quarter of the duty speed. That is a stopping time, so the evidence stays a martingale.
        low = np.flatnonzero(y["w"] < CREEP * context["duty"])
        if len(low):
            s.use[low[0] + 1:] = False
    data.add(s, y)
    context["Th"], context["Ta"] = float(y["Th"][-1]), y["Ta"]
    if e.kind == RUN:
        i = y["i"][-3:].mean()
        if e.coupled:
            context["amps"] = float(y["i"].mean())
        context["gap"] = float(base[0] * 1.05 * i * i / base[5])
    else:
        context["gap"] *= float(np.exp(-e.seconds / 45.0))
    context.setdefault("log", []).append((e, y))
    return y


def begin(machine, anchor, cfg):
    data = Data(anchor.base, cfg)
    context = dict(duty=anchor.duty, Ta=machine.ambient, Th=machine.ambient, gap=2.0, R=float(anchor.base[0]) * 1.07)
    record(machine, PASSIVE, context, data, anchor.base)
    return data, context


def investigate(policy, machine, engine, experiments, data, context, belief=None, settings=SETTINGS, envelope=safety.Envelope()):
    d = Data(data.base, data.cfg)
    d.items, context = list(data.items), {**context, "log": list(context["log"])}
    engine.x = None
    clock = time.perf_counter()
    belief = belief or engine.update(d)
    think = time.perf_counter() - clock
    verdict, trace, spent = claims(belief, settings, engine.open), [], 0.0
    machine.energy = machine.seconds = 0.0
    machine.peak[:] = (-1e9, 0, 0)
    while len(trace) < settings["max_steps"] and verdict["kind"] in ("ambiguous", "localised"):
        clock = time.perf_counter()
        st = State(engine, experiments, context, belief, d, envelope, settings, context["log"])
        k = policy.choose(st)
        hopeless = getattr(policy, "hopeless", ())
        if hopeless:
            verdict = claims(belief, settings, engine.open, hopeless)
            if verdict["kind"] not in ("ambiguous", "localised"):
                break
        t_choose = time.perf_counter() - clock
        if k is None or spent + st.cost[k] > settings["budget"]:
            break
        e0, s0 = machine.energy, machine.seconds
        record(machine, experiments[k], context, d, engine.anchor.base)
        clock = time.perf_counter()
        belief = engine.update(d)
        think += time.perf_counter() - clock + t_choose
        verdict = claims(belief, settings, engine.open)
        spent += float(st.cost[k])
        trace.append(dict(name=experiments[k].name, cost=float(st.cost[k]), energy=machine.energy - e0, seconds=machine.seconds - s0,
                          choose=t_choose, allowed=int(st.allowed.sum())))
    if verdict["kind"] == "ambiguous":
        verdict = claims(belief, settings, engine.open, getattr(policy, "hopeless", ()), final=True)
    return dict(verdict=verdict, trace=trace, cost=spent, energy=machine.energy, seconds=machine.seconds, peak=machine.peak.tolist(), think=think,
                belief=belief, data=d, context=context)
