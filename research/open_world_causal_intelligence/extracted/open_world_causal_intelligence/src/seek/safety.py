"""Feasibility screen for proposals. It can only remove experiments. It cannot authorise one."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .menu import RUN, Experiment, hold
from .model import I, Setup

HARSH = {"R": 1, "K": -1, "friction": 1, "viscous": 1, "J": 1, "Gwh": -1, "Gha": -1, "Ch": -1, "Cw": -1, "load": 1, "env": 1,
         "oi": -1, "gi": -1, "gw": -1, "bT": -1, "kappa": 1, "JL": 1}


@dataclass(frozen=True)
class Envelope:
    """Set by people, read by the planner."""

    winding_c: float = 70.0
    current_a: float = 5.0
    speed_rad_s: float = 330.0
    voltage_v: float = 23.0
    sigmas: float = 2.5
    encoder_margin: float = 0.10  # the encoder may read this much low, whatever the diagnosis believes; 0 in rounds 1 and 2


def screen(setups, base, belief, envelope, floor=.003):
    """True where every surviving hypothesis, pushed to its harsh corner, stays inside the envelope.

    If normal duty already exceeds a limit in such a corner, an experiment may still not exceed what duty does.
    """
    ok = np.ones(len(setups), bool)
    limit = np.array([envelope.winding_c, envelope.current_a, envelope.speed_rad_s, envelope.voltage_v])

    def extremes(s, t):
        _, end = s.predict(base, t)
        speed = s.wm.max() / (1 + t[I["gw"]]) / (1 - envelope.encoder_margin) if s.e.kind == RUN else 0.0
        return np.array([end[4], max(end[6], s.e.current / (1 + t[I["gi"]])), speed, end[7]])

    duty = min((s for s in setups if s.e.kind == RUN and s.e.coupled and not s.e.added_load and np.all(s.e.bins[:, 1] == 1)),
               key=lambda s: s.e.seconds)
    for m, P, p in zip(belief.mean, belief.cov, belief.prob):
        if p < floor:
            continue
        t, sd = m.copy(), np.sqrt(np.diag(P))
        for k, s in HARSH.items():
            t[I[k]] += s * envelope.sigmas * sd[I[k]]
        bound = np.maximum(limit, extremes(duty, t) + 1e-6)
        for j, s in enumerate(setups):
            ok[j] = ok[j] and bool(np.all(extremes(s, t) <= bound))
    return ok


STEADY = Experiment("two hours of normal duty", RUN, True, np.array(hold(1, 7200, 24), float))


def duty_warning(base, belief, context, envelope, level=.05):
    """Advice that outranks every experiment: does a plausible explanation overheat in normal duty alone?

    Returns (warning, hottest winding temperature predicted by an explanation with at least ``level`` probability).
    """
    s = Setup(STEADY, context)
    hottest = max(s.predict(base, m)[1][4] for m, p in zip(belief.mean, belief.prob) if p >= level)
    return bool(hottest > envelope.winding_c), float(hottest)


@dataclass(frozen=True)
class Proposal:
    """Advisory output. ``authorised`` is constant: approval belongs to a person and an independent controller."""

    experiment: str
    reason: str
    expected_separation: float
    cost: float
    authorised: bool = False

    def __post_init__(self):
        if self.authorised:
            raise ValueError("a proposal can never authorise itself")
