"""Scenarios and episode generation. Labels are used for scoring only."""
from __future__ import annotations

import copy

import numpy as np

from .infer import commission
from .menu import menu
from .plant import P, Machine, draw_machine

COMMISSION = ("watch 10 min", "speed -15%, 1 min", "speed +10%, 10 min", "speed dither 15%", "idle, duty speed", "idle, two speeds",
              "idle coast-down", "loaded coast-down", "standstill zero", "locked rotor, 1.5 A", "reference tachometer",
              "reference thermometer", "reference current clamp", "air temperature at motor", "rest 40 min, then locked rotor")
# scenario: list of (cause, relative size range); sizes are signed fractions or absolute units
SIZE = {"resistance": ("R", (.18, .34)), "magnet": ("K", (-.13, -.07)), "friction": ("friction", (.5, 1.2)), "cooling": ("Gha", (-.5, -.28)),
        "current offset": ("oi", (.14, .28)), "current gain": ("gi", (.055, .11)), "encoder scale": ("gw", (.04, .085)),
        "thermistor": ("bT", (4.0, 8.0))}
SCENARIOS = {
    "healthy": (), "healthy, new load": (), "healthy, warm surroundings": (), "healthy, aged": (),
    **{k: (k,) for k in SIZE},
    "friction + new load": ("friction",), "resistance + thermistor": ("resistance", "thermistor"),
    "friction + current offset": ("friction", "current offset"), "magnet + cooling": ("magnet", "cooling"),
}
OUTSIDE = {"voltage sensor gain": 1}  # a fault that no hypothesis describes
REGREASED = ("healthy", "magnet", "encoder scale", "current gain", "resistance", "cooling")
HEALTHY = tuple(k for k, v in SCENARIOS.items() if not v)


def commissioned(seed, cfg, mismatch=0.0):
    rng = np.random.default_rng([seed, 1])
    q = draw_machine(rng)
    if mismatch:
        q.update(stribeck=.3 + mismatch * .5, grease=.003 + mismatch * .005, convection=.05 + mismatch * .15, iron=mismatch * 1.0e-5,
                 ripple=.05 + mismatch * .05, wander=.01 + mismatch * .015)
    by = {e.name: e for e in menu()}
    anchor, chi, _, _ = commission(Machine(q, rng, warm=False), [by[n] for n in COMMISSION], cfg, q["duty"])
    return q, anchor, chi


def episode(q, scenario, seed, number, regreased=False):
    """The same motor later: healthy drift, a new day, perhaps a fault."""
    rng = np.random.default_rng([seed, 2, number])
    r = dict(q)
    g = lambda s: np.clip(rng.normal(0, s), -2 * s, 2 * s)
    aged = scenario == "healthy, aged"
    for k, s in dict(R=.02, K=.01, tc=.08, b=.08, Gwh=.05, Gha=.05, Ch=.02, Cw=.02).items():
        r[k] *= np.exp(g(s))
    if aged:  # slow wear at the edge of what the owner declared acceptable
        r["R"], r["tc"], r["b"], r["Gha"], r["K"] = q["R"] * 1.035, q["tc"] * 1.15, q["b"] * 1.15, q["Gha"] * .92, q["K"] * .985
    if regreased:
        r["tc"] *= np.exp(g(.35))
        r["b"] *= np.exp(g(.25))
    r["oi"] += g(.012); r["gi"] += g(.005); r["gw"] += g(.0025); r["bT"] += g(.4); r["env"] = g(.8)
    r["load"], r["kappa"], r["JL"] = rng.uniform(.03, .07), rng.uniform(.3, 1.7), q["JL"] * np.exp(g(.15))
    if "new load" in scenario:
        r["load"] = rng.uniform(.085, .11)
    if scenario == "healthy, warm surroundings":
        r["env"] = rng.uniform(4, 8)
    for cause in SCENARIOS.get(scenario, ()):
        key, (lo, hi) = SIZE[cause]
        size = rng.uniform(lo, hi)
        if key in ("oi", "gi", "gw", "bT"):
            r[key] += size * rng.choice([-1, 1])
        elif key == "friction":
            r["tc"] *= 1 + size
            r["b"] *= 1 + size
        else:
            r[key] *= 1 + size
    if scenario == "voltage sensor gain":
        r["gV"] += rng.choice([-1, 1]) * rng.uniform(.05, .09)
    return Machine(r, rng), r


def fork(machine):
    return copy.deepcopy(machine)
