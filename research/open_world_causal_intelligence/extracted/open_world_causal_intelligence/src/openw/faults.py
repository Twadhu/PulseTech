"""Fault families. Development families may be used for design and thresholds; held-out families may not.

Every entry: what is true (known causes, component with an unknown law, benign or not) and how to build it.
Sizes are drawn per episode. ``law`` lists the dictionary laws that would be a correct description, if any exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from seek import study

from .worlds import Machine


@dataclass(frozen=True)
class Family:
    name: str
    split: str  # known, development, held-out
    component: frozenset = frozenset()  # components whose law is truly not as commissioned
    known: tuple = ()
    law: tuple = ()
    benign: bool = False
    build: object = field(default=None, repr=False)


def s(rng, lo, hi, signed=True):
    return rng.uniform(lo, hi) * (rng.choice([-1, 1]) if signed else 1)


def on(channel, f):
    names = (channel, "Th0") if channel == "Th" else (channel,)
    return lambda name, y, rng: f(y, rng) if name in names else y


def intermittent(rng, size, share):
    return lambda y, r: y + size * (r.uniform(size=len(y)) < share) * r.uniform(.5, 1.5, size=len(y))


V, IS, W, T = "voltage sensor", "current sensor", "encoder", "thermistor"
C = frozenset


def F(name, split, component, build, known=(), law=(), benign=False):
    return Family(name, split, C(component), known, law, benign, build)


# build(rng, r) -> (parameter changes, hooks, corruption); r holds the parameters of the episode
FAMILIES = [
    # development: used to design the method
    F("V-sensor gain", "development", [V], lambda g, r: ({"gV": s(g, .05, .09)}, {}, None), law=("V-sensor gain",)),
    F("V-sensor offset", "development", [V], lambda g, r: ({}, {}, on("V", lambda y, _, a=s(g, .8, 1.4): y + a)), law=("V-sensor offset",)),
    F("quadratic drag", "development", ["friction"], lambda g, r: ({}, {"quad": s(g, .5, 1.1, False)}, None), law=("drag quadratic",)),
    F("contact drop", "development", ["resistance"], lambda g, r: ({}, {"brush": s(g, .18, .32, False)}, None), law=("drop const",)),
    F("thermistor gain", "development", [T], lambda g, r: ({}, {}, on("Th", lambda y, _, a=s(g, .17, .33): y + a * (y - 25))), law=("thermistor gain",)),
    # held out: single unknown mechanisms
    F("V-sensor saturation", "held-out", [V], lambda g, r: ({}, {}, on("V", lambda y, _, a=s(g, .06, .12, False), v=r["K"] * r["duty"]: y - a * y * np.clip(y / v, 0, 2) ** 3))),
    F("V-sensor dropouts", "held-out", [V], lambda g, r: ({}, {}, on("V", intermittent(g, s(g, .6, 1.5), .3)))),
    F("current-sensor dropouts", "held-out", [IS], lambda g, r: ({}, {}, on("i", intermittent(g, s(g, .15, .35), .3)))),
    F("current-sensor saturation", "held-out", [IS], lambda g, r: ({}, {}, on("i", lambda y, _, a=s(g, .10, .18, False): y - a * y * np.abs(y) / 1.2)), law=("i-sensor quadratic",)),
    F("stiction", "held-out", ["friction"], lambda g, r: ({}, {"stick": s(g, 1.5, 3.0, False)}, None)),
    F("load-dependent friction", "held-out", ["friction"], lambda g, r: ({}, {"loadfric": s(g, .10, .2, False)}, None)),
    F("magnetic saturation", "held-out", ["magnet"], lambda g, r: ({}, {"sat": s(g, .08, .14, False)}, None)),
    F("commutation loss", "held-out", ["resistance"], lambda g, r: ({}, {"comm": s(g, .2, .4, False)}, None)),
    F("foreign heat source", "held-out", ["cooling"], lambda g, r: ({}, {"source": s(g, 1.5, 3.0, False), "wave": .5}, None), law=("heat source",)),
    F("fan on the shaft fails partly", "held-out", ["cooling"], lambda g, r: ({"Gha": r["Gha"] * .7}, {"fan": .8}, None)),
    F("coupling slack", "held-out", ["load"], lambda g, r: ({}, {"slack": s(g, .15, .35, False)}, None)),
    # held out: several things at once
    F("magnet + V-sensor gain", "held-out", ["magnet", V], lambda g, r: ({"K": r["K"] * (1 - g.uniform(.07, .13)), "gV": s(g, .05, .09)}, {}, None), known=("magnet",), law=("V-sensor gain",)),
    F("friction + V-sensor offset", "held-out", ["friction", V], lambda g, r: ({"tc": r["tc"] * (q := 1 + g.uniform(.5, 1.2)), "b": r["b"] * q}, {}, on("V", lambda y, _, a=s(g, .8, 1.4): y + a)), known=("friction",), law=("V-sensor offset",)),
    F("cooling + stiction", "held-out", ["cooling", "friction"], lambda g, r: ({"Gha": r["Gha"] * (1 - g.uniform(.28, .5))}, {"stick": s(g, 1.5, 3.0, False)}, None), known=("cooling",)),
    # held out: unmodelled but healthy
    F("weak supply (benign)", "held-out", [], lambda g, r: ({}, {"sag": s(g, .2, .4, False)}, None), benign=True),
    F("pump-like load (benign)", "held-out", [], lambda g, r: ({}, {"pump": s(g, .3, .6, False)}, None), benign=True),
    F("new brushes (benign)", "held-out", [], lambda g, r: ({}, {"brush": s(g, .02, .05, False)}, None), benign=True),
]
BY = {f.name: f for f in FAMILIES}
KNOWN = [Family(k, "known", C(), v, (), k in study.HEALTHY) for k, v in study.SCENARIOS.items()]


def episode(q, family, seed, number, world=Machine):
    """The commissioned motor on a later day. Known scenarios use exactly the draws of the previous study."""
    if family.split == "known":
        m, r = study.episode(q, family.name, seed, number)
        hooks, corrupt = {}, None
    else:
        m, r = study.episode(q, "healthy", seed, number)
        change, hooks, corrupt = family.build(np.random.default_rng([seed, 7, number]), r)
        r = {**r, **change}
    new = world(r, np.random.default_rng([seed, 8, number]), ambient=m.ambient, hooks=hooks, corrupt=corrupt)
    new.rng, new.state = m.rng, m.state.copy()
    return new, r
