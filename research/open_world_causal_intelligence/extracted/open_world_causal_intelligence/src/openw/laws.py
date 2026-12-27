"""The hypothesis space: commissioned machine, known causes, and *open* laws at every component.

A component is one constitutive relation or one sensor. Its law may be replaced by a polynomial of degree two in its own
port variable (the generic rule that generates every open law here), by an unknown smooth mixture of them, or by erratic
behaviour in time. Every coefficient multiplies a reference quantity with the unit of the relation, so all are dimensionless.
"""
from __future__ import annotations

import os
from itertools import combinations

import numpy as np

from seek.infer import BENIGN, CAUSE, MODES, TOLERANCE
from seek.model import I, N

# name: (component, material size, signs, unit of the reference, readable law)
LAW = {
    "drag const": ("friction", .8, (1,), "tau*", "extra friction torque, constant"),
    "drag linear": ("friction", .8, (1,), "tau*", "extra friction torque ~ w"),
    "drag quadratic": ("friction", .8, (1,), "tau*", "extra friction torque ~ w^2"),
    "K(i)": ("magnet", .10, (1, -1), "1", "motor constant changes with current"),
    "K(T)": ("magnet", .10, (-1,), "1", "motor constant changes with temperature"),
    "drop const": ("resistance", .25, (1,), "R I*", "voltage drop independent of current"),
    "drop quadratic": ("resistance", .25, (1,), "R I*", "voltage drop ~ i^2"),
    "i-sensor quadratic": ("current sensor", .12, (1, -1), "I*", "current reading error ~ i^2"),
    "V-sensor offset": ("voltage sensor", .07, (1, -1), "V*", "voltage reading error, constant"),
    "V-sensor gain": ("voltage sensor", .07, (1, -1), "V*", "voltage reading error ~ V"),
    "V-sensor quadratic": ("voltage sensor", .07, (1, -1), "V*", "voltage reading error ~ V^2"),
    "encoder offset": ("encoder", .06, (1, -1), "w*", "speed reading error, constant"),
    "encoder quadratic": ("encoder", .06, (1, -1), "w*", "speed reading error ~ w^2"),
    "thermistor gain": ("thermistor", .25, (1, -1), "K", "temperature error ~ (T - 25)"),
    "thermistor quadratic": ("thermistor", .25, (1, -1), "K", "temperature error ~ (T - 25)^2"),
    "heat source": ("cooling", 2.0, (1, -1), "W", "unknown heat flow into the housing"),
    "cooling quadratic": ("cooling", .5, (-1,), "Gha", "cooling law changes with temperature difference"),
    "winding path": ("winding path", .7, (-1,), "log Gwh", "winding-to-housing conductance falls"),
}
FEATURES = tuple(LAW)
M = len(FEATURES)  # the last one, winding path, is a separate coefficient on top of the healthy drift of Gwh
DIM = N + M
FI = {k: N + j for j, k in enumerate(FEATURES)}
COMPONENTS = ("friction", "magnet", "resistance", "current sensor", "voltage sensor", "encoder", "thermistor", "cooling", "winding path")
HOME = {"resistance": "resistance", "magnet": "magnet", "friction": "friction", "cooling": "cooling", "current offset": "current sensor",
        "current gain": "current sensor", "encoder scale": "encoder", "thermistor": "thermistor"}
SENSOR = {"current sensor", "voltage sensor", "encoder", "thermistor"}
# erratic behaviour in time cannot be told from its electrical twin without heat, so the component is a set
ERRATIC = {"erratic V": frozenset({"voltage sensor", "resistance"}), "erratic i": frozenset({"current sensor"}),
           "erratic w": frozenset({"encoder"}), "erratic T": frozenset({"thermistor"}), "erratic torque": frozenset({"load"})}
WIDTH = .4
PRIOR_OPEN = .01


class Label:
    """One hypothesis: a noise variant plus Gaussian priors for a few coordinates of the extended state."""

    __slots__ = ("name", "known", "open", "law", "variant", "index", "mean", "var", "logprior", "components", "key")

    def __init__(self, known=(), law=None, sign=1, generic=None, variant="nominal"):
        idx, mu, var, lp = [], [], [], 0.0
        for m in known:
            p, size, odds = MODES[m]
            idx.append(I[p]), mu.append(size), var.append((WIDTH * size) ** 2)
            lp += np.log(odds)
        comp = None
        if law:
            comp, size = LAW[law][0], sign * LAW[law][1]
            idx.append(FI[law]), mu.append(size), var.append((WIDTH * size) ** 2)
            lp += np.log(PRIOR_OPEN / len(LAW[law][2]))
        if generic:
            comp = generic
            for k, v in LAW.items():
                if v[0] == generic:
                    idx.append(FI[k]), mu.append(0.0), var.append(v[1] ** 2)
            for m in MODES:  # the unknown smooth law also contains the known parameter
                if CAUSE[m] in HOME and HOME[CAUSE[m]] == generic and I[MODES[m][0]] not in idx:
                    idx.append(I[MODES[m][0]]), mu.append(0.0), var.append(MODES[m][1] ** 2)
            lp += np.log(PRIOR_OPEN)
        if variant != "nominal":
            lp += np.log(PRIOR_OPEN)
        self.known = frozenset(CAUSE[m] for m in known if CAUSE[m] not in BENIGN)
        self.open = comp
        self.law = law if law else ("smooth unknown law" if generic else variant if variant != "nominal" else None)
        self.variant, self.index = variant, np.array(idx, int)
        self.mean, self.var, self.logprior = np.array(mu, float), np.array(var, float), lp
        home = {HOME[c] for c in self.known}
        self.components = frozenset(home | ({comp} if comp else set()))
        self.name = " + ".join([*known] + ([self.law + ("" if not law else "+" if sign > 0 else "-") + (f" at {comp}" if generic else "")] if self.law else [])) or "healthy"
        # what a verdict would claim: exact causes, or known causes plus an open law at a component
        self.key = (self.known, comp if comp else (variant if variant != "nominal" else None))


def build(open_world=True):
    one = [()] + [(m,) for m in MODES]
    known = one + [c for c in combinations(MODES, 2) if MODES[c[0]][0] != MODES[c[1]][0]]
    out = [Label(k) for k in known]
    if open_world:
        for k in one:
            for law, (_, _, signs, _, _) in LAW.items():
                out += [Label(k, law=law, sign=s) for s in signs]
            out += [Label(k, generic=c) for c in COMPONENTS if c != "winding path"]
            out += [Label(k, variant=v) for v in ERRATIC]
        out.append(Label((), variant="anything"))
    z = np.logaddexp.reduce([h.logprior for h in out])
    for h in out:
        h.logprior -= z
    return out


# A healthy machine never repeats its commissioned laws exactly. One s.d. of the allowed difference, as a share of the material
# size: data-sheet drift for sensors (0.3 % for the voltage sensor), 10 % for constitutive laws.
IMMATERIAL = {True: float(os.environ.get("TS", .02)), False: float(os.environ.get("TP", .05))}
HEALTHY_VAR = np.concatenate([TOLERANCE**2, [(IMMATERIAL[v[0] in SENSOR] * v[1]) ** 2 for v in LAW.values()]])
