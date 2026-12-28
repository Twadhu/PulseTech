"""Certified feasibility of a proposal under an explicit uncertainty set. It can only remove experiments.

Speed. The true speed is not measured directly. Two readings bound it: the encoder and the back-EMF. If at most one of
{encoder, voltage sensor, magnet/resistance law} is faulty, the larger of the two bounds holds, whichever one it is.

Winding temperature. The heat equations are cooperative: each temperature rises with the other, with the current and with
the ambient, and falls with the conductances. So the trajectory from the hottest admissible start with the largest admissible
current and friction heat and the smallest conductances lies above every admissible trajectory (comparison theorem).

Current. It is bounded by the drive's own limit, not by the diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seek.menu import COAST, REST, RUN, STALL
from seek.model import I, N

from .laws import FI


@dataclass(frozen=True)
class Envelope:
    winding_c: float = 70.0
    current_a: float = 5.0
    speed_rad_s: float = 330.0
    drive_limit_a: float = 4.5
    sigmas: float = 2.5
    encoder_tolerance: float = .015  # a sound encoder reads within this of the truth
    emf_tolerance: float = .05  # sound voltage sensor, magnet and resistance: speed from back-EMF within this
    open_heat_w: float = 3.0  # unknown heat flow that must be tolerated


def speed_factor(engine, log, envelope):
    """Upper bound on true speed / encoder speed from the recorded data, valid if at most one of the two routes is faulty."""
    R, K, al, kb = engine.anchor.base[0], engine.anchor.base[1], engine.anchor.base[9], engine.anchor.base[10]
    ratio = 1.0
    for e, y in log:
        if e.kind != RUN or e.bins[0, 2]:
            continue
        T = y["Th"]
        ke = K * (1 - kb * (T - 25))
        w = (y["V"] - R * (1 + al * (T - 25)) * np.maximum(y["i"], 0)) / ke
        ratio = max(ratio, float(np.median(w / np.maximum(y["w"], 1.0))))
    return max(1 + envelope.encoder_tolerance, ratio * (1 + envelope.emf_tolerance))


HARSH = {"R": 1, "K": -1, "friction": 1, "viscous": 1, "J": 1, "Gwh": -1, "Gha": -1, "Ch": -1, "Cw": -1, "load": 1, "env": 1,
         "oi": -1, "gi": -1, "gw": -1, "bT": -1, "kappa": 1, "JL": 1}
UP = {"drag const": 1, "drag linear": 1, "drag quadratic": 1, "K(i)": -1, "K(T)": -1, "drop const": 1, "drop quadratic": 1,
      "i-sensor quadratic": -1, "encoder offset": -1, "encoder quadratic": -1, "thermistor gain": -1, "thermistor quadratic": -1,
      "heat source": 1, "cooling quadratic": -1, "winding path": -1}


def certified(setups, engine, belief, envelope, log):
    """True where the bound of every surviving hypothesis, at its harsh corner, stays inside the envelope.

    Where normal duty itself exceeds the winding limit in that corner, a proposal may not exceed what duty does.
    """
    base = engine.anchor.base
    ok = np.ones(len(setups), bool)
    factor = speed_factor(engine, log or [], envelope)
    for j, s in enumerate(setups):
        top = 0.0
        if s.e.kind in (RUN, COAST):
            top = s.duty * float((s.e.bins[:, 1] + np.abs(s.e.bins[:, 2]) * s.e.bins[:, 0] / 2).max()) * factor
        ok[j] &= top <= max(envelope.speed_rad_s, s.duty * factor + 1e-9)
        ok[j] &= envelope.drive_limit_a <= envelope.current_a and s.e.current * 1.2 <= envelope.current_a
    duty = min((s for s in setups if s.e.kind == RUN and s.e.coupled and not s.e.added_load and np.all(s.e.bins[:, 1] == 1)), key=lambda s: s.e.seconds)
    for j in belief.lead:
        if belief.prob[j] < .003 and belief.log[j] < belief.log[belief.lead[0]] - 5:
            continue
        x, sd = belief.mean[j].copy(), np.sqrt(np.diag(belief.cov[j]))
        for k, v in HARSH.items():
            x[I[k]] += v * envelope.sigmas * sd[I[k]]
        for k, v in UP.items():
            x[FI[k]] += v * envelope.sigmas * sd[FI[k]]
        reference = max(envelope.winding_c, duty.predict(base, x)[1][5] + 1e-6)
        for n, s in enumerate(setups):
            if ok[n]:
                ok[n] = s.predict(base, x)[1][5] <= reference
    return ok
