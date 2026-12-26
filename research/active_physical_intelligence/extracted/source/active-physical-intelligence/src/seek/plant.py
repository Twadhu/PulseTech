"""Truth simulator. Full electrical, mechanical and thermal dynamics with a real speed loop. Never seen by inference.

    L di/dt  = v - R(Tw) i - K(Th) w            R(T) = R (1 + a (T - 25)),  K(T) = K (1 - k (T - 25))
    J dw/dt  = K(Th) i - friction(w, Th) - load(w, t)
    Cw dTw/dt = form R(Tw) i^2 - Gwh (Tw - Th)
    Ch dTh/dt = Gwh (Tw - Th) + eta friction w + iron w^2 - Gha(Th, w) (Th - Tair)

It is richer than the inference model on purpose: Stribeck friction, temperature-dependent grease, nonlinear
convection, form factor, load ripple and wander, inductance, controller transients, correlated sensor noise.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .menu import AIR, CLAMP, COAST, REST, RUN, STALL, TACH, THERMOMETER

STEP = 0.002
KEYS = ("R L K J tc b Gwh Gha Ch Cw alpha kb eta form iron stribeck grease convection JL load kappa wander ripple "
        "env oi gi gw bT gV duty").split()
P = {k: j for j, k in enumerate(KEYS)}


@nb.njit(cache=True, fastmath=False)
def _run(p, state, kind, coupled, dt, level, slope, cur, added, ambient, seed_wander):
    """state = [i, w, Tw, Th, integral, load wander, clock]. Returns bin means of (i, V, w, Th) and extremes."""
    (R, L, K, J, tc, b, Gwh, Gha, Ch, Cw, al, kb, eta, form, iron, strib, grease, conv, JL, tau0, kappa, wsd, rip,
     env, oi, gi, gw, bT, gV, duty) = p
    n = len(dt)
    out = np.zeros((n, 5))
    peak = np.array([-1e9, 0.0, 0.0, 0.0])  # Tw, i, w, supplied energy
    i, w, Tw, Th, integ, wan, clock = state
    air = ambient + env
    inertia = J + (JL if coupled else 0.0)
    for k in range(n):
        slow = (kind == 3 or kind == 2) and dt[k] > 10
        h = 0.05 if slow else STEP
        m = int(round(dt[k] / h))
        wan = 0.9 * wan + 0.4358898943540674 * seed_wander[k]
        s = np.zeros(5)
        for j in range(m):
            rh = R * (1 + al * (Tw - 25))
            ke = K * (1 - kb * (Th - 25))
            if kind == 0:  # speed loop on the *measured* speed
                ref = duty * (level[k] + slope[k] * ((j + .5) * h - dt[k] / 2))
                err = ref - (1 + gw) * w
                v = 0.15 * err + integ
                top = min(24.0, ke * w + rh * 4.5)  # drive current limit
                low = max(0.0, ke * w - rh * 4.5)
                free = low < v < top
                v = min(max(v, low), top)
                if free:
                    integ += 1.5 * h * err
            elif kind == 1:
                i, v = 0.0, ke * w
            elif kind == 2:
                on = 0.0 if slow else 1.0
                w, i = 0.0, on * (cur - oi) / (1 + gi)
                v = rh * i
            else:
                v, i, w = 0.0, 0.0, 0.0
            if kind == 0:
                goal = (v - ke * w) / rh
                i = goal + (i - goal) * np.exp(-h * rh / L)
            fric = (tc * (1 + strib * np.exp(-w / 20)) + b * min(max(1 - grease * (Th - 45), .5), 1.5) * w) if w > 0 else 0.0
            load = 0.0
            if coupled and w > 0:
                load = max(tau0 * (1 + kappa * (w / duty - 1)) * (1 + wsd * wan + rip * np.sin(5.0 * clock)), 0.0) + added
            if kind <= 1:
                w = max(w + h / inertia * (ke * i - fric - load), 0.0)
            heat = form * rh * i * i if kind != 2 else rh * i * i
            flow = Gwh * (Tw - Th)
            g = Gha * (1 + conv * (min(max((Th - air) / 25, 0.0), 2.0) - 1))
            Tw += h * (heat - flow) / Cw
            Th += h * (flow + eta * fric * w + iron * w * w - g * (Th - air)) / Ch
            clock += h
            s[0] += i; s[1] += v; s[2] += w; s[3] += Th
            peak[0] = max(peak[0], Tw); peak[1] = max(peak[1], abs(i)); peak[2] = max(peak[2], w)
            peak[3] += v * i * h
        out[k, :4] = s[:4] / m
        out[k, 4] = Tw
    state[:] = (i, w, Tw, Th, integ, wan, clock)
    return out, peak


class Machine:
    """One simulated motor with its hidden faults and sensors. ``execute`` is the only access."""

    def __init__(self, params, rng, warm=True, ambient=None):
        self.p = np.array([params[k] for k in KEYS], float)
        self.rng = rng
        self.ambient = rng.uniform(18, 30) if ambient is None else ambient
        start = self.ambient + params["env"] + (rng.uniform(5, 18) if warm else 0.0)
        self.state = np.array([0.0, 0.0, start + (2.0 if warm else 0.0), start, 0.0, 0.0, 0.0])
        self.peak = np.array([-1e9, 0.0, 0.0])
        self.energy = self.seconds = 0.0

    def _segment(self, kind, coupled, dt, level, slope, cur=0.0, added=0.0):
        out, peak = _run(self.p, self.state, kind, coupled, np.asarray(dt, float), np.asarray(level, float),
                         np.asarray(slope, float), cur, added, self.ambient, self.rng.normal(size=len(dt)))
        self.peak = np.maximum(self.peak, peak[:3])
        self.energy += peak[3]
        self.seconds += float(np.sum(dt))
        return out

    def execute(self, e):
        """Run one experiment (after bringing the machine to its start condition) and return measurements."""
        p = self.p
        if e.kind in (RUN, COAST):
            if e.kind == RUN and e.bins[0, 2]:
                self._segment(RUN, e.coupled, [6.0], [1.0], [0.0])
                self._segment(RUN, e.coupled, [1.0], [e.bins[0, 1] - .5 * e.bins[0, 2] * 1.0], [0.0])
            else:
                self._segment(RUN, e.coupled, [6.0], [e.bins[0, 1]], [0.0])
        else:
            self._segment(COAST, e.coupled, [6.0], [0.0], [0.0])
        first = self._read_temperature(self.state[3])
        self.state[4] = self.state[4] if e.kind == RUN else 0.0
        out = self._segment(e.kind, e.coupled, e.bins[:, 0], e.bins[:, 1], e.bins[:, 2], e.current, e.added_load)
        dt = e.bins[:, 0]
        n = len(dt)
        centre = np.cumsum(dt) - dt / 2
        noise = lambda white, slow: slow * coloured(self.rng, centre, 10.0) + white / np.sqrt(np.maximum(dt, 1)) * self.rng.normal(size=n)
        y = {"i": (1 + p[P["gi"]]) * out[:, 0] + p[P["oi"]] + noise(.004, .004),
             "V": (1 + p[P["gV"]]) * out[:, 1] + noise(.006, .006),
             "w": (1 + p[P["gw"]]) * out[:, 2] + noise(.03, 0.0),
             "Th": out[:, 3] + p[P["bT"]] + noise(.12, .12), "Th0": first,
             "Ta": self.ambient + self.rng.normal(0, .1)}
        last = out[-1]
        gauss = self.rng.normal()
        y["tool"] = {TACH: last[2] * (1 + .002 * gauss), CLAMP: last[0] * (1 + .005 * gauss) + .005 * self.rng.normal(),
                     THERMOMETER: last[3] + .4 * gauss, AIR: self.ambient + p[P["env"]] + .3 * gauss}.get(e.tool, np.nan)
        return y

    def _read_temperature(self, value):
        return value + self.p[P["bT"]] + self.rng.normal(0, .12)


def coloured(rng, centre, tau):
    x = np.empty(len(centre))
    x[0] = rng.normal()
    for k in range(1, len(x)):
        a = np.exp(-(centre[k] - centre[k - 1]) / tau)
        x[k] = a * x[k - 1] + np.sqrt(1 - a * a) * rng.normal()
    return x


def draw_machine(rng):
    ln = lambda c, s: c * np.exp(np.clip(rng.normal(0, s), -2 * s, 2 * s))
    return dict(R=ln(.9, .1), L=ln(.9e-3, .1), K=ln(.052, .08), J=ln(2e-4, .15), tc=ln(.008, .2), b=ln(2.5e-5, .2),
                Gwh=ln(1 / 1.2, .15), Gha=ln(1 / 3, .12), Ch=ln(180, .15), Cw=ln(40, .15), alpha=ln(.0039, .02),
                kb=ln(.0015, .15), eta=rng.uniform(.75, .95), form=rng.uniform(1, 1.05), iron=0.0, stribeck=.3,
                grease=.003, convection=.05, JL=ln(2e-4, .2), load=.05, kappa=1.0, wander=.01, ripple=.05, env=0.0,
                oi=rng.normal(0, .01), gi=rng.normal(0, .005), gw=rng.normal(0, .002), bT=rng.normal(0, .4),
                gV=rng.normal(0, .003), duty=rng.uniform(210, 280))
