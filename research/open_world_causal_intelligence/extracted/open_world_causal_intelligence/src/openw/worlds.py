"""World A: the corrected plant of the previous study with hooks for mechanisms that no hypothesis contains.

With every hook at zero the trajectories are identical to the old plant (tested). Hooks act inside the balances, so energy
is conserved; sensor corruptions act on readings only.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from seek.menu import AIR, CLAMP, COAST, REST, RUN, TACH, THERMOMETER
from seek.plant import KEYS, P, STEP, Machine as OldMachine, coloured
from .physics import VOLTMETER

HOOKS = ("quad", "loadfric", "stick", "sat", "comm", "brush", "sag", "slack", "fan", "source", "wave", "pump")
Z = {k: j for j, k in enumerate(HOOKS)}


@nb.njit(cache=True)
def _run(p, z, state, kind, coupled, dt, level, slope, cur, added, ambient, seed_wander, dips):
    (R, L, K, J, tc, b, Gwh, Gha, Ch, Cw, al, kb, eta, form, iron, strib, grease, conv, JL, tau0, kappa, wsd, rip,
     env, oi, gi, gw, bT, gV, duty) = p
    quad, loadfric, stick, sat, comm, brush, sag, slack, fan, source, wave, pump = z
    tau_ref = tc + b * duty
    I_ref = (tau_ref + .05) / K
    n = len(dt)
    out = np.zeros((n, 5))
    peak = np.array([-1e9, 0.0, 0.0, 0.0])
    book = np.zeros(4)  # heat to air, shaft work on the load, friction heat that misses the housing, injected heat
    i, w, Tw, Th, integ, wan, clock = state
    air = ambient + env
    for k in range(n):
        slow = (kind == 3 or kind == 2) and dt[k] > 10
        h = 0.05 if slow else STEP
        m = int(round(dt[k] / h))
        wan = 0.9 * wan + 0.4358898943540674 * seed_wander[k]
        s = np.zeros(5)
        supply = 24.0 * (1 - sag * dips[k])
        for j in range(m):
            rh = R * (1 + al * (Tw - 25))
            ke = K * (1 - kb * (Th - 25)) * (1 - sat * (i / I_ref) ** 2)
            drop = brush * R * I_ref * np.tanh(i / .05) + comm * R * i * w / duty
            if kind == 0:
                ref = duty * (level[k] + slope[k] * ((j + .5) * h - dt[k] / 2))
                err = ref - (1 + gw) * w
                v = 0.15 * err + integ
                top = min(supply, ke * w + rh * 4.5)
                low = max(0.0, ke * w - rh * 4.5)
                free = low < v < top
                v = min(max(v, low), top)
                if free:
                    integ += 1.5 * h * err
            elif kind == 1:
                i, v, drop = 0.0, ke * w, 0.0
            elif kind == 2:
                on = 0.0 if slow else 1.0
                w, i = 0.0, on * (cur - oi) / (1 + gi)
                drop = brush * R * I_ref * np.tanh(i / .05)
                v = rh * i + drop
            else:
                v, i, w, drop = 0.0, 0.0, 0.0, 0.0
            if kind == 0:
                goal = (v - drop - ke * w) / rh
                i = goal + (i - goal) * np.exp(-h * rh / L)
            fric = 0.0
            if w > 0:
                x = w / duty
                fric = (tc * (1 + strib * np.exp(-w / 20)) + b * min(max(1 - grease * (Th - 45), .5), 1.5) * w)
                fric += tau_ref * (quad * x * x + stick * np.exp(-x / .5)) + loadfric * abs(ke * i)
            engaged = coupled
            if coupled and slack > 0 and kind <= 1:  # the drive side runs free in the gap whenever the torque reverses or is light
                engaged = np.sin(2 * np.pi * clock / 1.7) > -1 + 2 * slack
            load = 0.0
            if engaged and w > 0:
                x = w / duty
                load = max((tau0 * (1 + kappa * (x - 1)) + pump * tau0 * (x * x - 1)) * (1 + wsd * wan + rip * np.sin(5.0 * clock)), 0.0) + added
            inertia = J + (JL if engaged else 0.0)
            if kind <= 1:
                w = max(w + h / inertia * (ke * i - fric - load), 0.0)
            heat = (form if kind != 2 else 1.0) * rh * i * i + drop * i
            flow = Gwh * (Tw - Th)
            g = Gha * (1 + conv * (min(max((Th - air) / 25, 0.0), 2.0) - 1))
            if fan > 0:
                g *= 1 - fan + fan * w / duty
            extra = source * (1 + wave * np.sin(2 * np.pi * clock / 1500.0))
            Tw += h * (heat - flow) / Cw
            Th += h * (flow + eta * fric * w + iron * w * w + extra - g * (Th - air)) / Ch
            clock += h
            s[0] += i; s[1] += v; s[2] += w; s[3] += Th
            peak[0] = max(peak[0], Tw); peak[1] = max(peak[1], abs(i)); peak[2] = max(peak[2], w)
            peak[3] += v * i * h
            book[0] += g * (Th - air) * h; book[1] += load * w * h; book[2] += (1 - eta) * fric * w * h; book[3] += extra * h
        out[k, :4] = s[:4] / m
        out[k, 4] = Tw
    state[:] = (i, w, Tw, Th, integ, wan, clock)
    return out, peak, book


class Machine(OldMachine):
    """Old machine plus hooks and a sensor corruption: a function (channel, values, rng) -> values, applied to readings."""

    run = staticmethod(_run)

    def __init__(self, params, rng, warm=True, ambient=None, hooks=None, corrupt=None):
        super().__init__(params, rng, warm, ambient)
        self.z = np.zeros(len(HOOKS))
        for k, v in (hooks or {}).items():
            self.z[Z[k]] = v
        self.corrupt, self.book = corrupt, np.zeros(4)
        self.side = np.random.default_rng(int(rng.bit_generator.state["state"]["state"] % 2**63))  # separate stream

    def _segment(self, kind, coupled, dt, level, slope, cur=0.0, added=0.0):
        dips = self.side.uniform(size=len(dt)) * (self.side.uniform(size=len(dt)) < .5)
        out, peak, book = self.run(self.p, self.z, self.state, kind, coupled, np.asarray(dt, float), np.asarray(level, float),
                                   np.asarray(slope, float), cur, added, self.ambient, self.rng.normal(size=len(dt)), dips)
        self.peak = np.maximum(self.peak, peak[:3])
        self.energy += peak[3]
        self.book += book
        self.seconds += float(np.sum(dt))
        self.last = out
        return out

    def execute(self, e):
        volt = e.tool == VOLTMETER
        y = super().execute(e)
        if volt:
            y["tool"] = self.last[-1, 1] * (1 + .002 * self.side.normal()) + .02 * self.side.normal()
        if self.corrupt:
            for name in ("V", "i", "w", "Th"):
                y[name] = self.corrupt(name, y[name], self.side)
            y["Th0"] = float(self.corrupt("Th0", np.array([y["Th0"]]), self.side)[0])
        return y
