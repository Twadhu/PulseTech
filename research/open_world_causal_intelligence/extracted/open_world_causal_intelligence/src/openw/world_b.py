"""World B: an independently specified motor. Same sockets for experiments and sensors, different physics and integrator.

    electrical   L di/dt = v - R(Tw) i - Ub tanh(i / 0.1) - ke w             brushes have a contact voltage
    flux         ke = K [1 - k (Tr - 25)]                                     magnets follow the rotor, not the housing
    mechanical   J dw/dt = ke i - T_iron - T_bearing - T_load
                 T_iron = kh + ke' w  (hysteresis and eddy current torque), its heat goes to the rotor
                 T_bearing = c0 (nu(Th) w)^(2/3) + c1                           lubricated bearing instead of Coulomb + viscous
                 T_load = quadratic pump curve with slow drift
    thermal      winding -> rotor -> housing -> air, three nodes; natural convection ~ (Th - Ta)^1.25; radiation
    control      PI current loop inside a PI speed loop, supply 24 V with droop

Integrated with Heun's method. Energy: supply = stored + air + shaft work, checked in the tests.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .worlds import HOOKS, Machine, P

H = 0.002


@nb.njit(cache=True)
def _rates(i, w, Tw, Tr, Th, v, p, own, z, air, torque_load, duty, I_ref, tau_ref, injected, wave):
    R, K, J_total, tc, b, Gwh, Gha, Ch, Cw, al, kb = p
    Ub, kh, share, Cr = own
    quad, loadfric, stick, sat, comm, brush, sag, slack, fan, source, wv, pump = z
    rh = R * (1 + al * (Tw - 25))
    ke = K * (1 - kb * (Tr - 25)) * (1 - sat * (i / I_ref) ** 2)
    x = w / duty
    drop = (Ub + brush * R * I_ref) * np.tanh(i / .1) + comm * R * i * x
    iron = (kh + share * b * w) if w > .5 else 0.0
    nu = np.exp(-.02 * (Th - 40))
    bearing = (.55 * tc + .45 * tc * (nu * x) ** (2 / 3) + (1 - share) * b * w * nu + tau_ref * (quad * x * x + stick * np.exp(-x / .5)) + loadfric * abs(ke * i)) if w > .5 else 0.0
    dw = (ke * i - iron - bearing - torque_load) / J_total
    d = Th - air
    g = Gha * (.8 * (max(d, .1) / 15) ** .25 + .2 * (1 + d / 300)) * ((1 - fan + fan * x) if fan > 0 else 1.0)
    G2 = 2 * Gwh
    dTw = (rh * i * i + drop * i - G2 * (Tw - Tr)) / Cw
    dTr = (G2 * (Tw - Tr) + iron * w - G2 * (Tr - Th)) / Cr
    dTh = (G2 * (Tr - Th) + bearing * w + injected - g * d) / Ch
    return dw, dTw, dTr, dTh, rh, ke, drop, g * d


@nb.njit(cache=True)
def _run(p, z, state, kind, coupled, dt, level, slope, cur, added, ambient, seed_wander, dips):
    (R, L, K, J, tc, b, Gwh, Gha, Ch, Cw, al, kb, eta, form, iron_, strib, grease, conv, JL, tau0, kappa, wsd, rip,
     env, oi, gi, gw, bT, gV, duty) = p
    sag, slack, source, wave, pump = z[6], z[7], z[9], z[10], z[11]
    tau_ref = tc + b * duty
    I_ref = (tau_ref + .05) / K
    own = (.06, .1 * tc, .4, .35 * Cw)
    n = len(dt)
    out = np.zeros((n, 5))
    peak = np.array([-1e9, 0.0, 0.0, 0.0])
    book = np.zeros(4)
    i, w, Tw, Th, integ, wan, clock = state[:7]
    Tr = state[7] if state[7] > -200 else .5 * (Tw + Th)
    air = ambient + env
    q = (R, K, J + (JL if coupled else 0.0), tc, b, Gwh, Gha, Ch, Cw, al, kb)
    for k in range(n):
        slow = (kind == 3 or kind == 2) and dt[k] > 10
        h = 0.05 if slow else H
        m = int(round(dt[k] / h))
        wan = .93 * wan + .3676 * seed_wander[k]
        s = np.zeros(4)
        supply = 24.0 * (1 - sag * dips[k])
        for j in range(m):
            load = 0.0
            engaged = coupled and not (slack > 0 and kind <= 1 and np.sin(2 * np.pi * clock / 1.7) < -1 + 2 * slack)
            if engaged and w > .5:
                x = w / duty
                load = max((tau0 * (1 + kappa * (x - 1) + (.15 + pump) * (x * x - 2 * x + 1) + pump * 2 * (x - 1))) * (1 + 1.2 * wsd * wan + rip * (.7 * np.sin(6.3 * clock) + .4 * np.sin(17 * clock))), 0.0) + added
            inj = source * (1 + wave * np.sin(2 * np.pi * clock / 1500))
            qq = (q[0], q[1], J + (JL if engaged else 0.0)) + q[3:]
            a = _rates(i, w, Tw, Tr, Th, 0.0, qq, own, z, air, load, duty, I_ref, tau_ref, inj, 0.0)
            rh, ke, drop = a[4], a[5], a[6]
            if kind == 0:
                ref = duty * (level[k] + slope[k] * ((j + .5) * h - dt[k] / 2))
                err = ref - (1 + gw) * w
                want = .12 * err + integ  # current demand of the speed loop, A
                lim = min(max(want, 0.0), 4.5)
                if lim == want:
                    integ += .6 * h * err
                reach = max((supply - drop - ke * w) / rh, 0.0)  # the supply may not reach the demand
                target = min(lim, reach)
                i += (target - i) * (1 - np.exp(-h / .004))
                v = rh * i + drop + ke * w
            elif kind == 1:
                i, v = 0.0, ke * w
            elif kind == 2:
                w, i = 0.0, 0.0 if slow else (cur - oi) / (1 + gi)
                v = rh * i + ((own[0] + z[5] * R * I_ref) * np.tanh(i / .1))
            else:
                v, i, w = 0.0, 0.0, 0.0
            a = _rates(i, w, Tw, Tr, Th, v, qq, own, z, air, load, duty, I_ref, tau_ref, inj, 0.0)
            w1 = max(w + h * a[0], 0.0) if kind <= 1 else 0.0
            c = _rates(i, w1, Tw + h * a[1], Tr + h * a[2], Th + h * a[3], v, qq, own, z, air, load if w1 > .5 else 0.0, duty, I_ref, tau_ref, inj, 0.0)
            wm = .5 * (w + w1)
            book[0] += .5 * (a[7] + c[7]) * h; book[1] += load * wm * h; book[3] += inj * h
            s[0] += i; s[1] += v; s[2] += w; s[3] += Th
            peak[3] += v * i * h
            if kind <= 1:
                w = max(w + .5 * h * (a[0] + c[0]), 0.0)
            Tw += .5 * h * (a[1] + c[1]); Tr += .5 * h * (a[2] + c[2]); Th += .5 * h * (a[3] + c[3])
            clock += h
            peak[0] = max(peak[0], Tw); peak[1] = max(peak[1], abs(i)); peak[2] = max(peak[2], w)
        out[k, :4] = s / m
        out[k, 4] = Tw
    state[:8] = (i, w, Tw, Th, integ, wan, clock, Tr)
    return out, peak, book


class MachineB(Machine):
    run = staticmethod(_run)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.state = np.append(self.state, -273.0)

    def __setattr__(self, name, value):
        if name == "state" and len(value) == 7:  # episode() hands over the seven common states
            value = np.append(value, -273.0)
        object.__setattr__(self, name, value)
