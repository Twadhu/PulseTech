"""Extended inference model: the balances of the previous study with one replaceable law per component.

    electrical   V   = R(Tw) i + R I* [d0 + d2 (i/I*)^2] + ke w,         ke = K [1 - k(Th-25) + kT (Th-25)/20] [1 + ks i/I*]
    torque       ke i = tc + b w + tau* [a0 + a1 w/w* + a2 (w/w*)^2] + load(w) + J dw/dt
    winding      Cw dTw/dt = (V - ke w) i - Gwh (Tw - Th)
    housing      Ch dTh/dt = Gwh (Tw - Th) + eta friction w + q0 - Gha [1 + c (Th-Tair)/20] (Th - Tair)
    sensors      every reading = true value + known error + V*[v0 + v1 V/V* + v2 (V/V*)^2] and so on

Starred quantities are the commissioned duty values. All coefficients in brackets are dimensionless, q0 is in watts.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from seek.menu import AIR, CLAMP, COAST, NONE, REST, RUN, STALL, TACH, THERMOMETER
from seek.model import N, STEP_T, Setup as OldSetup, noise_covariance

from .laws import DIM, FI, M

VOLTMETER = 5
STEP_X = np.concatenate([STEP_T, np.full(M, 1e-2)])
STEP_X[FI["heat source"]] = .05


@nb.njit(cache=True)
def _forward(base, x, th0, dT0, gap, duty, kind, coupled, dt, wm, slope, cur, added, ta, out):
    R0, K0, tc0, b0, J0, g0, G0, C0, c0, al, kb, eta, jl0 = base
    th, f = x[:18], x[18:]
    tau_ref = tc0 + b0 * duty
    I_ref = (tau_ref + .05) / K0
    U_ref = R0 * I_ref
    V_ref = K0 * duty + U_ref
    kb = kb * np.exp(th[17])
    R, K = R0 * np.exp(th[0]), K0 * np.exp(th[1])
    tc, b = tc0 * np.exp(th[2]), b0 * np.exp(th[2] + th[3])
    J, gwh, gha = J0 * np.exp(th[4]), g0 * np.exp(th[5] + f[17]), G0 * np.exp(th[6])
    Ch, Cw = C0 * np.exp(th[7]), c0 * np.exp(th[8])
    oi, gi, gw, bT, env, load0, kappa, JL = th[9], th[10], th[11], th[12], th[13], th[14], th[15], jl0 * np.exp(th[16])
    a0, a1, a2, ks, kT, d0, d2, i2, v0, v1, v2, w0, w2, t1, t2, q0, c2 = f[:17]
    t1u, t2u = t1, t2

    # invert the thermistor for the start temperature
    Th = th0 - bT
    for _ in range(3):
        Th = (th0 - bT + 25 * t1u - t2u * (Th - 25) ** 2 / 20) / (1 + t1u)
    Th += dT0
    Tw = Th + gap
    air = ta + env
    if not coupled:
        JL = 0.0
    inertia = J + JL

    def true_speed(m):
        w = m
        for _ in range(4):
            w = (m - w0 * duty - w2 * w * w / duty) / (1 + gw)
        return max(w, 0.0)

    def drag(w):
        r = w / duty
        return tc + b * w + tau_ref * (a0 + a1 * r + a2 * r * r)

    def load(w):
        return load0 * (1 + kappa * (w / duty - 1)) + added if coupled else 0.0

    peak, energy, i = Tw, 0.0, 0.0
    w = true_speed(wm[0])
    top_i, top_v, top_w = 0.0, 0.0, w
    v = 0.0
    for k in range(len(dt)):
        kT_now = K * (1 - kb * (Th - 25) + kT * (Th - 25) / 20)
        if kind == 1:
            m = max(int(dt[k] / .01), 1)
            h = dt[k] / m
            s = 0.0
            for _ in range(m):
                mid = max(w - .5 * h * (drag(w) + load(w)) / inertia, 0.0)
                w = max(w - h * (drag(mid) + load(mid)) / inertia, 0.0)
                s += mid
            wt = s / m
            i, v = 0.0, kT_now * wt
            out[k, 0] = (1 + gw) * wt + w0 * duty + w2 * wt * wt / duty
            Th_mid = Th
        else:
            wt, fh, ke = 0.0, 0.0, kT_now
            if kind == 0:
                wt = true_speed(wm[k])
                fh = drag(wt) * wt
                need = (drag(wt) + load(wt) + inertia * slope[k] / (1 + gw)) / kT_now
                i = need
                for _ in range(4):
                    i = need / max(1 + ks * i / I_ref, .3)
                top_w = max(top_w, wt)
            elif kind == 2:
                i = 0.0
                if dt[k] <= 10:
                    i = (cur - oi) / (1 + gi)
                    i = (cur - oi - i2 * i * abs(i) / I_ref) / (1 + gi)
            else:
                i = 0.0
            extra = U_ref * ((d0 if i > .02 else 0.0) + d2 * (i / I_ref) ** 2)
            m = max(int(np.ceil(dt[k] / 5.0)), 1)
            h = dt[k] / m
            s, v = 0.0, 0.0
            for _ in range(m):
                q = R * (1 + al * (Tw - 25)) * i * i + extra * i
                cool = gha * (1 + c2 * (Th - air) / 20) * (Th - air)
                Twm = Tw + .5 * h * (q - gwh * (Tw - Th)) / Cw
                Thm = Th + .5 * h * (gwh * (Tw - Th) + eta * fh + q0 - cool) / Ch
                rh = R * (1 + al * (Twm - 25))
                q = rh * i * i + extra * i
                cool = gha * (1 + c2 * (Thm - air) / 20) * (Thm - air)
                Tw += h * (q - gwh * (Twm - Thm)) / Cw
                Th += h * (gwh * (Twm - Thm) + eta * fh + q0 - cool) / Ch
                s += Thm
                v += rh * i + extra + K * (1 - kb * (Thm - 25) + kT * (Thm - 25) / 20) * (1 + ks * i / I_ref) * wt
                peak = max(peak, Tw)
            Th_mid = s / m
            v /= m
            energy += v * i * dt[k]
            top_i, top_v = max(top_i, abs(i)), max(top_v, v)
            out[k, 0] = (1 + gi) * i + oi + i2 * i * abs(i) / I_ref
        out[k, 1] = v + v0 * V_ref + v1 * v + v2 * v * v / V_ref
        out[k, 2] = Th_mid + bT + t1u * (Th_mid - 25) + t2u * (Th_mid - 25) ** 2 / 20
    end = np.empty(9)
    end[:] = (wt if kind != 1 else 0.0, i, Th, air, v, peak, energy, top_i, top_w)
    return end


@nb.njit(cache=True)
def _sens(base, x, steps, active, th0, gap, duty, kind, coupled, dt, wm, slope, cur, added, ta):
    """Prediction and forward differences for the active coordinates and the two start temperatures, one array."""
    n = len(dt)
    big = np.empty((n, 3, len(active) + 3))
    ends = np.empty((9, len(active) + 3))
    out = np.empty((n, 3))
    ends[:, 0] = _forward(base, x, th0, 0.0, gap, duty, kind, coupled, dt, wm, slope, cur, added, ta, out)
    big[:, :, 0] = out
    for j in range(len(active)):
        y = x.copy()
        y[active[j]] += steps[active[j]]
        ends[:, j + 1] = _forward(base, y, th0, 0.0, gap, duty, kind, coupled, dt, wm, slope, cur, added, ta, out)
        big[:, :, j + 1] = out
    k = len(active) + 1
    ends[:, k] = _forward(base, x, th0, .1, gap, duty, kind, coupled, dt, wm, slope, cur, added, ta, out)
    big[:, :, k] = out
    ends[:, k + 1] = _forward(base, x, th0, 0.0, gap + .1, duty, kind, coupled, dt, wm, slope, cur, added, ta, out)
    big[:, :, k + 1] = out
    return big, ends


TOOL_ROW = {TACH: 0, CLAMP: 1, THERMOMETER: 2, AIR: 3, VOLTMETER: 4}
ALL = np.arange(DIM)


class Setup(OldSetup):
    """Same data as before, plus the voltage reading at rest, which must be zero for a sound sensor."""

    def rows(self):
        super().rows()
        if self.e.kind == REST:
            self.use[:, 1] = True

    def _args(self):
        return (self.th0, self.gap, self.duty, self.e.kind, self.e.coupled, self.dt, self.wm, self.slope, self.e.current, self.e.added_load, self.ta)

    def predict(self, base, x):
        out = np.empty((len(self.dt), 3))
        a = self._args()
        end = _forward(base, x, a[0], 0.0, *a[1:], out)
        y = out[self.use]
        return (np.append(y, end[TOOL_ROW[self.e.tool]]) if self.e.tool != NONE else y), end

    def linear(self, base, x, active=ALL):
        """Prediction, sensitivity to the active coordinates (full width, zeros elsewhere), sensitivity to start temperatures."""
        big, ends = _sens(base, x, STEP_X, active, *self._args())
        Y = big[self.use]
        if self.e.tool != NONE:
            Y = np.vstack([Y, ends[TOOL_ROW[self.e.tool]][None]])
        y0 = Y[:, 0]
        S = np.zeros((len(y0), DIM))
        S[:, active] = (Y[:, 1:len(active) + 1] - y0[:, None]) / STEP_X[active]
        return y0, S, (Y[:, -2:] - y0[:, None]) / .1

    def observed(self, y):
        z = np.stack([y["w"] if self.e.kind == COAST else y["i"], y["V"], y["Th"]], 1)[self.use]
        return np.append(z, y["tool"]) if self.e.tool != NONE else z


TOOL_SD = {VOLTMETER: .05}
VARIANTS = ("nominal", "erratic V", "erratic i", "erratic w", "erratic T", "erratic torque", "anything")


def covariance(s, A, cfg):
    """Nominal noise covariance. The old function does not know the voltmeter, so its row is appended here."""
    if s.e.tool != VOLTMETER:
        C = noise_covariance(s, A, cfg)
        if s.e.kind == COAST and s.e.coupled:  # load ripple is integrated by the free-running shaft (missing in the old model)
            t = np.cumsum(s.dt) - s.dt / 2
            chan = np.nonzero(s.use)[1]
            unit = np.where(chan == 0, 1.0, .05)
            for f in (1 - np.cos(5 * t), np.sin(5 * t)):
                v = cfg["coast_ripple"] * unit * f[np.nonzero(s.use)[0]]
                C = C + np.outer(v, v)
        return C
    fake = object.__new__(type(s))
    fake.__dict__.update(s.__dict__)
    fake.e = _without_tool(s.e)
    C = noise_covariance(fake, A[:-1], cfg)
    out = np.zeros((len(C) + 1,) * 2)
    out[:-1, :-1], out[-1, -1] = C, TOOL_SD[VOLTMETER] ** 2
    return out


def _without_tool(e):
    from dataclasses import replace
    return replace(e, tool=NONE)


def variants(s, S, C, cfg):
    """Covariances of the erratic hypotheses: the component adds an independent error in every bin and a constant one."""
    pick = np.argwhere(s.use)  # (bin, channel) of every row
    n = len(C)
    tool = s.e.tool != NONE
    bins = np.concatenate([pick[:, 0], [-1]]) if tool else pick[:, 0]
    chan = np.concatenate([pick[:, 1], [-1]]) if tool else pick[:, 1]
    coast = s.e.kind == COAST
    same = (bins[:, None] == bins[None]) & (bins[:, None] >= 0)
    both = (bins[:, None] >= 0) & (bins[None] >= 0)

    def add(direction, size):
        v = size * direction
        return C + np.outer(v, v) * (same + .25 * both)

    e = lambda c: (chan == c).astype(float)
    moving = s.e.kind in (RUN, COAST)
    out = [C, add(e(1), cfg["err_V"]), add(e(0) * (not coast), cfg["err_i"])]
    enc = np.where(chan >= 0, S[:, 11], 0.0) if not coast else e(0) * s.duty
    out.append(add(enc, cfg["err_w"]) if moving else C)
    out.append(add(e(2), cfg["err_T"]))
    amps = s.c.get("R", .95)
    out.append(add(e(0) + amps * e(1), cfg["err_torque"]) if s.e.kind == RUN and s.e.coupled else C)
    D = np.diag(np.concatenate([np.diag(C)[:n - tool] * cfg["anything"], [0.0] * tool]))
    out.append(C + D + .25 * np.sqrt(D) @ (both * (chan[:, None] == chan[None])) @ np.sqrt(D))
    return out
