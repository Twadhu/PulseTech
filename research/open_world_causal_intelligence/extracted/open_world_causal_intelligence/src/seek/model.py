"""Inference model: quasi-steady electrical balance, bin-level mechanics, two-node heat balance.

``theta`` holds deviations from the commissioned machine. Local start temperatures are nuisance parameters of each
experiment. All predictions are for measured quantities, so sensor errors are part of the model.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .menu import AIR, CLAMP, COAST, NONE, REST, RUN, STALL, TACH, THERMOMETER

THETA = ("R", "K", "friction", "viscous", "J", "Gwh", "Gha", "Ch", "Cw", "oi", "gi", "gw", "bT", "env", "load", "kappa", "JL", "kb")
I = {k: j for j, k in enumerate(THETA)}
N = len(THETA)
BASE = ("R", "K", "tc", "b", "J", "Gwh", "Gha", "Ch", "Cw", "alpha", "kb", "eta", "JL")
STEP_T = np.full(N, 1e-3)
STEP_T[[I["oi"]]] = 1e-3
STEP_T[[I["bT"], I["env"]]] = .05
STEP_T[I["kb"]] = .02
LOAD0 = 0.05


@nb.njit(cache=True)
def _forward(base, th, loc, kind, coupled, dt, wm, slope, cur, added, ta, out):
    """out[:, 0] current (or encoder speed while coasting), out[:, 1] voltage, out[:, 2] thermistor.
    Returns end values (true speed, true current, housing, air, winding peak, energy, largest current, largest voltage)."""
    R0, K0, tc0, b0, J0, g0, G0, C0, c0, al, kb, eta, jl0 = base
    kb = kb * np.exp(th[17])  # temperature law of the magnet
    R, K = R0 * np.exp(th[0]), K0 * np.exp(th[1])
    tc, b = tc0 * np.exp(th[2]), b0 * np.exp(th[2] + th[3])
    J, gwh, gha = J0 * np.exp(th[4]), g0 * np.exp(th[5]), G0 * np.exp(th[6])
    Ch, Cw = C0 * np.exp(th[7]), c0 * np.exp(th[8])
    oi, gi, gw, bT, env, load0, kappa, JL = th[9], th[10], th[11], th[12], th[13], th[14], th[15], jl0 * np.exp(th[16])
    Th = loc[0]
    Tw = Th + loc[1]
    air = ta + env
    duty = loc[2]
    if not coupled:
        JL = 0.0
    peak, energy, i, w = Tw, 0.0, 0.0, wm[0] / (1 + gw)
    top_i, top_v = 0.0, 0.0
    for k in range(len(dt)):
        rh = R * (1 + al * (Tw - 25))
        ke = K * (1 - kb * (Th - 25))
        if kind == 1:
            m = max(int(dt[k] / .01), 1)
            h = dt[k] / m
            s = 0.0
            for _ in range(m):
                f = tc + b * w + ((load0 * (1 + kappa * (w / duty - 1)) + added) if coupled else 0.0)
                mid = max(w - .5 * h * f / (J + JL), 0.0)
                f = tc + b * mid + ((load0 * (1 + kappa * (mid / duty - 1)) + added) if coupled else 0.0)
                w = max(w - h * f / (J + JL), 0.0)
                s += mid
            w_mean = s / m
            i = 0.0
            out[k, 0], out[k, 1] = (1 + gw) * w_mean, ke * w_mean
            Th_mid = Th
        else:
            if kind == 0:
                w = wm[k] / (1 + gw)
                a = slope[k] / (1 + gw)
                f = tc + b * w + ((load0 * (1 + kappa * (w / duty - 1)) + added) if coupled else 0.0)
                i = (f + (J + JL) * a) / ke
                fh = (tc + b * w) * w
            elif kind == 2:
                w, fh = 0.0, 0.0
                i = 0.0 if dt[k] > 10 else (cur - oi) / (1 + gi)
            else:
                w, fh, i = 0.0, 0.0, 0.0
            m = max(int(np.ceil(dt[k] / 5.0)), 1)
            h = dt[k] / m
            s = 0.0
            v = 0.0
            for _ in range(m):
                rh = R * (1 + al * (Tw - 25))
                # one midpoint step
                q = rh * i * i
                dw, dh = (q - gwh * (Tw - Th)) / Cw, (gwh * (Tw - Th) + eta * fh - gha * (Th - air)) / Ch
                Twm, Thm = Tw + .5 * h * dw, Th + .5 * h * dh
                rh = R * (1 + al * (Twm - 25))
                q = rh * i * i
                Tw += h * (q - gwh * (Twm - Thm)) / Cw
                Th += h * (gwh * (Twm - Thm) + eta * fh - gha * (Thm - air)) / Ch
                s += Thm
                v += rh * i + K * (1 - kb * (Thm - 25)) * w
                peak = max(peak, Tw)
            Th_mid = s / m
            v /= m
            energy += v * i * dt[k]
            top_i, top_v = max(top_i, abs(i)), max(top_v, v)
            out[k, 0], out[k, 1] = (1 + gi) * i + oi, v
        out[k, 2] = Th_mid + bT
    return w if kind != 1 else 0.0, i, Th, air, peak, energy, top_i, top_v


class Setup:
    """Everything needed to predict one experiment: the plan before it is run, or the regressors afterwards."""

    def __init__(self, e, context, y=None):
        self.e, self.c = e, context
        duty = context["duty"]
        self.dt = e.bins[:, 0].copy()
        planned = duty * e.bins[:, 1]
        self.wm = y["w"].copy() if y is not None and e.kind == RUN else planned.copy()
        if e.kind == COAST:
            self.wm = np.full(len(self.dt), duty)
        self.slope = duty * e.bins[:, 2]
        self.ta = y["Ta"] if y is not None else context["Ta"]
        self.th0 = y["Th0"] if y is not None else context["Th"]
        self.gap = context["gap"]  # winding minus housing temperature expected at the start
        self.duty = duty
        self.amps = float(np.mean(y["i"])) if y is not None and e.kind == RUN else context.get("amps", 1.25)
        self.rows()

    def rows(self):
        e, n = self.e, len(self.dt)
        use = np.zeros((n, 3), bool)
        use[:, 2] = e.kind != COAST
        if e.kind in (RUN, COAST):
            use[:, :2] = True
            if e.kind == RUN:  # the averages of a bin that contains a speed step are not steady-state data
                level, still = e.bins[:, 1], e.bins[:, 2] == 0
                use[1:, :2] &= ~(still[1:] & still[:-1] & (level[1:] != level[:-1]))[:, None]
        elif e.kind == REST:
            use[:, 0] = True
        else:
            use[:, 1] = self.dt <= 10
            use[:, 0] = self.dt > 10
        self.use = use

    def predict(self, base, theta, loc=(0.0, 0.0)):
        """loc = (error of the first thermistor reading, error of the winding gap)."""
        out = np.empty((len(self.dt), 3))
        start = np.array([self.th0 - theta[I["bT"]] + loc[0], self.gap + loc[1], self.duty])
        end = _forward(base, theta, start, self.e.kind, self.e.coupled, self.dt, self.wm, self.slope, self.e.current,
                       self.e.added_load, self.ta, out)
        y = out[self.use]
        if self.e.tool != NONE:
            y = np.append(y, {TACH: end[0], CLAMP: end[1], THERMOMETER: end[2], AIR: end[3]}[self.e.tool])
        return y, end

    def linear(self, base, theta):
        """Prediction and sensitivities to theta and to the two local nuisances."""
        y0, _ = self.predict(base, theta)
        S = np.empty((len(y0), N))
        for j in range(N):
            t = theta.copy()
            t[j] += STEP_T[j]
            S[:, j] = (self.predict(base, t)[0] - y0) / STEP_T[j]
        A = np.stack([(self.predict(base, theta, l)[0] - y0) / .1 for l in ((.1, 0.0), (0.0, .1))], 1)
        return y0, S, A

    def observed(self, y):
        z = np.stack([y["w"] if self.e.kind == COAST else y["i"], y["V"], y["Th"]], 1)[self.use]
        return np.append(z, y["tool"]) if self.e.tool != NONE else z


def noise_covariance(setup, A, cfg, correlated=True):
    """White + slowly varying + per-experiment constant model error, plus the marginalised local temperatures."""
    dt = setup.dt
    centre = np.cumsum(dt) - dt / 2
    coast = setup.e.kind == COAST
    blocks = []
    loaded = setup.e.coupled and setup.e.kind == RUN  # the process load is never perfectly steady
    ripple = max(setup.amps, .3) / 1.25
    white = (cfg["w_white"] if coast else cfg["i_white"], cfg["V_white"], cfg["T_white"])
    slow = (0.0 if coast else cfg["i_slow"], cfg["V_slow"], cfg["T_slow"])
    fixed = (cfg["w_model"] if coast else cfg["i_model"], cfg["V_model"], cfg["T_model"])
    n = len(dt)
    full = np.zeros((3 * n, 3 * n))
    lag = np.exp(-np.abs(centre[:, None] - centre[None]) / 10.0)
    for c in range(3):
        block = np.diag(white[c] ** 2 / np.maximum(dt, 1.0))
        if correlated:
            block = block + slow[c] ** 2 * lag + fixed[c] ** 2
        else:
            block = block + np.eye(n) * (slow[c] ** 2 + fixed[c] ** 2)
        if coast and c < 2:  # a wrong friction curve grows along the coast
            ramp = centre / centre[-1] * cfg["coast_load_model" if setup.e.coupled else "coast_model"] * setup.duty * (1.0 if c == 0 else .05)
            block = block + np.outer(ramp, ramp)
        if c < 2 and setup.e.kind == RUN:  # corners of the speed profile are rounded by the speed loop
            block = block + np.diag((cfg["corner"] * setup.slope * (.0055 if c == 0 else .005)) ** 2)
        full[c::3, c::3] = block
    if loaded:  # load fluctuation moves the current, and through the winding resistance also the voltage
        wave = (cfg["i_load_slow"] * ripple) ** 2 * lag + np.diag((cfg["i_load_white"] * ripple) ** 2 / np.maximum(dt, 1.0))
        if not correlated:
            wave = np.diag(np.diag(wave))
        rh = setup.c.get("R", .95)
        full[0::3, 0::3] += wave
        full[1::3, 1::3] += rh * rh * wave
        if correlated:
            full[0::3, 1::3] += rh * wave
            full[1::3, 0::3] += rh * wave
    pick = setup.use.ravel()
    C = full[np.ix_(pick, pick)]
    if setup.e.tool != NONE:
        sd = {TACH: .002 * setup.duty, CLAMP: .01, THERMOMETER: .4, AIR: .3}[setup.e.tool]
        C = np.block([[C, np.zeros((len(C), 1))], [np.zeros((1, len(C))), np.array([[sd * sd]])]])
    return C + A @ np.diag([.17**2, cfg["gap_sd"] ** 2]) @ A.T
