"""MachinePulse side: motor records -> scalar parity observations. No filter, no posterior.

Each observation is (time, channel, value, half_width, context coordinate). Channels:

0 current offset   standstill current minus commissioned zero                       [A]
1 emf              log of the motor constant seen in the idle test                  [log]
2 friction         log of idle friction torque over the commissioned drag model     [log]
3 resistance       log of the loaded resistance, given channels 0 and 1             [log]
4 cooling          housing-to-ambient conductance over commissioned, energy balance [ratio]
5 housing jump     change of housing temperature faster than any heat flow allows   [K]
6 confirmation     1 if the self-test confirms what channel 4 assumed since the last test
"""

from __future__ import annotations

import numpy as np
from numba import njit

ALPHA = 0.0039
CHANNELS = ("offset", "emf", "friction", "resistance", "cooling", "jump")
NC = len(CHANNELS)


@njit(cache=True)
def _put(out, n, t, channel, value, aid, th, air):
    out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4], out[n, 5] = t, channel, value, aid, th, air
    out[n, 6] = 0.0


@njit(cache=True)
def _observe(V, I, I2, W, TH, TA, okE, okT, idle, zero, air, theta, zero_i, block, heat_window, heat_step, capacity, out):
    """Returns the number of observations written to out[:, 6]: t, channel, value, width aid, temperature, airflow."""
    r0, k0, tc, visc, rha, ch, rwh, cw, beta = np.exp(theta)
    store = (ch + cw) * capacity  # housing and winding warm up together
    T = len(V)
    n = 0
    offset, emf, fric, res = 0.0, 0.0, 0.0, 0.0
    b0 = np.zeros(64)
    c0, c1, c2 = np.zeros(400), np.zeros(400), np.zeros(400)
    nz = ni = nb = 0
    gap = 0.0  # winding above housing, first-order model
    th, ta = TH[0], TA[0]
    last_offset, start = 0.0, 0
    tested_res = 0.0
    heat = np.zeros(T + 1)  # cumulative input energy
    rise = np.zeros(T + 1)  # cumulative housing rise
    temp = np.zeros(T)
    amps, sq, w, v = 0.0, 0.0, 0.0, 0.0
    for k in range(T):
        if okT[k]:
            th = TH[k]
        ta = TA[k]
        temp[k] = th
        if okE[k]:
            amps = I[k] - zero_i - offset
            sq = max(I2[k] - 2 * (zero_i + offset) * I[k] + (zero_i + offset) ** 2, 0.0)
            w, v = W[k], V[k]
        hot = 1 + ALPHA * (th + gap - 25)
        kt = k0 * (1 - beta * (th - 25))
        copper = r0 * np.exp(res) * hot * sq
        rub = (tc + visc * w) * np.exp(fric) if w > 1 else 0.0
        heat[k + 1] = heat[k] + gap / rwh + rub * w
        gap += (copper - gap / rwh) / cw
        rise[k + 1] = rise[k] + th - ta
        # Housing jump: median of three now against median of three 8 s ago.
        if k >= 12:
            now = np.median(temp[k - 2:k + 1])
            old = np.median(temp[k - 10:k - 7])
            drift = (heat[k + 1] - heat[k - 7] - (rise[k + 1] - rise[k - 7]) / rha) / ch
            if k % block == 0:
                _put(out, n, k, 5, now - old - drift, 0, th, air[k])
                n += 1
        # Self-test.
        if zero[k] and okE[k] and zero[k - 1]:  # the first standstill second still coasts
            b0[nz] = I[k] - zero_i
            nz += 1
        elif not zero[k] and k and zero[k - 1]:
            if nz >= 2:
                # Late samples win if the window still held coasting current.
                offset = np.median(b0[:nz]) if b0[:nz].max() - b0[:nz].min() < 0.03 else b0[nz - 1]
                _put(out, n, k, 0, offset, 1.0 / nz, th, air[k])
                n += 1
                # The idle test came just before; close it with the fresh offset.
                if ni >= 3:
                    a = np.median(c0[:ni]) - zero_i - offset
                    speed, volt = np.median(c1[:ni]), np.median(c2[:ni])
                    if speed > 50 and a > 0.02:
                        before = fric
                        # A resistance that moved this far since the last test is more likely a jump of the
                        # motor constant seen through the loaded balance. Use the last confirmed value then.
                        if abs(res - tested_res) > 0.3:
                            res = tested_res
                        seen = (volt - r0 * np.exp(res) * hot * a) / speed
                        emf = np.log(max(seen, 1e-6) / kt)
                        tested_res = res
                        _put(out, n, k, 1, emf, 0, th, air[k])
                        n += 1
                        fric = np.log(kt * a / (tc + visc * speed))
                        _put(out, n, k, 2, fric, 1.0 / a, th, air[k])
                        out[n, 7] = volt
                        n += 1
                        # Verdict on everything the energy balance assumed since the previous test.
                        steady = abs(fric - before) < 0.15 and abs(offset - last_offset) < 0.05
                        _put(out, n, k, 6, 1.0 if steady else 0.0, 0, th, air[k])
                        n += 1
                        last_offset = offset
                        if not steady:
                            start = k + 1  # windows may not reach back past an unconfirmed stretch
            nz = ni = 0
        if idle[k] and okE[k] and idle[k - 3]:
            c0[ni], c1[ni], c2[ni] = I[k], W[k], V[k]
            ni += 1
        # Loaded resistance over a short block.
        if not idle[k] and not zero[k]:
            if okE[k] and amps > 0.35 and k > 3:
                b0_ = (v - kt * np.exp(emf) * w) / (r0 * hot * amps)
                c0[200 + nb] = b0_
                c1[200 + nb] = amps
                nb += 1
        if k % block == block - 1:
            if nb >= block // 2:
                med = np.median(c0[200:200 + nb])
                res = np.log(max(med, 0.05))
                _put(out, n, k, 3, res, 1.0 / np.median(c1[200:200 + nb]), th, air[k])
                n += 1
            nb = 0
        # Energy balance over trailing windows: short ones are quick, long ones precise.
        if k % heat_step == heat_step - 1:
            for span in heat_window:
                a = k + 1 - span
                if a < start or air[k] != air[max(a - 1, 0)]:
                    continue
                dT = np.median(temp[k - 4:k + 1]) - np.median(temp[a:a + 5])
                net = heat[k + 1] - heat[a] - store * dT
                up = rise[k + 1] - rise[a]
                if up > 2.0 * span and heat[k + 1] - heat[a] > 0.3 * span:
                    # Conductance relative to commissioning; it stays well behaved when the net flow vanishes.
                    _put(out, n, k, 4, net * rha / up, abs(store * dT) * rha / up, th, air[k])
                    out[n, 6], out[n, 7] = up / span, span
                    n += 1
    return n


def observe(records, model, *, block=10, heat_window=(240, 480, 900), heat_step=30, capacity=None):
    """One array per record: columns t, channel, value, aid, housing temperature, airflow, mean rise,
    idle volts (channel 2) or window length (channel 4)."""
    d, ok = records.data, records.valid
    rows, T = d["V"].shape
    result = []
    for r in range(rows):
        m = records.machine[r]
        out = np.zeros((3 * T // block + (len(heat_window) + 1) * T // heat_step + T // 20 + 100, 8))
        n = _observe(d["V"][r], d["i"][r], d["i2"][r], d["w"][r], d["Th"][r], d["Ta"][r], ok["E"][r], ok["Th"][r],
                     records.idle[r], records.zero[r], records.airflow[r].astype(float), model["theta"][m],
                     model["zero"][m], block, tuple(heat_window), heat_step, 1.0 if capacity is None else float(capacity[m]), out)
        result.append(out[:n].copy())
    return result
