"""EWMA, CUSUM and fixed-threshold charts on parity observations: constant memory, no context."""

from __future__ import annotations

import numpy as np

PART = {0: 4, 2: 2, 3: 0, 4: 3}  # channel -> coordinate named by a maintenance report


def commission_chart(y):
    return float(np.median(y)) if len(y) else 0.0


def run_chart(kind, t, y, level, lam, k, h, margin, *, track=0.0, resets=(), session=1200, sessions=1, cells=1):
    """Same output layout as the zone engine; column 0/1 cross ``margin`` exactly when the chart signals."""
    out = np.zeros((len(t), 10))
    snap = np.full((sessions, 3 * cells + 1), np.nan)
    snap[:, 0] = 1
    ref, z, up, down, waiting, s_next = level, 0.0, 0.0, 0.0, [], 0

    def store(s):
        snap[s, [1, 1 + cells, 1 + 2 * cells]] = 0, 0, ref

    for i in range(len(t)):
        while s_next < sessions and t[i] >= (s_next + 1) * session:
            store(s_next)
            s_next += 1
        if any(s <= t[i] < s + 600 for s in resets):  # verified maintenance: re-read the level
            waiting.append(y[i])
            ref, z, up, down = float(np.median(waiting)), 0.0, 0.0, 0.0
        e = y[i] - ref
        if kind == "cusum":
            up, down = min(max(0.0, up + e - k), 3 * h), min(max(0.0, down - e - k), 3 * h)  # capped so it can recover
            a, b = up / h, down / h
        else:
            z = e if kind == "shewhart" else z + lam * (e - z)
            a, b = z / h, -z / h
            if kind == "adaptive_ewma" and max(a, b) < 1:
                ref += track * e
        out[i, [0, 1, 2, 3, 4, 5, 6]] = max(a, 0.0) * margin, max(b, 0.0) * margin, 1, 1, ref, ref, ref
    while s_next < sessions:
        store(s_next)
        s_next += 1
    return out, snap
