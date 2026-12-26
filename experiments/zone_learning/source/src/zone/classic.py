"""Conventional monitors on the same parity observations, for matched comparison."""

from __future__ import annotations

import numpy as np

from .charts import PART, commission_chart, run_chart
from .monitor import ZoneMonitor, ZoneSettings


class ClassicMonitor(ZoneMonitor):
    """kind: shewhart, ewma, cusum (fixed commissioned reference) or adaptive_ewma (tracking reference, gated by alarms)."""

    def __init__(self, kind, config):
        super().__init__(ZoneSettings())
        self.kind, self.config = kind, config

    def _channel(self, machine, c, rows, state, *, clean_until, resets, session, sessions):
        q = rows[rows[:, 1] == c]
        q = q[self._use(c, q) & ((c != 4) | (q[:, 7] == 240))]  # averaging charts need no long windows
        ch = self.settings.channels()[c]
        value = -np.log(np.maximum(q[:, 2], 0.2)) if c == 4 else q[:, 2]
        if clean_until > 1e8:
            state[4][0] = commission_chart(value)
        at = [t for t, mask in resets if c in PART and mask[PART[c]]]
        track = self.config.get("track", 0.0)
        out, snap = run_chart(self.kind, q[:, 0], value, state[4][0], self.config["lam"][c], self.config["k"][c], self.config["h"][c],
                              ch.margin, track=track[c] if isinstance(track, list) else track, resets=at, session=session,
                              sessions=sessions, cells=ch.cells)
        return q[:, 0].astype(int), out, snap
