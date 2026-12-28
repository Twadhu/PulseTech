"""MachinePulse side: channel settings, commissioning, alarms and causes for the motor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import product

import numpy as np

from .charts import PART, commission_chart, run_chart
from .engine import INF, SCALE, fresh_zone, run_channel
from .front import CHANNELS, observe

FAULTS = ("resistance", "magnet", "friction", "cooling", "current_sensor", "speed_sensor", "temperature_sensor")


SENSOR_EMF = 0.025  # about 12 K of sensor error times 0.2 %/K; larger shifts need a magnet or encoder fault


@dataclass(frozen=True)
class Channel:
    eps: float  # hard bound on the observation error, calibrated on development machines
    margin: float  # healthy tolerance: a proven fault must exceed it
    cells: int = 1
    radius: float = 1e9  # context distance covered by one cell
    lipschitz: float = 0.0  # bound on the unexplained healthy slope per context unit
    label_step: float = 0.0  # bound on the healthy change between discrete contexts
    slope_prior: float = 0.0  # sd of the commissioned slope prior; 0 = no slope
    aid: float = 0.0  # extra half-width per unit of the front end's own uncertainty aid


@dataclass(frozen=True)
class ZoneSettings:
    offset: Channel = field(default_factory=lambda: Channel(0.016, 0.025))
    emf: Channel = field(default_factory=lambda: Channel(0.0022, 0.005))
    friction: Channel = field(default_factory=lambda: Channel(0.025, 0.13, 24, 2.0, 0.006, 0.0, 0.01, 0.005))
    resistance: Channel = field(default_factory=lambda: Channel(0.032, 0.035, aid=0.03))
    cooling: Channel = field(default_factory=lambda: Channel(0.017, 0.05, 24, 3.0, 0.01, 0.8))
    jump: float = 1.6
    jump_margin: float = 2.0
    growth: float = 1e9  # largest fault growth per hour; huge = no assumption
    patience: int = 3
    reopen: float = 0.35
    windows: tuple = ((240, 0.12, 0.3), (480, 0.10, 0.3), (900, 0.047, 0.3))  # cooling: span, error of heat flows, error of heat capacity
    certified: bool = True  # reference moves only by certificate
    retain: float = 0.0
    # Channels without healthy context dependence: (channel, EWMA rate, limit). Empty = zones everywhere.
    charts: tuple = ((0, 1.0, 0.025), (1, 1.0, 0.005), (3, 0.2, 0.045))
    compensate: bool = False  # only read by a friction chart
    allowance: float = 0.0  # slope bound granted to that chart, per degree from commissioning
    two_phase: bool = True  # cooling learns provisionally until the next self-test confirms its inputs

    def channels(self):
        return [getattr(self, c) for c in CHANNELS[:5]]


def conductance_interval(g, stored, eps, aid):
    """Heat flows are known to a fraction eps, the heat capacity to a fraction aid.

    The bound is on conductance, where the balance is linear. In log resistance the interval is lopsided:
    a net flow near zero proves a large resistance from below and says nothing from above.
    """
    slack = eps * (np.abs(g) + stored) + aid * stored
    low, high = -np.log(np.maximum(g + slack, 0.05)), -np.log(np.maximum(g - slack, 0.05))
    high = np.where(g - slack <= 0.05, 6.0, high)
    return (low + high) / 2, (high - low) / 2


class ZoneMonitor:
    def __init__(self, settings: ZoneSettings | None = None):
        self.settings = settings or ZoneSettings()
        self.spans = tuple(int(w[0]) for w in self.settings.windows)

    # context of each channel: (continuous coordinate, discrete label)
    @staticmethod
    def _context(channel, rows):
        if channel == 2:
            return rows[:, 4], np.zeros(len(rows))
        if channel == 4:
            return rows[:, 6], np.round(rows[:, 5] / 0.25)
        return np.zeros(len(rows)), np.zeros(len(rows))

    def _interval(self, channel, rows):
        """Centre and half-width of the value interval that the error bound allows, without the channel's own eps."""
        if channel != 4:
            return rows[:, 2], self.settings.channels()[channel].aid * rows[:, 3]
        eps, aid = np.zeros(len(rows)), np.zeros(len(rows))
        for span, e, a in self.settings.windows:
            eps, aid = eps + (rows[:, 7] == span) * e, aid + (rows[:, 7] == span) * a
        return conductance_interval(rows[:, 2], rows[:, 3], eps, aid)

    def _use(self, channel, rows):
        if channel == 2:
            return np.abs(rows[:, 7] - 18.0) < 1.0  # same test voltage as in operation
        return np.ones(len(rows), bool)

    def commission(self, records, model):
        self.model, self.state, self.slope = model, [], []
        for r, rows in enumerate(observe(records, model, heat_window=self.spans)):
            assert records.machine[r] == r
            state, slopes = [], []
            for c, ch in enumerate(self.settings.channels()):
                q = rows[rows[:, 1] == c]
                x, _ = self._context(c, q)
                slope = 0.0
                if ch.slope_prior:  # ridge slope, one intercept per test voltage
                    level = np.round(q[:, 7] / 3)
                    X = np.c_[x - 40] + 0.0
                    Y = q[:, 2].copy()
                    for v in np.unique(level):
                        s = level == v
                        X[s] -= X[s].mean(0)
                        Y[s] -= Y[s].mean()
                    weight = (ch.eps / 3) ** 2
                    slope = float((X[:, 0] @ Y) / (X[:, 0] @ X[:, 0] + weight / ch.slope_prior**2))
                slopes.append(slope)
                size = 2 + ch.cells
                state.append((np.stack([fresh_zone(size), fresh_zone(size)]), np.zeros(ch.cells), np.zeros(ch.cells),
                              np.zeros(1, np.int64), np.zeros(ch.cells)))
            self.state.append(state)
            self.slope.append(slopes)
            for c in range(5):
                self._channel(r, c, rows, state[c], clean_until=1e9, resets=(), session=10**9, sessions=1)
        return self

    def _channel(self, machine, c, rows, state, *, clean_until, resets, session, sessions):
        ch, s = self.settings.channels()[c], self.settings
        q = rows[(rows[:, 1] == c)]
        q = q[self._use(c, q)]
        for k, lam, limit in s.charts:
            if k == c:
                y = q[:, 2]
                if c == 2 and s.compensate:  # the non-learning rival: remove the commissioned temperature slope, then chart
                    y = y - self.slope[machine][c] * (self._context(c, q)[0] - 40.0)
                if clean_until > 1e8:
                    state[4][0] = commission_chart(y)
                elif c == 2 and s.compensate and s.allowance:  # same assumptions as a zone, but no memory
                    d = y - state[4][0]
                    y = state[4][0] + np.sign(d) * np.maximum(np.abs(d) - s.allowance * np.abs(self._context(c, q)[0] - 40.0), 0)
                at = [t for t, mask in resets if c in PART and mask[PART[c]]]
                out, snap = run_chart("ewma", q[:, 0], y, state[4][0], lam, 0.0, limit, ch.margin, resets=at,
                                      session=session, sessions=sessions, cells=ch.cells)
                return q[:, 0].astype(int), out, snap
        x, label = self._context(c, q)
        interval = {0: 240, 1: 240, 2: 240, 3: 10, 4: 30}[c]
        growth = INF if s.growth > 1e6 else max(1, int(np.ceil(s.growth * interval / 3600 * SCALE)))
        votes = rows[rows[:, 1] == 6]
        if c in PART:
            at = np.array([t for t, mask in resets if mask[PART[c]]], float)
        else:
            at = np.array([t for t, mask in resets if mask[1] or mask[5]], float)
        D, cx, cl, count, center = state
        value, half = self._interval(c, q)
        out, snap = run_channel(q[:, 0], value, half, x, label, np.ones(len(q), bool),
                                self.slope[machine][c], 40.0 if c == 2 else 0.0, ch.eps, ch.lipschitz,
                                int(ch.label_step * SCALE), ch.radius, ch.cells, growth, s.patience, clean_until,
                                at, at + 600.0, int(s.reopen * SCALE), session, sessions, D, cx, cl, count, center,
                                int(1.0 * SCALE), s.certified, int(np.ceil(s.retain * SCALE)) if s.retain else 0,
                                *((votes[:, 0], votes[:, 2] > 0) if c == 4 and s.two_phase else (np.zeros(0), np.zeros(0, bool))))
        return q[:, 0].astype(int), out, snap

    def score(self, records, keep=5, maintenance=None, session=1200):
        rows, T = records.data["V"].shape
        K, grid = (T + keep - 1) // keep, np.arange(0, T, keep)
        sessions = T // session
        self.proven = np.zeros((rows, K, 6, 2), np.float32)  # proven fault size, up and down
        self.healthy = np.zeros((rows, K, 5, 2), np.float32)  # certified healthy interval at the current context
        self.code = np.zeros((rows, K, 5), np.int8)
        self.cells = np.zeros((rows, 5), int)
        self.commits, self.seen = np.zeros((rows, 5), int), np.zeros((rows, 5), int)
        self.ref = np.zeros((rows, K, 7), np.float32)
        self.tested, self.cell = [()] * rows, np.full((rows, K), -1)  # friction channel, for situation()
        self.commissioned = [int(self.state[m][2][3][0]) for m in records.machine]
        width = 3 * 24 + 1
        self.snap = np.full((rows, sessions, 2 * width + 2), np.nan)
        for r, observed in enumerate(observe(records, self.model, heat_window=self.spans)):
            m = records.machine[r]
            for c in range(5):
                state = tuple(a.copy() for a in self.state[m][c])
                t, out, snap = self._channel(m, c, observed, state, clean_until=-1, session=session, sessions=sessions,
                                             resets=maintenance[r] if maintenance else ())
                if not len(t):
                    continue
                at = np.searchsorted(t, grid, side="right") - 1
                seen = at >= 0
                a = out[np.maximum(at, 0)]
                for d in range(2):
                    self.proven[r, :, c, d] = np.where(seen & (a[:, 2 + d] > 0), a[:, d], 0)
                    self.healthy[r, :, c, d] = np.where(seen, a[:, 4 + d], 0)
                if c == 2:
                    self.tested[r], self.cell[r] = t, np.where(seen, a[:, 8], -1)
                self.code[r, :, c] = np.where(seen, a[:, 7], 0)
                self.cells[r, c], self.commits[r, c], self.seen[r, c] = state[3][0], out[-1, 9] if len(out) else 0, len(out)
                if c in (2, 4):
                    j = 2 if c == 2 else 3
                    self.ref[r, :, j] = np.where(seen, a[:, 6], 0)
                    self.snap[r, :, (c == 4) * width:(c == 4) * width + width] = _pad(snap, width)
                    self.snap[r, :, 2 * width + (c == 4)] = self.slope[m][c]
            jumps = observed[observed[:, 1] == 5]
            total, last, level = 0.0, -99, np.zeros(len(jumps))
            for q, (t, value) in enumerate(jumps[:, [0, 2]]):
                if abs(value) > self.settings.jump and t - last > 10 and t > 20:
                    total, last = total + value, t
                level[q] = total
            at = np.searchsorted(jumps[:, 0], grid, side="right") - 1
            level = np.where(at >= 0, level[np.maximum(at, 0)], 0)
            self.proven[r, :, 5, 0], self.proven[r, :, 5, 1] = level, -level
        limit = np.array([c.margin for c in self.settings.channels()] + [self.settings.jump_margin])
        self.ratio = self.proven / limit[:, None]
        return 4.0 * self.ratio.max((2, 3))  # the benchmark alarms above 4

    def situation(self, keep=5, known=0.20, test_period=240):
        """What the friction channel would tell an operator at every sample.

        Reads stored outputs only; no alarm, verdict or learned value depends on it.
        """
        proven, width = self.proven[:, :, 2].max(-1), self.healthy[:, :, 2, 1] - self.healthy[:, :, 2, 0]
        fault = self.ratio[:, :, 2].max(-1) > 1
        rows, K = fault.shape
        out = np.where(width <= known, "known context", "provisional context").astype("<U24")
        wait = 2 * test_period // keep
        for r in range(rows):
            steps = np.zeros(K, bool)
            t = np.asarray(self.tested[r]) // keep
            steps[t[t < K]] = True
            since = np.arange(K) - np.maximum.accumulate(np.where(steps, np.arange(K), -10**6))
            cell, last = self.cell[r], -1
            seen = set(range(self.commissioned[r]))  # contexts with an observation before this record
            for k in range(K):
                if cell[k] != last and cell[k] >= 0:
                    if cell[k] not in seen:
                        fresh = k
                        while fresh < K and cell[fresh] == cell[k]:
                            out[r, fresh] = "unseen context"
                            fresh += 1
                    seen.add(cell[k])
                    last = cell[k]
            start = None
            for k in range(K):
                if not fault[r, k]:
                    start = None
                    continue
                if start is None:  # abrupt: most of the proven size arrived within one test period
                    start = k
                    before = proven[r, max(0, k - test_period // keep - 1)]
                    kind = "abrupt fault" if proven[r, k] - before > 0.75 * proven[r, k] and proven[r, k] > 0.15 else "gradual fault"
                out[r, k] = kind
            out[r, since > wait] = "unreliable observation"
            out[r, self.code[r, :, 2] == 1] = "unreliable observation"
        return out

    def verdict(self, row, sample):
        """Every cause set that the proven channel displacements allow."""
        z = self.ratio[row, sample] > 1
        size = self.proven[row, sample]
        menus = []
        if z[0].any():
            menus.append(("current_sensor",))
        if z[1].any():
            # A housing-sensor error shifts the temperature-corrected motor constant by beta * error.
            emf = size[1, 0] - size[1, 1]
            heat = size[4, 0] - size[4, 1]
            if z[5].any() or (abs(emf) < SENSOR_EMF and z[4].any() and emf * heat > 0):
                pass  # one sensor error explains both
            elif abs(emf) < SENSOR_EMF:
                menus.append(("magnet", "speed_sensor", "temperature_sensor"))
            else:
                menus.append(("magnet", "speed_sensor"))
        if z[2].any():
            emf = size[1, 0] - size[1, 1]
            left = size[2, 0] - size[2, 1] + emf  # a weak magnet also needs more current
            if abs(left) > self.settings.friction.margin or not z[1].any():
                menus.append(("friction",))
        if z[3].any():
            menus.append(("resistance",))
        if z[5].any():
            menus.append(("temperature_sensor",))
        elif z[4].any():
            emf = size[1, 0] - size[1, 1]
            sensor_only = z[1].any() and abs(emf) < SENSOR_EMF and emf * (size[4, 0] - size[4, 1]) > 0
            menus.append(("temperature_sensor",) if sensor_only else ("cooling", "temperature_sensor"))
        if not menus:
            return "healthy", []
        sets = {frozenset(p) for p in product(*menus)}
        return ("fault" if len(sets) == 1 else "ambiguous"), sorted(sets, key=sorted)


def _pad(snap, width):
    """Rows of (count, x.., label.., centre..) to a fixed layout for 24 cells."""
    cells = (snap.shape[1] - 1) // 3
    out = np.full((len(snap), width), np.nan)
    out[:, 0] = snap[:, 0]
    for part in range(3):
        out[:, 1 + part * 24:1 + part * 24 + cells] = snap[:, 1 + part * cells:1 + (part + 1) * cells]
    return out


def reference_at(snap, phi):
    """Learned healthy friction and cooling at benchmark context features phi (..., 5)."""
    shape = np.broadcast_shapes(snap.shape[:-1], phi.shape[:-1])
    snap, phi = np.broadcast_to(snap, shape + snap.shape[-1:]), np.broadcast_to(phi, shape + phi.shape[-1:])
    result = np.zeros(shape + (2,))
    temperature, rise, air = 45 + 30 * phi[..., 0], 25 + 25 * phi[..., 4], np.round(phi[..., 2] / 0.25)
    for j, (x, label) in enumerate(((temperature, np.zeros(shape)), (rise, air))):
        part = snap[..., j * 73:(j + 1) * 73]
        cx, cl, centre = (part[..., 1 + a * 24:1 + (a + 1) * 24] for a in range(3))
        far = np.where(np.isnan(cx), 1e9, np.abs(cx - x[..., None]) + 1e3 * (cl != label[..., None]))
        best = np.argmin(far, -1)[..., None]
        value = np.take_along_axis(centre, best, -1)[..., 0]
        slope = snap[..., 146 + j]
        result[..., j] = np.nan_to_num(value) + slope * (x - 40.0) * (j == 0)
    return result


def settings_from(config):
    fields = {k: Channel(**v) if isinstance(v, dict) else tuple(map(tuple, v)) if k in ("windows", "charts") else v for k, v in config.items()}
    return ZoneSettings(**fields)


def settings_dict(settings):
    return asdict(settings)
