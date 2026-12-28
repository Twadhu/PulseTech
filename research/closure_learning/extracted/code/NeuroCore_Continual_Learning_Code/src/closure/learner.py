"""Closure learning: healthy knowledge varies with context, never with time.

One Gaussian posterior over

    x = [thermal state (4) | persistent faults f (7) | anchor offsets o (7) | context map w (m)]

Physical coordinate j is ``q_j = f_j + o_j + sum_a w_ja phi_a(context)``. The three terms
enter every measurement identically; only their priors differ:

* ``f`` may walk in time but not with context: degradation persists across contexts;
* ``w`` may vary with context but not in time: healthy behaviour is repeatable;
* ``o`` is fixed; only an externally verified event may open its variance.

Nothing gates learning. In a new context the split between ``f`` and ``w`` is uncertain and
that uncertainty is carried by their cross-covariance. Returning to a known context reveals
``f`` alone, and the same covariance then corrects what was provisionally learned.

With no map (m = 0) this is numerically the frozen anchored monitor; a test checks that.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numba import njit

from .frozen.anchored import INSUFFICIENT, FaultSpace, diagnose
from .frozen.motor_monitor import ALPHA, FAULTS
from .frozen.motor_monitor import Settings as FrozenSettings

F0, O0, W0 = 4, 11, 18
FEATURES = ("temperature", "temperature^2", "airflow", "speed", "rise")
# Which healthy context effects are physically possible (coordinate, feature).
MAP = tuple([(2, a) for a in range(5)] + [(3, a) for a in range(5)] + [(0, 0), (1, 0)])


@dataclass(frozen=True)
class Settings:
    base: FrozenSettings = field(default_factory=FrozenSettings)
    map: tuple = MAP
    map_sd: tuple = (0.35,) * 10 + (0.03, 0.03)
    offset_sd: float = 0.10  # opened only by commissioning or verified maintenance
    fresh: bool = False  # restart (rather than widen) the fault state at a jump
    offset_walk: float = 0.0  # > 0 makes the healthy baseline drift in time (a baseline, not the method)


FROZEN = Settings(map=(), map_sd=())


def features(records):
    """Context from measurements only. Zero near commissioning conditions."""
    th, ok = records.data["Th"].copy(), records.valid["Th"]
    w, okw = records.data["w"].copy(), records.valid["E"]
    for x, good in ((th, ok), (w, okw)):
        index = np.where(good, np.arange(x.shape[1]), 0)
        np.maximum.accumulate(index, axis=1, out=index)
        x[:] = np.take_along_axis(x, index, 1)
    heat = (th - 45) / 30
    return np.stack([heat, heat**2 - 0.2, records.airflow, (w - 250) / 150,
                     (th - records.data["Ta"] - 25) / 25], -1)


@njit(cache=True)
def _scalar(x, P, h, innovation, variance, surprise, rate):
    n = len(x)
    ph = P @ h
    total = variance
    for a in range(n):
        total += h[a] * ph[a]
    for a in range(n):
        g = ph[a] / total
        x[a] += g * innovation
        for b in range(n):
            P[a, b] -= g * ph[b]
    return (1 - rate) * surprise + rate * min(innovation * innovation / total, 25.0)


@njit(cache=True)
def _filter(V, I, I2, W, TH, TA, TQ, okE, okT, okQ, idle, zero, phi, theta, zero_i, vsd, cal, use, wc, wf,
            x, P, walk, widen, event_level, s_volt, s_temp, s_fric, s_torq, skew2,
            m_time, m_mask, m_var, m_len, fresh, keep, mean, cov, ref, refvar, snap_every, snaps_x, snaps_P, events):
    n, T, nw = len(x), len(V), len(wc)
    r0, k0, tc, visc, rha, ch, rwh, cw, beta = np.exp(theta)
    use_heat, use_test, use_torque = use
    surprise = 1.0
    r_volt = max(vsd, s_volt) ** 2
    li, ls, lw = I[0] - zero_i, I2[0] - 2 * zero_i * I[0] + zero_i**2, W[0]
    h, a1, a2 = np.zeros(n, x.dtype), np.zeros(n, x.dtype), np.zeros(n, x.dtype)
    q = np.zeros(7)
    quiet_until = -1
    out = 0
    for k in range(T):
        for e in range(len(m_time)):
            if m_time[e] == k:  # verified maintenance: a new part, hence a new anchor
                for j in range(7):
                    if m_mask[e, j]:
                        for s in (F0 + j, O0 + j):
                            P[s, :] = 0
                            P[:, s] = 0
                        x[F0 + j] = 0
                        x[O0 + j] = 0
                        P[F0 + j, F0 + j] = 1e-4 * m_var[j]  # never exactly singular
                        P[O0 + j, O0 + j] = m_var[j]
                quiet_until = k + m_len
        seen = okE[k]
        i_b, w_b = li, lw
        if seen:
            li = I[k] - zero_i
            ls = I2[k] - 2 * zero_i * I[k] + zero_i**2
            lw = W[k]
        i, sq, w = li, ls, lw
        f = phi[k]

        q[:] = x[F0:F0 + 7] + x[O0:O0 + 7]
        for a in range(nw):
            q[wc[a]] += x[W0 + a] * f[wf[a]]
        ambient = TA[k] if use_heat else 25.0
        hot = 1 + ALPHA * (x[0] - 25)
        r = r0 * np.exp(q[0])
        ti, tw = i - q[4], w * np.exp(-q[5])
        tsq = max(sq - 2 * q[4] * i + q[4] ** 2, 0.0)
        drag = (tc + visc * tw) * np.exp(q[2]) if tw > 1 else 0.0
        copper = r * hot * tsq
        rw, rg, cap = rwh * np.exp(x[3]), rha * np.exp(q[3]), ch * np.exp(x[2])
        flow, leak = (x[0] - x[1]) / rw, (x[1] - ambient) / rg
        net = flow + drag * tw - leak
        a1[:] = 0
        a2[:] = 0
        a1[0], a1[1] = 1 + (r * ALPHA * tsq - 1 / rw) / cw, 1 / rw / cw
        a1[3], a1[F0], a1[F0 + 4] = flow / cw, copper / cw, -2 * r * hot * ti / cw
        a2[0], a2[1] = 1 / rw / cap, 1 + (-1 / rw - 1 / rg) / cap
        a2[3], a2[2] = -flow / cap, -net / cap
        a2[F0 + 2], a2[F0 + 3] = drag * tw / cap, leak / cap
        a2[F0 + 5] = -(drag + (visc * tw * np.exp(q[2]))) * tw / cap
        for row in (a1, a2):
            for j in range(7):
                row[O0 + j] = row[F0 + j]
            for a in range(nw):
                row[W0 + a] = row[F0 + wc[a]] * f[wf[a]]
        x[0] += (copper - flow) / cw
        x[1] += net / cap
        p1, p2 = P @ a1, P @ a2
        v11, v12, v22 = a1 @ p1, a1 @ p2, a2 @ p2
        for a in range(2, n):
            P[0, a] = P[a, 0] = p1[a]
            P[1, a] = P[a, 1] = p2[a]
        P[0, 0], P[0, 1], P[1, 0], P[1, 1] = v11, v12, v12, v22
        settling = k < quiet_until
        for a in range(n):
            if not (settling and F0 <= a < F0 + 7):
                P[a, a] += walk[a]

        for step in range(3):
            for j in range(7):
                q[j] = x[F0 + j] + x[O0 + j]
            for a in range(nw):
                q[wc[a]] += x[W0 + a] * f[wf[a]]
            h[:] = 0
            if step == 0:
                if not seen or ((not use_test) and (zero[k] or idle[k])):
                    continue
                r = r0 * np.exp(q[0])
                hot = 1 + ALPHA * (x[0] - 25)
                emf = k0 * np.exp(q[1]) * (1 - beta * (x[1] - 25)) * w * np.exp(-q[5])
                amps = i - q[4]
                h[0], h[1] = r * ALPHA * amps, -beta * k0 * np.exp(q[1] - q[5]) * w
                h[F0], h[F0 + 1], h[F0 + 5], h[F0 + 4] = r * hot * amps, emf, -emf, -r * hot
                nu = V[k] - r * hot * amps - emf
                var = r_volt + skew2 * ((r0 * (i - i_b)) ** 2 + (k0 * (w - w_b)) ** 2)
            elif step == 1:
                if not use_heat or not okT[k]:
                    continue
                h[1] = h[F0 + 6] = 1.0
                nu, var = TH[k] - x[1] - q[6], s_temp**2
            else:
                steady = seen and abs(w - w_b) < 3.0 and w > 50 and k > 0
                load, var, known = 0.0, s_fric**2, use_test and idle[k] and steady
                if use_torque and steady and okQ[k] and not idle[k] and not zero[k]:
                    load, var, known = cal[0] + cal[1] * TQ[k], s_torq**2, True
                if not known:
                    continue
                ke = k0 * np.exp(q[1]) * (1 - beta * (x[1] - 25))
                amps, om = i - q[4], w * np.exp(-q[5])
                drag = (tc + visc * om) * np.exp(q[2])
                h[F0 + 1], h[F0 + 4], h[F0 + 2] = ke * amps, -ke, -drag
                h[F0 + 5] = visc * om * np.exp(q[2])
                nu = -(ke * amps - drag - load - 2.0e-4 * (w - w_b))
            for j in range(7):
                h[O0 + j] = h[F0 + j]
            for a in range(nw):
                h[W0 + a] = h[F0 + wc[a]] * f[wf[a]]
            surprise = _scalar(x, P, h, nu, var, surprise, 0.2)
        if k > 2 and surprise > event_level and not settling:
            for j in range(7):
                if fresh:  # a jump: the old fault state says nothing about the new one
                    P[F0 + j, :] = 0
                    P[:, F0 + j] = 0
                    x[F0 + j] = 0
                P[F0 + j, F0 + j] += widen[j]
            surprise = 1.0
            events[0] += 1
        if k % 60 == 0:
            for a in range(n):
                for b in range(a):
                    P[a, b] = P[b, a] = 0.5 * (P[a, b] + P[b, a])
        if k % keep == 0:
            for j in range(7):
                mean[out, j] = x[F0 + j]
                for l in range(7):
                    cov[out, j, l] = P[F0 + j, F0 + l]
                ref[out, j] = x[O0 + j]
            for a in range(nw):
                ref[out, wc[a]] += x[W0 + a] * f[wf[a]]
            for j in range(2, 4):  # uncertainty of the learned healthy friction and cooling
                h[:] = 0
                h[O0 + j] = 1
                for a in range(nw):
                    if wc[a] == j:
                        h[W0 + a] = f[wf[a]]
                refvar[out, j - 2] = h @ (P @ h)
            out += 1
        if (k + 1) % snap_every == 0:
            s = (k + 1) // snap_every - 1
            snaps_x[s] = x
            snaps_P[s] = P


@njit(cache=True)
def box_distance(mean, cov, half, sweeps=40):
    """Numba version of the frozen composite test, over a leading axis."""
    T, d = mean.shape
    out = np.empty(T)
    for k in range(T):
        sc = np.sqrt(np.diag(cov[k]))
        C = cov[k] / np.outer(sc, sc) + 1e-9 * np.eye(d)
        target, bound = mean[k] / sc, half / sc
        point = np.minimum(np.maximum(target, -bound), bound)
        if np.all(np.abs(target) <= bound):
            out[k] = 0.0
            continue
        Q = np.linalg.inv(C)
        for _ in range(sweeps):
            change = 0.0
            for j in range(d):
                g = 0.0
                for l in range(d):
                    g += Q[j, l] * (point[l] - target[l])
                new = min(max(point[j] - g / Q[j, j], -bound[j]), bound[j])
                change = max(change, abs(new - point[j]))
                point[j] = new
            if change < 1e-9:
                break
        e = point - target
        out[k] = e @ (Q @ e)
    return out


@dataclass
class Result:
    mean: np.ndarray  # (rows, K, 7) persistent fault
    cov: np.ndarray
    ref: np.ndarray  # (rows, K, 7) learned healthy displacement at the current context
    refvar: np.ndarray
    snap_x: np.ndarray
    snap_P: np.ndarray
    events: np.ndarray


def initial(settings, pinned=False):
    n = W0 + len(settings.map)
    P = np.zeros((n, n))
    design = np.asarray(settings.base.design)
    sd = np.zeros(n)
    if pinned:  # commissioning: declared healthy, so offsets and map may move but faults may not
        sd[O0:O0 + 4] = settings.offset_sd
        sd[W0:] = settings.map_sd
    else:
        sd[F0:F0 + 7] = settings.base.prior_ratio * design
    sd[[2, 3]] = 0.05
    P[np.arange(n), np.arange(n)] = sd**2
    return np.zeros(n), P


def run(records, model, settings, *, sensors=("Th", "test"), knowledge=None, pinned=False, keep=5,
        snap_every=1200, maintenance=None, dtype=float):
    """knowledge: (x, P) per machine from ``learn_commissioning``. maintenance: per row [(t, mask)]."""
    base = settings.base
    rows, T = records.data["V"].shape
    n, design = W0 + len(settings.map), np.asarray(base.design)
    K = (T + keep - 1) // keep
    out = Result(np.empty((rows, K, 7), np.float32), np.empty((rows, K, 7, 7), np.float32),
                 np.empty((rows, K, 7), np.float32), np.empty((rows, K, 2), np.float32),
                 np.empty((rows, T // snap_every, n)), np.empty((rows, T // snap_every, n, n)),
                 np.zeros((rows, 1), int))
    walk, widen = np.zeros(n), np.zeros(7)
    walk[:2] = np.square(base.thermal_walk)
    if not pinned:
        walk[F0:F0 + 7] = np.square(np.asarray(base.walk_ratio) * design)
        walk[O0:O0 + 7] = np.square(settings.offset_walk * design)
        widen = np.square(np.asarray(base.event_ratio) * design)
    phi = features(records)
    use = tuple(s in sensors for s in ("Th", "test", "torque"))
    wc = np.array([c for c, _ in settings.map], int)
    wf = np.array([a for _, a in settings.map], int)
    d, ok = records.data, records.valid
    for r in range(rows):
        m = records.machine[r]
        x, P = initial(settings, pinned)
        if knowledge is not None:
            kx, kP = knowledge[0][m], knowledge[1][m]
            x[O0:], P[O0:, O0:] = kx[O0:], kP[O0:, O0:]
        start = d["Th"][r, 0] if use[0] else 40.0
        x[1], x[0] = start, start + (0.0 if pinned else 3.0)
        P[0, 0], P[1, 1] = (16.0, 0.49) if use[0] else (625.0, 400.0)
        plan = maintenance[r] if maintenance else []
        mt = np.array([t for t, _ in plan], int)
        mm = np.array([mask for _, mask in plan], bool).reshape(len(plan), 7)
        x, P = x.astype(dtype), P.astype(dtype)
        _filter(d["V"][r], d["i"][r], d["i2"][r], d["w"][r], d["Th"][r], d["Ta"][r], d["torque"][r],
                ok["E"][r], ok["Th"][r], ok["torque"][r], records.idle[r], records.zero[r], phi[r],
                model["theta"][m], model["zero"][m], model["voltage_sd"][m], model["torque_cal"][m],
                use, wc, wf, x, P, walk, widen, base.event_level, base.voltage_floor, base.temperature_sd,
                base.friction_sd, base.torque_sd, base.timing_uncertainty**2, mt, mm,
                np.square(np.array([0.1, 0.1, 0.2, 0.2, 0.03, 0.02, 1.0])), 600, settings.fresh, keep, out.mean[r], out.cov[r],
                out.ref[r], out.refvar[r], snap_every, out.snap_x[r], out.snap_P[r], out.events[r])
    return out


def learn_commissioning(records, model, settings, sensors=("Th", "test")):
    """Start the context map from the declared-healthy commissioning run."""
    T = records.data["V"].shape[1]
    res = run(records, model, settings, sensors=sensors, pinned=True, snap_every=T)
    return res.snap_x[:, -1], res.snap_P[:, -1]


def statistic(mean, cov, margin):
    return np.stack([box_distance(m.astype(float), c.astype(float), np.asarray(margin, float))
                     for m, c in zip(mean, cov, strict=True)])


@dataclass(frozen=True)
class ClosureSettings:
    """The proposed mechanism: one posterior rule run at two assumed drift speeds.

    ``discrepancy`` is the residual healthy model error (sd per coordinate) that the context
    map cannot represent. It is added when judging, never when learning.
    """

    margin: tuple = (0.035, 0.005, 0.13, 0.05, 0.025, 0.005, 0.8)
    slow: tuple = (0.001, 0.001, 0.001, 0.003, 0.001, 0.001, 0.003)
    fast: tuple = (0.012,) * 7
    discrepancy: tuple = (0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.8)
    threshold: float = 4.0
    fresh: bool = True
    isolation: str = "fast"  # who names the cause: "fast" member first, causes fitting "both", or "either"
    learn: bool = True  # False: same filter, margins and sensors, but no context map

    def members(self):
        for walk in dict.fromkeys((tuple(self.slow), tuple(self.fast))):
            base = replace(FrozenSettings(), walk_ratio=walk, margin=tuple(self.margin))
            plain = {} if self.learn else {"map": (), "map_sd": ()}
            yield Settings(base=base, fresh=self.fresh, **plain)


class ClosureMonitor:
    """Two timescales of one posterior. Alarm if either rejects the healthy box."""

    def __init__(self, settings: ClosureSettings | None = None, sensors=("Th", "test")):
        self.settings, self.sensors = settings or ClosureSettings(), sensors
        self.members = list(self.settings.members())
        self.space = FaultSpace(FAULTS, tuple(self.settings.margin), FrozenSettings().design)
        self.extra = np.diag(np.square(self.settings.discrepancy))

    def commission(self, records, model):
        self.model = model
        self.knowledge = [learn_commissioning(records, model, s, self.sensors) if self.settings.learn else None
                          for s in self.members]
        return self

    def score(self, records, **options):
        self.results = [run(records, self.model, s, sensors=self.sensors, knowledge=k, **options)
                        for s, k in zip(self.members, self.knowledge, strict=True)]
        self.statistics = [statistic(r.mean, r.cov + self.extra, self.settings.margin) for r in self.results]
        return np.max(self.statistics, axis=0)

    def verdict(self, row, sample):
        """(status, candidate sets).

        Whether anything is wrong is judged with the model discrepancy included. Which cause fits
        is judged without it: unequal added variances would favour one cause over another.
        """
        found, status = [], "healthy"
        for result, stat in zip(self.results, self.statistics, strict=True):
            d = diagnose(result.mean[row, sample].astype(float), result.cov[row, sample].astype(float),
                         self.space, self.settings.threshold)
            if stat[row, sample] > self.settings.threshold and d.candidates:
                found.append({frozenset(c) for c in d.candidates})
            elif d.status == INSUFFICIENT:
                status = INSUFFICIENT
        if not found:
            return status, []
        if self.settings.isolation == "fast":  # it assumes least about how quickly a fault may move
            shared = found[-1]
        elif self.settings.isolation == "both":
            shared = set.intersection(*found) or set.union(*found)
        else:
            shared = set.union(*found)
        return ("fault" if len(shared) == 1 else "ambiguous"), sorted(shared, key=sorted)


def learning_status(refsd, prior_sd, margin):
    """Status of healthy knowledge at the current context.

    ``refsd`` must come from the FAST member. The slow member believes that faults creep, so
    during one long stay it becomes certain about a split it cannot know. The fast member
    stays uncertain until the machine has returned to a known context.

    unknown: no better than the prior. consolidated: known to within half the tolerance.
    provisional: anything between. A healthy verdict on provisional knowledge may hide a fault.
    """
    refsd = np.asarray(refsd)
    return np.where(refsd > 0.5 * np.asarray(prior_sd), "unknown",
                    np.where(refsd <= 0.5 * np.asarray(margin), "consolidated", "provisional"))


def supervise(alarm, maintenance=(), hold=60):
    """Latch an alarm that disappears without a maintenance report.

    alarm: bool per sample. maintenance: sample indices of verified repairs.
    Returns 0 healthy, 1 alarm, 2 unverified recovery (symptom gone, cause never explained).
    """
    out, open_case, run_length = np.zeros(len(alarm), np.int8), False, 0
    repairs = set(maintenance)
    for k, a in enumerate(alarm):
        if k in repairs:
            open_case, run_length = False, 0
        run_length = run_length + 1 if a else 0
        open_case = open_case or run_length >= hold
        out[k] = 1 if a else 2 if open_case else 0
    return out


__all__ = ["FAULTS", "FROZEN", "MAP", "ClosureMonitor", "ClosureSettings", "Settings", "features",
           "learn_commissioning", "learning_status", "replace", "run", "statistic", "supervise"]
