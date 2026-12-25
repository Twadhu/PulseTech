"""Anchored diagnosis on the P8.2/P8.3 benchmark, with exactly their information.

Inputs are the same primary, load and reference streams as P8.2-D and P8.3, and the
same structural model that ``identified_prediction`` already encodes. What changes is
the inference: trajectories instead of one-step differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from neurocore.anchored import AnchoredFilter, FaultSpace, box_distance, diagnose
from scipy.optimize import least_squares

from ..industrial.p8_2_information import DT

# State layout: plant, one-sample-old plant (delayed reference), load, commissioning
# uncertainty of log mass / log spring / log damping / gain, then anchored faults.
X, V, XP, VP, LOAD, LM, LK, LC, LG, FK, FBX, FBV = range(12)
FAULTS = [FK, FBX, FBV]
R_PRIMARY = np.array([0.008, 0.015]) ** 2
R_REFERENCE = np.array([0.012, 0.025]) ** 2
R_LOAD = 0.04**2


@dataclass(frozen=True)
class Settings:
    """Chosen on development seeds only, then frozen."""

    margin: tuple[float, ...] = (0.25, 0.03, 0.04)
    design: tuple[float, ...] = (0.60, 0.10, 0.12)
    threshold: float = 4.0
    fault_prior_sd: tuple[float, ...] = (0.15, 0.03, 0.03)
    fault_walk_sd: tuple[float, ...] = (0.03, 0.002, 0.004)
    event_sd: tuple[float, ...] = (0.5, 0.08, 0.08)
    event_level: float = 3.0
    process_sd: tuple[float, float] = (0.0005, 0.002)
    # Load/cubic/brake law constants taken from ``identified_prediction``:
    # mass, spring, damping, gain load slopes, cubic stiffness, brake damping.
    law: tuple[float, ...] = (0.32, 0.16, 0.10, 0.22, 0.22, 0.18)


DEFAULT = Settings()
SPACE_NAMES = ("spring_degradation", "position_sensor", "velocity_sensor")


@dataclass
class Batch:
    """Padded equal-shape view of InformationEpisode objects (no labels)."""

    y: np.ndarray
    y_ok: np.ndarray
    u: np.ndarray
    load: np.ndarray
    load_ok: np.ndarray
    ref: np.ndarray
    ref_ok: np.ndarray
    present: np.ndarray

    @classmethod
    def from_episodes(cls, episodes, stops=None):
        stops = stops or [len(e.observations) for e in episodes]
        steps = max(stops)

        def pad(name, columns, health=False):
            out = np.zeros((len(episodes), steps, columns) if columns else (len(episodes), steps))
            for i, (episode, stop) in enumerate(zip(episodes, stops)):
                out[i, :stop] = getattr(episode, name)[:stop]
            return out > 0 if health else out

        present = np.arange(steps)[None, :] < np.asarray(stops)[:, None]
        return cls(
            pad("observations", 2), pad("health", 2, True), pad("actions", 2),
            pad("load", 0), pad("load_health", 0, True),
            pad("reference", 2), pad("reference_health", 2, True), present,
        )

    def repeat(self, count):
        return Batch(*(np.repeat(getattr(self, f), count, axis=0) for f in self.__dataclass_fields__))


def transition(x, u, base, spring_k, law):
    """Plant step and its Jacobian. ``base`` = (mass, spring, damping, gain) per batch row."""
    hm, hk, hc, hg, cubic, hb = law
    load = np.maximum(x[:, LOAD], 0.0)
    m0, k0 = base[:, 0] * np.exp(x[:, LM]), base[:, 1] * np.exp(x[:, LK] + spring_k * x[:, FK])
    c0, g0 = base[:, 2] * np.exp(x[:, LC]), base[:, 3] + x[:, LG]
    mass, sk, sc, sg = m0 + hm * load, 1 + hk * load, 1 + hc * load, 1 + hg * load
    p, v = x[:, X], x[:, V]
    drive, brake = u[:, 0], np.maximum(u[:, 1], 0.0)
    acc = (-k0 * sk * p - cubic * p**3 - (c0 * sc + hb * brake) * v + g0 / sg * drive) / mass
    new = x.copy()
    new[:, V] = np.clip(v + DT * acc, -4, 4)
    new[:, X] = np.clip(p + DT * new[:, V], -3, 3)
    new[:, XP], new[:, VP] = p, v
    F = np.broadcast_to(np.eye(12), (len(x), 12, 12)).copy()
    row = np.zeros_like(x)
    row[:, X] = (-k0 * sk - 3 * cubic * p**2) / mass
    row[:, V] = -(c0 * sc + hb * brake) / mass
    row[:, LOAD] = (-hk * k0 * p - hc * c0 * v - hg * g0 * drive / sg**2 - hm * acc) / mass
    row[:, LM] = -acc * m0 / mass
    row[:, LK] = -k0 * sk * p / mass
    row[:, FK] = spring_k * row[:, LK]
    row[:, LC] = -c0 * sc * v / mass
    row[:, LG] = drive / sg / mass
    F[:, V] = DT * row
    F[:, V, V] += 1
    F[:, X] = DT * F[:, V]
    F[:, X, X] += 1
    F[:, XP] = F[:, VP] = 0
    F[:, XP, X] = F[:, VP, V] = 1
    return new, F


def run_filter(batch: Batch, base, delay, settings: Settings, *, nuisance_cov=None, faults=True):
    """Causal pass. Returns per-sample fault marginals and whitened innovations."""
    count, steps = batch.present.shape
    base = np.broadcast_to(base, (count, 4))
    mean, cov = np.zeros((count, 12)), np.zeros((count, 12, 12))
    first = np.where(batch.load_ok[:, 0], batch.load[:, 0], 1.5)
    mean[:, LOAD] = first
    diag = np.array([0.4, 0.4, 0.4, 0.4, 0.0, 0, 0, 0, 0, 0, 0, 0]) ** 2
    cov[:, np.arange(12), np.arange(12)] = diag
    cov[:, LOAD, LOAD] = np.where(batch.load_ok[:, 0], R_LOAD, 1.0)
    if nuisance_cov is not None:
        cov[:, LM:LG + 1, LM:LG + 1] = nuisance_cov
    if faults:
        cov[:, FAULTS, FAULTS] = np.square(settings.fault_prior_sd)
    flt = AnchoredFilter(mean, cov, event_level=settings.event_level)
    walk = np.zeros(12)
    walk[[X, V]] = np.square(settings.process_sd)
    walk[LOAD] = 0.01**2
    widen = np.zeros(12)
    if faults:
        walk[FAULTS] = np.square(settings.fault_walk_sd)
        widen[FAULTS] = np.square(settings.event_sd)
    means, covs, white = [], [], []
    eye = np.eye(12)
    rows = [eye[X] + eye[FBX], eye[V] + eye[FBV], eye[XP], eye[VP]]
    delay = np.broadcast_to(delay, count)
    for t in range(steps):
        lagged = np.where((t >= delay)[:, None], batch.u[np.arange(count), np.maximum(t - delay, 0)], 0.0)
        new, F = transition(flt.x, lagged, base, 1.0 if faults else 0.0, settings.law)
        flt.predict(new, F, walk)
        # Load can legitimately jump; a gross load innovation reopens only the load state.
        load_error = batch.load[:, t] - flt.x[:, LOAD]
        load_ok = batch.load_ok[:, t] & batch.present[:, t]
        jump = load_ok & (np.abs(load_error) > 5 * np.sqrt(flt.P[:, LOAD, LOAD] + R_LOAD))
        flt.P[:, LOAD, LOAD] += np.where(jump, 1.0, 0.0)
        surprise = flt.surprise
        flt.update(load_error, np.broadcast_to(eye[LOAD], (count, 12)), R_LOAD, load_ok)
        flt.surprise = surprise  # a load change is context, not evidence of a fault
        record = []
        streams = ((0, batch.y, batch.y_ok, R_PRIMARY), (2, batch.ref, batch.ref_ok, R_REFERENCE))
        for offset, data, ok, variance in streams:
            for channel in (0, 1):
                row = np.broadcast_to(rows[offset + channel], (count, 12))
                valid = ok[:, t, channel] & batch.present[:, t]
                if offset and t == 0:
                    valid = np.zeros(count, dtype=bool)
                error = data[:, t, channel] - np.einsum("bi,bi->b", row, flt.x)
                record.append(flt.update(error, row, variance[channel], valid))
        if faults and t > 2:
            flt.open_plasticity(widen)
        white.append(np.stack(record, axis=-1))
        mu, sigma = flt.marginal(FAULTS)
        means.append(mu)
        covs.append(sigma)
    return np.stack(means, 1), np.stack(covs, 1), np.stack(white, 1), flt


PRIOR_CENTER = np.array([0.0, 0.0, np.log(0.2), 0.0])
PRIOR_SD = np.array([0.5, 0.5, 0.7, 1.5])


def commission(episodes, settings: Settings):
    """Prediction-error identification from declared-healthy prefixes, per entity.

    Uses the same training episodes and prefixes as ``fit_identified``. The posterior
    covariance is kept, so poorly commissioned machines get honest wide uncertainty.
    """
    machines = {}
    for entity in sorted({e.entity_id for e in episodes}):
        chosen = [e for e in episodes if e.entity_id == entity]
        batch = Batch.from_episodes(chosen, [e.adaptation_steps or len(e.observations) for e in chosen])
        best, count = None, len(chosen)
        for delay in (1, 2):
            for sign in (1.0, -1.0):
                def residual(points, delay=delay, batch=batch, count=count):
                    points = np.atleast_2d(points)
                    repeated = batch.repeat(len(points))
                    base = np.tile(np.c_[np.exp(points[:, :3]), points[:, 3]], (count, 1))
                    white = run_filter(repeated, base, delay, settings, faults=False)[2]
                    white = np.clip(white.reshape(count, len(points), -1), -6, 6)
                    prior = (points - PRIOR_CENTER) / PRIOR_SD
                    return np.concatenate([white.transpose(1, 0, 2).reshape(len(points), -1), prior], 1)

                def jacobian(p):
                    step = 1e-4
                    values = residual(np.vstack([p + step * np.eye(4), p - step * np.eye(4)]))
                    return ((values[:4] - values[4:]) / (2 * step)).T

                fit = least_squares(
                    lambda p: residual(p)[0], [0.0, 0.0, np.log(0.2), 0.8 * sign], jac=jacobian,
                    bounds=([-2.3, -3, -6, -5], [1.6, 1.6, 0.7, 5]), max_nfev=25, x_scale=PRIOR_SD,
                )
                if best is None or fit.cost < best[0]:
                    best = (fit.cost, delay, fit)
        _, delay, fit = best
        machines[entity] = {
            "base": np.r_[np.exp(fit.x[:3]), fit.x[3]],
            "delay": delay,
            "covariance": np.linalg.inv(fit.jac.T @ fit.jac),
        }
    return machines


class OscillatorMonitor:
    def __init__(self, settings: Settings = DEFAULT):
        self.settings = settings
        self.space = FaultSpace(SPACE_NAMES, settings.margin, settings.design)
        self.machines = {}

    def commission(self, episodes):
        self.machines = commission(episodes, self.settings)
        return self

    def score(self, episodes):
        """Per-episode arrays of the detection statistic and the fault marginals."""
        batch = Batch.from_episodes(episodes)
        machine = [self.machines[e.entity_id] for e in episodes]
        mean, cov, _, flt = run_filter(
            batch, np.stack([m["base"] for m in machine]), np.array([m["delay"] for m in machine]),
            self.settings, nuisance_cov=np.stack([m["covariance"] for m in machine]),
        )
        statistic = box_distance(mean, cov, self.settings.margin)
        return [
            {"statistic": statistic[i, :len(e.observations)], "mean": mean[i], "cov": cov[i],
             "events": int(flt.events[i])}
            for i, e in enumerate(episodes)
        ]

    def diagnose(self, mean, cov):
        return diagnose(mean, cov, self.space, self.settings.threshold)
