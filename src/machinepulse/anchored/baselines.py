"""Comparison monitors for the motor study. All see the same commissioning runs."""

from __future__ import annotations

import numpy as np
from neurocore import EventPredictiveMemory, ReliableDeviationMonitor

from ..industrial.p7_benchmark import fit_ridge
from .motor_monitor import ALPHA, DEFAULT, run_filter


def _innovations(records, model, settings):
    m = records.machine
    return run_filter(records, model["theta"][m], model["zero"][m], settings, faults=False,
                      voltage_sd=model["voltage_sd"][m])[2]


class ResidualMonitor:
    """Physics residuals from the same commissioned twin, smoothed (EWMA) or accumulated (CUSUM)."""

    def __init__(self, mode, settings=DEFAULT, rate=0.1, drift=1.0, cap=5000.0):
        self.mode, self.settings, self.rate, self.drift, self.cap = mode, settings, rate, drift, cap

    def fit(self, commissioning, model):
        z = _innovations(commissioning, model, self.settings)[:, 200:]
        used = z != 0
        self.mean = np.sum(z, 1) / np.maximum(used.sum(1), 1)
        self.sd = np.sqrt(np.sum(np.where(used, z - self.mean[:, None], 0) ** 2, 1) / np.maximum(used.sum(1), 1))
        self.model = model
        return self

    def score(self, records):
        z = _innovations(records, self.model, self.settings)
        used = z != 0
        z = np.where(used, (z - self.mean[records.machine][:, None]) / self.sd[records.machine][:, None], 0)
        up = np.zeros((z.shape[0], z.shape[2]))
        down, level = up.copy(), up.copy()
        out = np.empty(z.shape[:2])
        for k in range(z.shape[1]):
            if self.mode == "cusum":
                up = np.where(used[:, k], np.clip(up + z[:, k] - self.drift, 0, self.cap), up)
                down = np.where(used[:, k], np.clip(down - z[:, k] - self.drift, 0, self.cap), down)
                out[:, k] = np.maximum(up, down).max(1)
            else:
                level = np.where(used[:, k], (1 - self.rate) * level + self.rate * z[:, k], level)
                out[:, k] = np.abs(level).max(1)
        return out


class RecursiveLeastSquares:
    """Classic parameter-tracking monitor: forgetting RLS for (R, Ke) plus idle friction."""

    def __init__(self, forgetting=0.98):
        self.forgetting = forgetting

    def _track(self, records, model):
        m, d = records.machine, records.data
        r0, k0, tc, visc, *_, beta = np.exp(model["theta"][m]).T
        i = d["i"] - model["zero"][m][:, None]
        lam = self.forgetting
        gram = np.tile(np.diag([5.0, 5.0]), (len(m), 1, 1))
        right = gram @ np.ones((len(m), 2, 1))
        friction = np.ones(len(m))
        out = np.empty(d["V"].shape + (3,))
        for k in range(out.shape[1]):
            hot = r0 * (1 + ALPHA * (d["Th"][:, k] + 5 - 25))
            ke = k0 * (1 - beta * (d["Th"][:, k] - 25))
            row = np.stack([hot * i[:, k], ke * d["w"][:, k]], 1)
            use = records.valid["E"][:, k] & ~records.zero[:, k]
            g = np.where(use, 1.0, 0.0)[:, None, None]
            decay = 1 - g * (1 - lam)
            gram = decay * gram + g * row[:, :, None] * row[:, None, :]
            right = decay * right + g * row[:, :, None] * d["V"][:, k][:, None, None]
            out[:, k, :2] = np.linalg.solve(gram + 1e-6 * np.eye(2), right)[..., 0] - 1
            test = use & records.idle[:, k] & (d["w"][:, k] > 50)
            ratio = ke * i[:, k] / (tc + visc * d["w"][:, k])
            friction = np.where(test, 0.7 * friction + 0.3 * ratio, friction)
            out[:, k, 2] = friction - 1
        return out

    def fit(self, commissioning, model):
        self.model = model
        track = self._track(commissioning, model)[:, 200:]
        self.mean, self.sd = track.mean(1), track.std(1) + 1e-4
        return self

    def score(self, records):
        track = self._track(records, self.model)
        m = records.machine
        return np.abs((track - self.mean[m][:, None]) / self.sd[m][:, None]).max(2)


class OriginalNeuroCore:
    """P7 predictor plus P8 ``aux_conservative`` monitor, unchanged, on (i, w, Th).

    It is given more than the anchored monitor: the external torque sensor is one of its
    action inputs. Learning stays off after commissioning, as in the P8 evaluation.
    """

    def __init__(self):
        self.memory = EventPredictiveMemory(3, action_dimensions=3, action_taps=3)
        self.monitor = ReliableDeviationMonitor(3, physical_weight=0.25)

    def _streams(self, records, r):
        d = records.data
        m = records.machine[r]
        y = np.stack([d["i"][r], d["w"][r], d["Th"][r]], 1)
        u = np.stack([d["V"][r], d["Ta"][r], d["torque"][r]], 1)
        ok = np.stack([records.valid["E"][r], records.valid["E"][r], records.valid["Th"][r]], 1).astype(float)
        return (y - self.my[m]) / self.sy[m] * ok, (u - self.mu[m]) / self.su[m], ok

    def fit(self, commissioning, model=None, split=1600):
        d = commissioning.data
        y = np.stack([d["i"], d["w"], d["Th"]], 2)
        u = np.stack([d["V"], d["Ta"], d["torque"]], 2)
        self.my, self.sy, self.mu, self.su = y.mean(1), y.std(1), u.mean(1), u.std(1)
        rows = []
        for r in range(len(y)):
            rows.append(self._collect(commissioning, r, 0, split))
        x, t, h = (np.concatenate([q[j] for q in rows]) for j in range(3))
        self.memory.shared_weights, self.memory.shared_variance, _ = fit_ridge(x, t, h)
        self.memory.shared_updates = 8
        for r, (x, t, h) in enumerate(rows):
            key = (f"m{r}", "run")
            weights, variance, _ = fit_ridge(x, t - x @ self.memory.shared_weights, h)
            self.memory.open(*key, "fit")
            self.memory.adapters[key].weights = weights
            self.memory.adapters[key].residual_variance = variance
        records = [q for r in range(len(y)) for q in self._trace(commissioning, r, "cal", split, y.shape[1])]
        self.monitor.fit(records)
        return self

    def _collect(self, records, r, start, stop):
        y, u, ok = self._streams(records, r)
        key = (f"m{r}", "run", "collect")
        self.memory.open(*key)
        features, targets, health = [], [], []
        for k in range(start, stop):
            if self.memory.sessions[key].initialized:
                features.append(self.memory.features(*key))
                targets.append(y[k])
                health.append(ok[k])
            self.memory.observe(key[0], y[k], action=u[k], context_id="run", session_id="collect",
                                sensor_health=ok[k])
        return np.asarray(features), np.asarray(targets), np.asarray(health)

    def _trace(self, records, r, session, start, stop):
        y, u, ok = self._streams(records, r)
        entity, previous = f"m{records.machine[r]}", None
        for k in range(start, stop):
            step = self.memory.observe(entity, y[k], action=u[k], context_id="run",
                                       session_id=f"{session}-{r}", sensor_health=ok[k])
            hold = y[k] if previous is None else previous
            if not step.warmup and ok[k].any():
                yield {"entity_id": entity, "context_id": "run", "session_id": f"{session}-{r}",
                       "observed": y[k], "physical_predicted": step.predicted,
                       "persistence_predicted": hold, "health": ok[k], "index": k}
            previous = ok[k] * y[k] + (1 - ok[k]) * hold

    def score(self, records):
        out = np.zeros(records.data["V"].shape)
        for r in range(len(out)):
            for row in self._trace(records, r, "eval", 0, out.shape[1]):
                decision = self.monitor.observe(
                    entity_id=row["entity_id"], context_id="run", session_id=row["session_id"],
                    observed=row["observed"], physical_predicted=row["physical_predicted"],
                    sensor_health=row["health"], learning_requested=False)
                out[r, row["index"]] = decision.evidence
        return out
