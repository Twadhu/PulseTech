"""Secondary motor experiments: long normal run, fault-size limits, sensor value, precision."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from machinepulse.anchored import motor_monitor as mm
from machinepulse.anchored.baselines import RecursiveLeastSquares, ResidualMonitor
from machinepulse.anchored.motor_monitor import (
    FAULTS,
    MotorMonitor,
    Settings,
    commission,
    run_filter,
)
from machinepulse.anchored.motor_plant import SCENARIOS, draw_machines, simulate


def prepare(seed, count=5):
    machines = draw_machines(np.random.default_rng([seed, 1]), count)
    run = simulate(machines, [(m, "commissioning") for m in range(count)], 2400, [seed, 2], commissioning=True)
    return machines, run, commission(run)


def long_normal(seed, seconds=10800):
    """Three hours of healthy, novel-load, and tolerated-wear operation."""
    machines, run, model = prepare(seed)
    names = ("healthy_nominal", "healthy_novel_load", "healthy_tolerated_wear")
    records = simulate(machines, [(m, s) for m in range(5) for s in names], seconds, [seed, 9])
    thresholds = json.loads(Path("configs/independent_motor_thresholds.json").read_text())
    scores = {
        "anchored_+Th+test": MotorMonitor().score(records, model)[0],
        "residual_ewma": ResidualMonitor("ewma").fit(run, model).score(records),
        "residual_cusum": ResidualMonitor("cusum").fit(run, model).score(records),
        "rls": RecursiveLeastSquares().fit(run, model).score(records),
    }
    out = {}
    for name, score in scores.items():
        alarm = score[:, 60:] > thresholds[name]
        out[name] = {}
        for s in names:
            a = alarm[[r for r, q in enumerate(records.scenario) if q == s]]
            events = (a[:, 1:] & ~a[:, :-1]).sum() + a[:, 0].sum()
            out[name][s] = {"false_alarm": float(a.mean()), "events_per_hour": float(events / (a.size / 3600)),
                            "machines_with_any_alarm": int(a.any(1).sum()), "hours": a.size / 3600}
    return out


SIZES = {
    "resistance": (0.04, 0.08, 0.12, 0.18, 0.25, 0.40),
    "friction": (0.15, 0.30, 0.45, 0.60, 0.80, 1.20),
    "cooling": (0.10, 0.20, 0.35, 0.60, 0.90, 1.40),
    "magnet": (-0.01, -0.02, -0.03, -0.05, -0.08, -0.12),
    "current_sensor": (0.03, 0.06, 0.10, 0.15, 0.25, 0.40),
    "speed_sensor": (-0.01, -0.02, -0.03, -0.05, -0.08, -0.12),
    "temperature_sensor": (1.0, 2.0, 3.0, 4.5, 6.0, 9.0),
}


def size_sweep(seed):
    machines, _, model = prepare(seed)
    book = {f"{f}@{x}": [(f, x, "step")] for f, xs in SIZES.items() for x in xs}
    rows = [(m, n) for m in range(5) for n in book]
    records = simulate(machines, rows, 1200, [seed, 11], faults=book)
    out = {}
    for label, sensors in (("Th+test", ("Th", "test")), ("Th+test+torque", ("Th", "test", "torque"))):
        monitor = MotorMonitor(sensors=sensors)
        statistic, mean, cov = monitor.score(records, model)
        out[label] = {}
        for name in book:
            pick = [r for r, q in enumerate(records.scenario) if q == name]
            fault = name.split("@")[0]
            verdict = [monitor.diagnose(mean[r, -1], cov[r, -1]) for r in pick]
            out[label][name] = {
                "missed": float(1 - (statistic[pick] > 4)[records.label[pick]].mean()),
                "detected_at_end": float((statistic[pick, -1] > 4).mean()),
                "named_exactly": float(np.mean([v.candidates == ((fault,),) for v in verdict])),
                "in_candidate_set": float(np.mean([(fault,) in v.candidates for v in verdict])),
            }
    return out


def sensor_information(seed=41001):
    """Posterior fault SD after 20 min for each optional sensor set, at frozen noise settings.

    Uses the filter covariance on one representative machine with constant faults
    (random walk off), i.e. the inverse Fisher information with commissioning priors.
    A deliberately wide fault prior shows what the *data* determine.
    """
    machines, _, model = prepare(seed, 1)
    records = simulate(machines, [(0, "healthy_nominal")], 1200, [seed, 3])
    wide = Settings(prior_ratio=5.0, walk_ratio=1e-6, event_ratio=1e-9)
    design = np.array(wide.design)
    cost = {"Th": 1, "test": 0, "torque": 25}  # relative parts cost, see report
    out = {}
    options = ("Th", "test", "torque")
    for k in range(4):
        for chosen in combinations(options, k):
            _, cov, _ = run_filter(records, model["theta"], model["zero"], wide, sensors=chosen,
                                   voltage_sd=model["voltage_sd"], torque_cal=model["torque_cal"], pin_faults=True)
            final = cov[0, -1]
            sd = np.sqrt(np.diag(final))
            correlation = final / np.outer(sd, sd)
            joint = np.linalg.eigvalsh(final / np.outer(design, design))
            i, j = np.triu_indices(7, 1)
            worst = int(np.argmax(np.abs(correlation[i, j])))
            out["V+i+w" + "".join("+" + c for c in chosen)] = {
                "sd_over_design_fault": dict(zip(FAULTS, (sd / design).round(4).tolist())),
                "worst_direction_sd_over_design": float(np.sqrt(joint[-1])),
                "most_confused_pair": [FAULTS[i[worst]], FAULTS[j[worst]], float(correlation[i[worst], j[worst]])],
                "relative_extra_cost": sum(cost[c] for c in chosen),
                "resolved_faults": int(np.sum(sd * 1.645 < design - np.array(wide.margin))),
            }
    return out


def precision(seed=41001):
    """Rerun the frozen monitor with every stored quantity rounded to a target format."""
    machines, _, model = prepare(seed, 3)
    rows = [(m, s) for m in range(3) for s in SCENARIOS]
    records = simulate(machines, rows, 1200, [seed, 5])
    reference, mean0, cov0 = MotorMonitor().score(records, model)
    original = mm.AnchoredFilter
    out = {}

    def rounded(kind, bits=None):
        class Rounded(original):
            scale = None

            def _store(self):
                if kind == "float32":
                    self.x, self.P = self.x.astype(np.float32).astype(float), self.P.astype(np.float32).astype(float)
                    return
                if self.scale is None:  # static per-state scaling chosen once, offline
                    self.scale = np.array([128.0, 128.0, 1, 1, 1, 1, 4, 2, 1, 1, 32.0])
                    self.pscale = np.square(np.array([32.0, 32.0, 0.25, 0.25, 0.5, 0.25, 2, 1, 0.5, 0.25, 16.0]))
                q = 2.0 ** (bits - 1)
                x = self.x / self.scale
                self.saturated = getattr(self, "saturated", 0) + int((np.abs(x) >= 1).sum())
                self.x = np.clip(np.round(x * q), -q, q - 1) / q * self.scale
                root = np.sqrt(self.pscale)
                p = self.P / (root[:, None] * root[None, :])
                self.saturated += int((np.abs(p) >= 1).sum())
                self.P = np.clip(np.round(p * q), -q, q - 1) / q * (root[:, None] * root[None, :])
                # One-LSB variance floor keeps the rounded matrix usable.
                k = np.arange(11)
                self.P[:, k, k] = np.maximum(self.P[:, k, k], self.pscale / q)

            def predict(self, *args):
                super().predict(*args)
                self._store()

            def update(self, *args):
                value = super().update(*args)
                self._store()
                return value

        return Rounded

    for name, cls in (("float32", rounded("float32")), ("Q31", rounded("fixed", 32)),
                      ("Q23", rounded("fixed", 24)), ("Q15", rounded("fixed", 16))):
        mm.AnchoredFilter = cls
        try:
            with np.errstate(all="ignore"):
                statistic, mean, cov = MotorMonitor().score(records, model)
        finally:
            mm.AnchoredFilter = original
        finite = np.isfinite(statistic)
        out[name] = {
            "alarm_disagreement": float(np.mean((statistic > 4) != (reference > 4))),
            "max_fault_error_over_design": float(np.nanmax(np.abs(mean - mean0) / np.array(Settings().design))),
            "non_finite_fraction": float(1 - finite.mean()),
            "min_eigenvalue_scaled": float(np.nanmin(np.linalg.eigvalsh(
                np.nan_to_num(cov[:, ::60]) / np.outer(Settings().design, Settings().design)))),
        }
    eig = np.linalg.eigvalsh(cov0[:, ::60] / np.outer(Settings().design, Settings().design))
    out["reference_condition_number_median"] = float(np.median(eig[..., -1] / eig[..., 0]))
    out["reference_condition_number_max"] = float(np.max(eig[..., -1] / eig[..., 0]))
    return out


def absorption(seed=41001):
    """Slow wear against an adapting baseline: closed form and scalar Monte Carlo.

    A nuisance n (what adaptation may call healthy) and a fault f enter the same
    measurement. With random-walk rates q_n and q_f the combination q_f n - q_n f has noise
    uncorrelated with the sum and is never observed, so the absorbed share tends to
    q_n / (q_n + q_f): zero only if the healthy baseline is not allowed to walk.
    """
    rng = np.random.default_rng(seed)
    steps, ramp = 2000, 1.0 / 1000
    out = {}
    for name, walk in (("anchored_no_nuisance_walk", 0.0), ("slow_adaptation", 0.004), ("fast_adaptation", 0.02)):
        n_var, f_var = 0.05**2, 0.2**2
        q_f = 0.004**2
        x, p = np.zeros((200, 2)), np.tile(np.diag([n_var, f_var]), (200, 1, 1))
        h = np.ones(2)
        for t in range(steps):
            p = p + np.diag([walk**2, q_f])
            y = min(1.0, t * ramp) + rng.normal(0, 0.1, 200)
            s = np.einsum("i,bij,j->b", h, p, h) + 0.01
            k = p @ h / s[:, None]
            x = x + k * (y - x @ h)[:, None]
            p = p - k[:, :, None] * (p @ h)[:, None, :]
        out[name] = {
            "fault_reported": float(x[:, 1].mean()), "absorbed_as_healthy": float(x[:, 0].mean()),
            "predicted_absorbed_fraction": walk**2 / (walk**2 + q_f),
        }
    return out


def average(results):
    first = results[0]
    if isinstance(first, dict):
        return {k: average([r[k] for r in results]) for k in first}
    return float(np.mean(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("long", "sizes", "sensors", "precision", "absorption"), required=True)
    parser.add_argument("--seeds", default="41001,41002,41003,41004")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.part in ("long", "sizes"):
        with Pool(4) as pool:
            results = pool.map(long_normal if args.part == "long" else size_sweep, seeds, chunksize=1)
        report = {"seeds": seeds, "mean": average(results), "per_seed": results}
    else:
        report = {"sensors": sensor_information, "precision": precision, "absorption": absorption}[args.part]()
    Path(args.output).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report.get("mean", report), indent=1))


if __name__ == "__main__":
    main()
