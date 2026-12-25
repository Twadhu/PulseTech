"""Motor study: development threshold selection, then frozen held-out evaluation."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from machinepulse.anchored.baselines import (
    OriginalNeuroCore,
    RecursiveLeastSquares,
    ResidualMonitor,
)
from machinepulse.anchored.motor_monitor import FAULTS, MotorMonitor, Settings, commission
from machinepulse.anchored.motor_plant import HEALTHY, SCENARIOS, draw_machines, simulate

WARMUP, SECONDS, MACHINES = 60, 1200, 5
ANCHORED = {
    "anchored_Vi_w": {"sensors": ()},
    "anchored_+Th": {"sensors": ("Th",)},
    "anchored_+Th+test": {"sensors": ("Th", "test")},
    "anchored_+Th+test+torque": {"sensors": ("Th", "test", "torque")},
    "ablation_no_margin": {"sensors": ("Th", "test"), "margin": (1e-4,) * 7},
    "ablation_no_anchor": {"sensors": ("Th", "test"), "anchored": False},
}
BASELINES = ("residual_ewma", "residual_cusum", "rls", "neurocore_p8")
MAIN = "anchored_+Th+test"
DEV_FALSE_ALARM = 0.025


def run_seed(job):
    seed, neurocore = job
    settings = Settings()
    machines = draw_machines(np.random.default_rng([seed, 1]), MACHINES)
    run = simulate(machines, [(m, "commissioning") for m in range(MACHINES)], 2400, [seed, 2], commissioning=True)
    model = commission(run, settings)
    records = simulate(machines, [(m, s) for m in range(MACHINES) for s in SCENARIOS], SECONDS, [seed, 3])
    scores, details = {}, {}
    for name, options in ANCHORED.items():
        custom = replace(settings, margin=options["margin"]) if "margin" in options else settings
        monitor = MotorMonitor(custom, options["sensors"], options.get("anchored", True))
        statistic, mean, cov = monitor.score(records, model)
        scores[name] = statistic
        if name.startswith("anchored"):
            ends = [monitor.diagnose(mean[r, -1], cov[r, -1]) for r in range(len(mean))]
            details[name] = {"final": ends, "mean": mean[:, -1], "sd": np.sqrt(np.einsum("bjj->bj", cov[:, -1]))}
    for name in BASELINES:
        if name == "neurocore_p8" and not neurocore:
            continue
        baseline = {"residual_ewma": lambda: ResidualMonitor("ewma"),
                    "residual_cusum": lambda: ResidualMonitor("cusum"),
                    "rls": RecursiveLeastSquares, "neurocore_p8": OriginalNeuroCore}[name]()
        scores[name] = baseline.fit(run, model).score(records)
    truth = true_faults(machines, records)
    return {"seed": seed, "scores": scores, "details": details, "scenario": records.scenario,
            "label": records.label, "onset": records.onset, "truth": truth,
            "accepted": model["accepted"].tolist()}


def true_faults(machines, records):
    """End-of-episode fault vector in the monitor's coordinates (scoring only)."""
    out = np.zeros((len(records.scenario), len(FAULTS)))
    for r, name in enumerate(records.scenario):
        for fault, size, _ in SCENARIOS[name]:
            additive = fault in ("current_sensor", "temperature_sensor")
            out[r, FAULTS.index(fault)] = size if additive else np.log1p(size)
    return out


def summarise(result, thresholds):
    """Per-scenario metrics for one seed."""
    scenario, label = np.array(result["scenario"]), result["label"][:, WARMUP:]
    out = {}
    for name, score in result["scores"].items():
        alarm = score[:, WARMUP:] > thresholds[name]
        out[name] = {}
        for s in SCENARIOS:
            pick = scenario == s
            a, y = alarm[pick], label[pick]
            starts = (a[:, 1:] & ~a[:, :-1] & ~y[:, 1:]).sum() + (a[:, 0] & ~y[:, 0]).sum()
            row = {"false_alarm": float(a[~y].mean()),
                   "false_alarm_events_per_hour": float(starts / ((~y).sum() / 3600))}
            if y.any():
                hit = [np.flatnonzero(a[r] & y[r]) for r in range(len(a))]
                first = [int(np.argmax(y[r])) for r in range(len(a))]
                row |= {"missed": float((~a[y]).mean()), "event_miss": float(np.mean([len(h) == 0 for h in hit])),
                        "latency_seconds": [int(h[0] - f) for h, f in zip(hit, first) if len(h)]}
            if name in result["details"]:
                verdicts = Counter()
                for r in np.flatnonzero(pick):
                    final = result["details"][name]["final"][r]
                    cause = set() if s in HEALTHY else {f for f, *_ in SCENARIOS[s]}
                    sets = [set(c) for c in final.candidates]
                    if not cause:
                        verdicts[final.status] += 1
                    elif not sets:
                        verdicts["undetected:" + final.status] += 1
                    elif sets == [cause]:
                        verdicts["exact"] += 1
                    elif cause in sets:
                        verdicts["in_ambiguity_set"] += 1
                    else:
                        verdicts["wrong"] += 1
                row["final_verdicts"] = dict(verdicts)
            out[name][s] = row
        healthy = np.isin(scenario, HEALTHY)
        out[name]["ALL_HEALTHY"] = {"false_alarm": float(alarm[healthy].mean())}
        faulty = ~healthy
        out[name]["ALL_FAULTS"] = {"missed": float((~alarm[faulty][label[faulty]]).mean()),
                                   "pre_onset_false_alarm": float(alarm[faulty][~label[faulty]].mean())}
    return out


def calibration(results, name=MAIN):
    """Coverage of central credible intervals for the end-of-episode fault vector."""
    z = np.concatenate([(r["details"][name]["mean"] - r["truth"]) / r["details"][name]["sd"] for r in results])
    error = np.concatenate([r["details"][name]["mean"] - r["truth"] for r in results])
    report = {f: {"rmse": float(np.sqrt(np.mean(error[:, j] ** 2)))} for j, f in enumerate(FAULTS)}
    for level, cut in ((0.5, 0.674), (0.8, 1.282), (0.9, 1.645), (0.95, 1.96)):
        for j, f in enumerate(FAULTS):
            report[f][f"coverage_{level}"] = float((np.abs(z[:, j]) <= cut).mean())
        hit = np.concatenate([(r["truth"] != 0) for r in results])
        report[f"injected_faults_{level}"] = float((np.abs(z[hit]) <= cut).mean())
        report[f"overall_{level}"] = float((np.abs(z) <= cut).mean())
    return report


def pool_oracle(results, name, level=0.05):
    """Descriptive only: miss rate if the threshold were set at 5% FA on these healthy data."""
    healthy, fault = [], []
    for r in results:
        h = np.isin(r["scenario"], HEALTHY)
        s = r["scores"][name]
        healthy.append(s[h][:, WARMUP:].ravel())
        fault.append(s[~h][:, WARMUP:][r["label"][~h][:, WARMUP:]])
    cut = np.quantile(np.concatenate(healthy), 1 - level)
    return float((np.concatenate(fault) <= max(cut, 1e-9)).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--phase", choices=("development", "holdout"), required=True)
    parser.add_argument("--thresholds", default="configs/independent_motor_thresholds.json")
    parser.add_argument("--skip-neurocore", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = time.time()
    with Pool(4) as pool:
        results = pool.map(run_seed, [(int(s), not args.skip_neurocore) for s in args.seeds.split(",")], chunksize=1)
    path = Path(args.thresholds)
    if args.phase == "development":
        thresholds = {}
        for name in results[0]["scores"]:
            pooled = np.concatenate([r["scores"][name][np.isin(r["scenario"], HEALTHY)][:, WARMUP:].ravel()
                                     for r in results])
            matched = float(np.quantile(pooled, 1 - DEV_FALSE_ALARM))
            thresholds[name] = Settings().threshold if name.startswith("anchored") else matched
        path.write_text(json.dumps(thresholds, indent=1) + "\n")
    thresholds = json.loads(path.read_text())
    per_seed = {r["seed"]: summarise(r, thresholds) for r in results}
    aggregate = {}
    for name in results[0]["scores"]:
        aggregate[name] = {"miss_at_oracle_5pct_false_alarm": pool_oracle(results, name)}
        for s in per_seed[results[0]["seed"]][name]:
            aggregate[name][s] = {}
            for metric in ("false_alarm", "missed", "event_miss", "false_alarm_events_per_hour", "pre_onset_false_alarm"):
                v = np.array([p[name][s][metric] for p in per_seed.values() if metric in p[name][s]])
                if len(v):
                    aggregate[name][s][metric] = {"mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else 0.0,
                                                  "min": v.min(), "max": v.max()}
            latency = [x for p in per_seed.values() for x in p[name][s].get("latency_seconds", [])]
            if latency:
                aggregate[name][s]["median_latency_seconds"] = float(np.median(latency))
            verdict = Counter()
            for p in per_seed.values():
                verdict.update(p[name][s].get("final_verdicts", {}))
            if verdict:
                aggregate[name][s]["final_verdicts"] = dict(verdict)
    report = {"schema": "independent.motor-benchmark", "phase": args.phase, "seeds": list(per_seed),
              "machines_per_seed": MACHINES, "episode_seconds": SECONDS, "warmup_seconds": WARMUP,
              "settings": vars(Settings()), "thresholds": thresholds,
              "machines_accepted": [r["accepted"] for r in results],
              "calibration": calibration(results), "aggregate": aggregate, "per_seed": per_seed}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1, default=float) + "\n")
    for name, a in aggregate.items():
        print(f"{name:26s} thr={thresholds[name]:8.3f} healthyFA={a['ALL_HEALTHY']['false_alarm']['mean']:.4f} "
              f"preFA={a['ALL_FAULTS']['pre_onset_false_alarm']['mean']:.4f} miss={a['ALL_FAULTS']['missed']['mean']:.3f} "
              f"oracle5%={a['miss_at_oracle_5pct_false_alarm']:.3f}")
    for s in SCENARIOS:
        a = aggregate[MAIN][s]
        print(f"{s:34s} FA={a['false_alarm']['mean']:.4f} miss={a.get('missed', {'mean': np.nan})['mean']:.3f} "
              f"lat={a.get('median_latency_seconds')} {a['final_verdicts']}")
    print({k: round(v, 3) for k, v in report["calibration"].items() if not isinstance(v, dict)},
          "accepted", sum(map(sum, report["machines_accepted"])), f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
