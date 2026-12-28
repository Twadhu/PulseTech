"""Matched rerun of the previous 20-minute episode benchmark: frozen monitor against closure."""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from common import *
from lifetime import ABLATIONS

from closure.frozen import motor_plant
from closure.frozen.anchored import FaultSpace, diagnose

WARMUP, SECONDS = 60, 1200


def verdict_of(tags):
    names, sets = tags
    if not sets:
        return "undecided"
    if sets == [names]:
        return "exact"
    return "in_ambiguity_set" if names in sets else "wrong"


def run_seed(job):
    seed, config, extra = job
    machines, crec, model = fleet(seed, old_physics=True)  # commissioned and run under the same physics
    names = list(motor_plant.SCENARIOS)
    rec = motor_plant.simulate(machines, [(m, s) for m in range(MACHINES) for s in names], SECONDS, [seed, 3])
    rec.airflow = np.zeros(rec.data["V"].shape)
    out = {}
    frozen = L.run(rec, model, L.FROZEN, keep=1)
    jobs = {"frozen": L.FROZEN.base.margin, "frozen_tight": config["margin"]}

    def score(name, stat, verdict):
        alarm = stat[:, WARMUP:] > 4.0
        rows = []
        for r, scenario in enumerate(rec.scenario):
            y = rec.label[r, WARMUP:]
            row = {"scenario": scenario, "false_alarm": float(alarm[r][~y].mean())}
            if y.any():
                first, hit = np.argmax(y), np.flatnonzero(alarm[r] & y)
                truth = frozenset(f for f, _, _ in motor_plant.SCENARIOS[scenario])
                row |= {"missed": float((~alarm[r][y]).mean()), "n": int(y.sum()),
                        "latency_s": int(hit[0] - first) if len(hit) else None,
                        "verdict": verdict_of((truth, verdict(r)))}
            rows.append(row)
        out[name] = rows

    for name, margin in jobs.items():
        space = FaultSpace(FAULTS, tuple(margin), L.FROZEN.base.design)
        score(name, L.statistic(frozen.mean, frozen.cov, margin), lambda r, space=space: [
            frozenset(c) for c in diagnose(frozen.mean[r, -1].astype(float), frozen.cov[r, -1].astype(float),
                                           space, 4.0).candidates])
    for name, change in {"closure": {}, **(ABLATIONS if extra else {})}.items():
        monitor = L.ClosureMonitor(L.ClosureSettings(**(config | change))).commission(crec, model)
        stat = monitor.score(rec, keep=1)
        score(name if name == "closure" else f"ablate_{name}", stat,
              lambda r, monitor=monitor: monitor.verdict(r, -1)[1])
    return {"seed": seed, "methods": out}


def summarise(results):
    table = {}
    for m in results[0]["methods"]:
        rows = [r for x in results for r in x["methods"][m]]
        t = table[m] = {}
        fault = [r for r in rows if "missed" in r]
        t["false_alarm"] = float(np.mean([r["false_alarm"] for r in rows if "missed" not in r]))
        t["pre_onset_false_alarm"] = float(np.mean([r["false_alarm"] for r in fault]))
        t["missed"] = float(np.average([r["missed"] for r in fault], weights=[r["n"] for r in fault]))
        per = [[r for r in x["methods"][m] if "missed" in r] for x in results]
        t["missed_by_seed"] = [float(np.average([r["missed"] for r in p], weights=[r["n"] for r in p])) for p in per]
        tags = [r["verdict"] for r in fault]
        t["verdicts"] = {k: tags.count(k) for k in ("exact", "in_ambiguity_set", "wrong", "undecided")}
        t["events_undetected"] = sum(r["latency_s"] is None for r in fault)
        t["episodes"] = len(fault)
        t["scenarios"] = {}
        for s in dict.fromkeys(r["scenario"] for r in rows):
            part = [r for r in rows if r["scenario"] == s]
            q = t["scenarios"][s] = {"false_alarm": float(np.mean([r["false_alarm"] for r in part]))}
            if "missed" in part[0]:
                q["missed"] = float(np.average([r["missed"] for r in part], weights=[r["n"] for r in part]))
                lat = [r["n"] if r["latency_s"] is None else r["latency_s"] for r in part]
                q["median_latency_s"] = float(np.median(lat))  # undetected counts as the whole episode
                q["undetected"] = sum(r["latency_s"] is None for r in part)
                tags = [r["verdict"] for r in part]
                q["verdicts"] = {k: tags.count(k) for k in sorted(set(tags))}
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--config", default=str(ROOT / "configs/closure.json"))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())["closure"]
    seeds = [int(s) for s in args.seeds.split(",")]
    with Pool(min(4, len(seeds))) as pool:
        results = pool.map(run_seed, [(s, config, args.ablations) for s in seeds], chunksize=1)
    table = summarise(results)
    Path(args.output).write_text(json.dumps({"seeds": seeds, "config": config, "summary": table, "per_seed": results}) + "\n")
    for m, t in table.items():
        s = t["scenarios"]
        print(f"{m:24s} FA {100 * t['false_alarm']:.2f}/{100 * t['pre_onset_false_alarm']:.2f} miss {100 * t['missed']:.1f}", t["verdicts"],
              *[f"\n    {k}{100 * s[k]['missed']:.0f}%/{s[k]['median_latency_s']:.0f}s" for k in
                ("resistance_gradual", "friction_gradual", "current_drift", "temperature_drift", "cooling_abrupt")])


if __name__ == "__main__":
    main()
