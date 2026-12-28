"""Analyses made AFTER the final results were known. Not part of the preregistered criteria.
1. Episodes outside the envelope: would normal duty alone, for the same time, have gone there too?
2. Wrong exclusion of the true class, split by whether the dictionary holds a correct law.
3. Confident errors without the family that causes most of them."""
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import numpy as np

import summarise as S
from openw import faults, policy as Q, worlds_study
from seek import study

L = faults.KNOWN + faults.FAMILIES
METHODS = ("falsify", "long", "information", "old greedy", "old witness", "closed greedy")


def duty_peak(a):
    world, seed, items = a
    q, anchor, _, W = worlds_study.commissioned(seed, S.json.loads((ROOT / "configs/noise.json").read_text()), world)
    out = []
    for family, seconds in items:
        n = [f.name for f in L].index(family)
        m, _ = faults.episode(q, L[n], seed, n, W)
        first = study.fork(m)
        Q.begin(first, anchor, dict(json.loads((ROOT / "configs/noise.json").read_text())))
        k = max(int(np.ceil(seconds / 20)), 1)
        m._segment(0, True, np.full(k, 20.0), np.ones(k), np.zeros(k))
        out.append((world, seed, family, float(first.peak[0]), float(m.peak[0])))
    return out


if __name__ == "__main__":
    rows = S.A + S.B
    hot = [r for r in rows if r["method"] in METHODS and (r["peak"][0] > 70 or r["peak"][1] > 5 or r["peak"][2] > 330)]
    jobs = {}
    for r in hot:
        d = jobs.setdefault((r["world"], r["seed"]), {})
        d[r["family"]] = max(d.get(r["family"], 0), r["seconds"])
    with Pool(4) as p:
        base = {(w, s, f): (a, b) for out in p.imap_unordered(duty_peak, [(w, s, list(d.items())) for (w, s), d in jobs.items()]) for w, s, f, a, b in out}
    table = []
    for r in hot:
        a, b = base[r["world"], r["seed"], r["family"]]
        table.append(dict(world=r["world"], seed=r["seed"], family=r["family"], method=r["method"], winding=round(r["peak"][0], 1), speed=round(r["peak"][2], 1), first_record=round(a, 1), duty_same_time=round(b, 1)))
    own = [t for t in table if t["method"] == "falsify"]
    caused = lambda T: [t for t in T if t["first_record"] <= 70 or t["speed"] > 330]  # inside the envelope before the first experiment, outside after
    n = {m: sum(r["method"] == m for r in rows) for m in METHODS}
    safety = dict(per_method={m: dict(outside=sum(t["method"] == m for t in table), added_by_an_experiment=len(caused([t for t in table if t["method"] == m])), episodes=n[m]) for m in METHODS},
                  families=dict(Counter(t["family"] for t in own)), highest_speed=max(r["peak"][2] for r in rows if r["method"] == "falsify"), caused=caused(own), largest_rise_after_the_first_record=max(t["winding"] - t["first_record"] for t in own), rows=own)
    held = [r for r in S.main if S.new(r) and r["excluded_truth"] is not None]
    excl = {("a correct law is in the dictionary" if k else "no correct law in the dictionary"): S.boot([r for r in held if bool(r["laws"]) == k], lambda r: r["excluded_truth"]) for k in (True, False)}
    excl["by_family"] = {f: [sum(r["excluded_truth"] for r in held if r["family"] == f), sum(r["family"] == f for r in held)] for f in dict.fromkeys(r["family"] for r in held)}
    U = [r for r in S.main if S.new(r) and S.sep(r)]
    split = {name: S.boot(T, S.STAT["confident_error"]) + [len(T)] for name, T in (
        ("without load-dependent friction", [r for r in U if r["family"] != "load-dependent friction"]),
        ("a correct law is in the dictionary", [r for r in U if r["laws"]]), ("no correct law in the dictionary", [r for r in U if not r["laws"]]))}
    mem = [r for r in S.A if r["method"] == "bounded memory"]
    out = dict(note="post hoc", safety=safety, true_class_excluded=excl, confident_errors=split, paired_gate_vs_greedy_planner={k: S.paired([r for r in S.A if S.new(r)], "falsify", "information", S.STAT[k]) for k in ("confident_error", "right_place", "coverage", "cost")},
               ablation_gate={k: S.paired([r for r in S.A if r["method"] == "falsify" and r["seed"] in S.seeds and S.new(r)] + [r for r in S.X if S.new(r)], "falsify", "posterior", S.STAT[k]) for k in ("confident_error", "coverage")},
               memory=dict(not_finite=sum(not np.isfinite(r["gap"]) for r in mem), of=len(mem), median_gap=float(np.nanmedian([r["gap"] for r in mem]))))
    (ROOT / "results/posthoc.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "safety"}, indent=0))
    print({k: v for k, v in safety.items() if k != "rows"})
