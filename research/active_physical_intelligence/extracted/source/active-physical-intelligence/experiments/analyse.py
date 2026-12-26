"""Join held-out parts, compute paired statistics over machines and judge the preregistered criteria.

    python experiments/analyse.py [folder] [output]     default: results/full, results/experimental_results.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binom

from summarise import score, show, table

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "full")
OUT = ROOT / "results" / (sys.argv[2] if len(sys.argv) > 2 else "experimental_results.json")
SUITES = ("main", "notools", "limited", "regreased", "mismatch", "outside", "white", "certify")


def join(name):
    parts = [json.loads(p.read_text()) for p in sorted(FULL.glob(f"{name}_[0-9]*.json"))]
    if not parts:
        return None
    out = dict(parts[0], seconds=sum(p["seconds"] for p in parts), chi=[c for p in parts for c in p["chi"]], rows=[r for p in parts for r in p["rows"]])
    return dict(out, suite=name)


VALUES = dict(solved=lambda r: score(r) == "solved", error=lambda r: score(r) in ("wrong cause", "missed", "false alarm"),
              cost=lambda r: r["cost"], minutes=lambda r: r["seconds"] / 60, energy_kj=lambda r: r["energy"] / 1000,
              interventions=lambda r: len(r["trace"]), entropy=lambda r: r["entropy"])


def paired(result, a, b, count=4000):
    """Mean difference a - b with a 95 % bootstrap interval; the machine is the unit of resampling."""
    out = {}
    for key, f in VALUES.items():
        by = defaultdict(lambda: defaultdict(list))
        for r in result["rows"]:
            by[r["seed"]][r["policy"]].append(float(f(r)))
        d = np.array([np.mean(m[a]) - np.mean(m[b]) for m in by.values()])
        draws = d[np.random.default_rng(0).integers(0, len(d), (count, len(d)))].mean(1)
        out[key] = [float(d.mean()), *map(float, np.percentile(draws, [2.5, 97.5]))]
    return out


def scenarios(result):
    out = defaultdict(dict)
    for s in dict.fromkeys(r["scenario"] for r in result["rows"]):
        for p, m in table(result, (s,)).items():
            out[s][p] = {k: m[k] for k in ("solved", "open", "unexplained", "errors", "cost")}
    return out


def main():
    data = {n: join(n) for n in SUITES}
    data = {n: d for n, d in data.items() if d}
    out = dict(suites={}, criteria={})
    for n, d in data.items():
        show(d)
        rivals = [p for p in dict.fromkeys(r["policy"] for r in d["rows"]) if p != "witness"]
        out["suites"][n] = dict(settings=d["settings"], machines=len({r["seed"] for r in d["rows"]}), table=table(d),
                                paired={p: paired(d, "witness", p) for p in rivals}, scenarios=scenarios(d))
    logs = [x for d in data.values() for r in d["rows"] for x in r.get("planner", []) if "cost" in x]
    out["planner"] = dict(plans=len(logs), proven=float(np.mean([x["proven"] for x in logs])), gap_max=float(max(x["cost"] - x["bound"] for x in logs)),
                          cuts_mean=float(np.mean([x["cuts"] for x in logs])), rounds_mean=float(np.mean([x["rounds"] for x in logs])),
                          rounds_max=max(x["rounds"] for x in logs))
    peaks = np.array([r["peak"] for d in data.values() for r in d["rows"] if r["trace"]])
    out["peaks"] = dict(episodes=len(peaks), winding=float(peaks[:, 0].max()), current=float(peaks[:, 1].max()), speed=float(peaks[:, 2].max()))
    for f in ("certificate_bound", "certificate_predict", "certificate_advice", "distinctions", "compact", "posthoc"):
        p = FULL / f"{f}.json"
        if p.exists():
            out[f] = json.loads(p.read_text())
    c, S = out["criteria"], out["suites"]
    T = lambda s, p="witness": S[s]["table"][p]
    D = lambda s, p: S[s]["paired"][p]
    judge = lambda name, ok, text: c.__setitem__(name, dict(passed=bool(ok), observed=text))
    f = lambda v, k=100: f"{v[0]*k:+.1f} [{v[1]*k:+.1f}, {v[2]*k:+.1f}]"
    d = D("main", "fixed+stop")
    ratio = T("main")["cost"] / T("main", "fixed+stop")["cost"]
    judge("C1", d["solved"][0] >= .10 and ratio <= .60, f"solved {f(d['solved'])} points; cost ratio {ratio:.2f}")
    judge("C2", T("main")["errors"] <= .05 and T("main")["false_alarm_healthy"] <= .05, f"errors {T('main')['errors']:.1%}; false alarms on healthy {T('main')['false_alarm_healthy']:.1%}")
    d = D("main", "greedy information")
    judge("C3", d["solved"][0] >= -.03 and d["cost"][0] <= 0, f"solved {f(d['solved'])} points; cost {f(d['cost'], 1)}")
    d = D("regreased", "greedy information")
    judge("C4", d["solved"][0] >= .05, f"solved {f(d['solved'])} points; cost {f(d['cost'], 1)}")
    d = D("main", "D-optimal")
    judge("C5", d["solved"][0] >= .10 and d["cost"][0] <= 0, f"solved {f(d['solved'])} points; cost {f(d['cost'], 1)}")
    d = D("main", "passive")
    judge("C6", d["solved"][0] >= .5, f"solved {f(d['solved'])} points")
    rows = out["certificate_bound"]["rows"]
    low = {k: min(binom.cdf(round(r[k] * r[n]), r[n], r[b]) for r in rows) * len(rows) for k, b, n in
           (("model_error", "bound_nonlinear", "model_trials"), ("plant_error", "bound_one_sweep", "plant_trials"))}
    judge("C7", low["model_error"] > .05, f"{len(rows)} pairs; corrected p: inference model {min(low['model_error'], 1):.2f}, full simulator {min(low['plant_error'], 1):.2g}")
    out["bound_p"] = low
    judge("C8", T("mismatch")["errors"] <= .10, f"errors {T('mismatch')['errors']:.1%}")
    judge("C9", T("outside")["errors"] <= .5, f"confident wrong statements {T('outside')['errors']:.1%}")
    judge("C10 (old)", peaks[:, 0].max() <= 70 and peaks[:, 1].max() <= 5 and peaks[:, 2].max() <= 330, f"largest true values {peaks[:, 0].max():.1f} C, {peaks[:, 1].max():.2f} A, {peaks[:, 2].max():.0f} rad/s")
    if "duty" in data["main"]["rows"][0]:
        rows = [r for d in data.values() for r in d["rows"] if r["trace"]]
        judge("C10a", peaks[:, 1].max() <= 5 and peaks[:, 2].max() <= 330, f"largest true values {peaks[:, 1].max():.2f} A, {peaks[:, 2].max():.0f} rad/s")
        over = [r["peak"][0] - max(70, r["duty"]["true"]) for r in rows]
        judge("C10b", max(over) <= 0, f"{sum(v > 0 for v in over)} of {len(over)} episodes above, worst {max(over):+.2f} K")
        cases = {(n, r["seed"], r["scenario"]): r["duty"] for n in ("main", "notools", "limited", "regreased", "mismatch", "outside") if n in data for r in data[n]["rows"]}.values()
        hot, cool = [x for x in cases if x["true"] > 70], [x for x in cases if x["true"] <= 70]
        a, b = np.mean([x["warning"] for x in hot]), np.mean([x["warning"] for x in cool])
        judge("C12", a >= .9 and b <= .05, f"{sum(x['warning'] for x in hot)} of {len(hot)} hot motors warned, {sum(x['warning'] for x in cool)} of {len(cool)} others")
        out["duty"] = list(cases)
    judge("C11", T("main")["think_ms"] < 1000, f"{T('main')['think_ms']:.0f} ms per decision")
    for k, v in c.items():
        print(k, "PASS" if v["passed"] else "FAIL", v["observed"])
    print(json.dumps({k: out[k] for k in ("planner", "peaks")}, indent=0))
    for n in S:
        print(n, {p: {k: [round(x, 3) for x in v] for k, v in q.items() if k in ("solved", "error", "cost", "minutes")} for p, q in S[n]["paired"].items() if p in ("greedy information", "fixed+stop")})
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
