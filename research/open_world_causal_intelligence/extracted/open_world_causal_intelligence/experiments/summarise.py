"""results/full/*.json -> results/open_world_causal_results.json with every number used in the report and the preregistered criteria."""
import json
from collections import Counter, defaultdict
from glob import glob
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WRONG, RIGHT = ("wrong", "missed", "false alarm", "partial"), ("exact", "qualified", "localised", "detected")
load = lambda pattern: [r for f in sorted(glob(str(ROOT / pattern))) for r in json.load(open(f))["rows"]]
A, B, X = load("results/full/a_*.json"), load("results/full/b_*.json"), load("results/full/ablation.json")
rng = np.random.default_rng(1)
SEP = {(r["seed"], r["family"]): r["separable"] for r in A}
for r in X:  # the ablation uses the same episodes, so the property of the episode is the same
    r["separable"] = SEP[r["seed"], r["family"]]

benign = lambda r: "(benign)" in r["family"]
healthy = lambda r: r["split"] == "known" and r["family"].startswith("healthy")
known = lambda r: r["split"] == "known" and not healthy(r)
new = lambda r: r["split"] == "held-out" and not benign(r)
sep = lambda r: r["separable"] >= np.log(20)
GROUPS = {"known faults": known, "healthy": healthy, "development unknowns": lambda r: r["split"] == "development", "held-out unknowns": new,
          "held-out unknowns, distinguishable": lambda r: new(r) and sep(r), "held-out unknowns, not distinguishable": lambda r: new(r) and not sep(r),
          "held-out healthy changes": lambda r: r["split"] == "held-out" and benign(r)}
STAT = {
    "exact": lambda r: r["score"] in ("exact", "qualified"),
    "confident_error": lambda r: r["score"] in WRONG,
    "coverage": lambda r: r["score"] != "open",
    "right_place": lambda r: r["score"] in ("exact", "localised", "qualified"),
    "flagged_as_unlisted": lambda r: r["kind"] in ("open", "outside"),
    "cost": lambda r: r["cost"], "experiments": lambda r: len(r["steps"]), "energy_J": lambda r: r["energy"], "seconds": lambda r: r["seconds"],
    "think_s": lambda r: float(np.sum(r["think"])),
}


def boot(rows, f):
    by = defaultdict(list)
    for r in rows:
        by[r["seed"]].append(float(f(r)))
    s = np.array([[sum(v), len(v)] for v in by.values()])
    k = rng.integers(len(s), size=(2000, len(s)))
    t = s[k].sum(1)
    lo, hi = np.quantile(t[:, 0] / t[:, 1], [.025, .975])
    return [round(float(q), 4) for q in (s[:, 0].sum() / s[:, 1].sum(), lo, hi)]


def paired(rows, a, b, f):
    d = defaultdict(dict)
    for r in rows:
        if r["method"] in (a, b):
            d[r["seed"], r["family"]][r["method"]] = float(f(r))
    out = [dict(seed=k[0], v=v[a] - v[b]) for k, v in d.items() if len(v) == 2]
    return boot(out, lambda r: r["v"])


def table(rows):
    out = {}
    for m in dict.fromkeys(r["method"] for r in rows):
        if m == "change detection":
            continue
        out[m] = {g: dict({k: boot(S, f) for k, f in STAT.items()}, n=len(S), scores=dict(Counter(r["score"] for r in S)))
                  for g, keep in GROUPS.items() if (S := [r for r in rows if r["method"] == m and keep(r)])}
    return out


main = [r for r in A if r["method"] == "falsify"]
T = dict(world_a=table(A), world_b=table(B))
seeds = {r["seed"] for r in X}
T["ablation"] = table([r for r in A if r["seed"] in seeds and r["method"] in ("falsify", "information")] + X)
fam = {}
for w, rows in (("world_a", A), ("world_b", B)):
    fam[w] = {m: {f: dict(Counter(r["score"] for r in rows if r["family"] == f and r["method"] == m)) for f in dict.fromkeys(r["family"] for r in rows)}
              for m in dict.fromkeys(r["method"] for r in rows)}
law = [r for r in main if r["split"] == "held-out" and r["laws"] and r["kind"] == "open" and r["score"] == "exact"]
named = [r for r in law if r["law"]]
laws = dict(right_place_and_a_law_exists=len(law), law_named=len(named), law_right=sum(r["law"] in r["laws"] for r in named),
            named=dict(Counter(f"{r['family']} -> {r['law']}" for r in law)))
nolaw = [r for r in main if new(r) and not r["laws"] and r["kind"] == "open" and r["score"] == "exact"]
laws["no_dictionary_law_exists"] = dict(right_place=len(nolaw), a_law_was_named_anyway=sum(bool(r["law"]) for r in nolaw))
track = [r for r in A if r["method"] == "change detection"]
change = {g: dict(alarm=boot(S, lambda r: r["score"] == "alarm"), median_experiments_to_alarm=(float(np.median(q)) if (q := [r["latency"] for r in S if r["latency"] is not None]) else None))
          for g, keep in GROUPS.items() if (S := [r for r in track if keep(r)])}
peaks = {w: np.max([r["peak"] for r in rows if r["method"] in ("falsify", "long", "information")], axis=0).round(2).tolist() for w, rows in (("world_a", A), ("world_b", B))}
over = [dict(world=r["world"], seed=r["seed"], family=r["family"], method=r["method"], peak=np.round(r["peak"], 1).tolist()) for r in A + B
        if r["method"] in ("falsify", "long", "information", "old greedy", "old witness", "closed greedy", "residual bank") and (r["peak"][0] > 70 or r["peak"][1] > 5 or r["peak"][2] > 330)]


def curve(rows, conf):
    rows = sorted((r for r in rows if r["kind"] != "ambiguous"), key=lambda r: -conf(r))
    return rows


def risk(rows, total, conf):
    S = curve(rows, conf)
    bad = np.cumsum([r["score"] in WRONG for r in S])
    k = np.unique(np.linspace(1, len(S), 60).astype(int))
    return [[float(i / total), float(bad[i - 1] / i)] for i in k]


everything = lambda r: r["split"] != "development"
RC = {}
for m, conf in (("falsify", lambda r: r["p"]), ("long", lambda r: r["p"]), ("closed greedy", lambda r: -r["stat"]), ("sparse identification", lambda r: -r["cost"]),
                ("residual bank", lambda r: -r["fit"])):
    S = [r for r in A if r["method"] == m and everything(r)]
    if S:
        RC[m] = risk(S, len(S), conf)
mem = [r for r in A if r["method"] == "bounded memory"]
memory = dict(same_verdict=boot(mem, lambda r: r["same"]), same_leading_hypothesis=boot(mem, lambda r: r["same_top"]), bytes=mem[0]["bytes"],
              median_gap_nats=float(np.nanmedian([r["gap"] for r in mem])), p90_gap_nats=float(np.nanquantile([r["gap"] for r in mem], .9)),
              fold_ms=1000 * float(np.median([r["fold_seconds"] for r in mem])))
excl = [r for r in main if r["split"] == "held-out" and r["excluded_truth"] is not None]
G = T["world_a"]["falsify"]
rivals = [m for m in T["world_a"] if m not in ("falsify", "long", "information", "bounded memory")]
place = {m: paired([r for r in A if new(r)], "falsify", m, STAT["right_place"]) for m in rivals}
err = {m: paired([r for r in A if new(r)], "falsify", m, STAT["confident_error"]) for m in rivals + ["information"]}
cost = paired([r for r in A if known(r)], "falsify", "old greedy", STAT["cost"])
ratio = G["known faults"]["cost"][0] / T["world_a"]["old greedy"]["known faults"]["cost"][0]
bprop = T["world_b"]["falsify"].get("held-out unknowns, distinguishable")
own = [r for r in main if r["peak"][0] > 70 or r["peak"][1] > 5 or r["peak"][2] > 330] + [r for r in B if r["method"] == "falsify" and (r["peak"][0] > 70 or r["peak"][1] > 5 or r["peak"][2] > 330)]
ex = boot(excl, lambda r: r["excluded_truth"])
C = [
    ["P1", G["held-out unknowns, distinguishable"]["confident_error"], G["held-out unknowns, distinguishable"]["confident_error"][0] < .05],
    ["P2", G["known faults"]["exact"], G["known faults"]["exact"][0] >= .90],
    ["P3", G["healthy"]["confident_error"], G["healthy"]["confident_error"][0] < .05],
    ["P4", G["held-out unknowns"]["coverage"], G["held-out unknowns"]["coverage"][0] >= .5],
    ["P5", place, all(v[1] > 0 for v in place.values())],
    ["P6", [laws["law_right"], laws["law_named"], len(law)], bool(law) and laws["law_right"] / len(law) >= .8],
    ["P7", ratio, ratio <= 1.2],
    ["P8", len(own), not own],
    ["P9", ex, ex[0] <= .05],
    ["P10", bprop["confident_error"], bprop["confident_error"][0] < .05],
    ["P11", memory["same_verdict"], memory["same_verdict"][0] >= .9],
]
bad = [dict(world=r["world"], seed=r["seed"], family=r["family"], score=r["score"], kind=r["kind"], known=r["known"], open=r["open"], law=r["law"], p=r["p"], separable=r["separable"], steps=r["steps"])
       for r in A + B if r["method"] == "falsify" and r["score"] in WRONG]
out = dict(note="Simulation only. All percentages are shares with a 95 % bootstrap interval over motors.", tables=T, families=fam, criteria=[dict(id=a, value=b, passed=bool(c)) for a, b, c in C],
           laws=laws, change_detection=change, peaks=peaks, outside_envelope=over, risk_coverage=RC, bounded_memory=memory, paired_right_place=place, paired_confident_error=err,
           paired_cost_vs_old_greedy_known=cost, confident_errors_of_the_proposed_method=bad)
for name in ("theorems", "geometry", "bound_discrepancy", "posthoc"):
    f = ROOT / f"results/{name}.json"
    if f.exists():
        out[name] = json.loads(f.read_text())
(ROOT / "results/open_world_causal_results.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    for c in out["criteria"]:
        print(c["id"], "pass" if c["passed"] else "FAIL", c["value"])
    for w in ("world_a", "world_b", "ablation"):
        for m, t in T[w].items():
            print(w, f"{m:22s}", {g[:26]: [round(100 * t[g][k][0], 1) for k in ("exact", "confident_error", "coverage", "right_place")] + [t[g]["cost"][0]] for g in t if "development" not in g})
    print(laws); print(change); print(memory); print(peaks, len(over)); print(len(bad))
