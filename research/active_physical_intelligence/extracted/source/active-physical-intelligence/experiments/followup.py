"""Summarises the follow-up runs into results/followup.json."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from summarise import score

ROOT = Path(__file__).resolve().parents[1]
F, FULL = ROOT / "results/follow", ROOT / "results/full"
load = lambda p: json.loads(p.read_text())["rows"]
old = {(n, r["seed"], r["scenario"], r["policy"]): r for n in ("main", "regreased") for p in FULL.glob(f"{n}_[0-9]*.json") for r in load(p)}
out = {}


def compare(rows, suite):
    before = [old[(suite, r["seed"], r["scenario"], r["policy"])] for r in rows]
    f = lambda q: dict(speed_max=max(r["peak"][2] for r in q), above_330=sum(r["peak"][2] > 330 for r in q), episodes=len(q),
                       solved=float(np.mean([score(r) == "solved" for r in q])), cost=float(np.mean([r["cost"] for r in q])))
    return dict(before=f(before), after=f(rows))


out["encoder_main"] = compare(load(F / "margin_encoder_main.json"), "main")
out["encoder_regreased"] = compare(load(F / "margin_encoder_regreased.json"), "regreased")
rows = [r for k in (1, 2) for r in load(F / f"margin_all_{k}.json")]
out["all"] = {p: compare([r for r in rows if r["policy"] == p], "main") for p in ("witness", "greedy information")}
rows = load(F / "falsifier.json")
out["falsifier"] = {k: float(np.mean([r[k] > 0 for r in rows])) for k in ("passive", "without", "thermometer")}
out["falsifier"].update({k + "_odds": float(np.median([r[k] for r in rows])) for k in ("passive", "without", "thermometer")}, runs=len(rows))
p = out["falsifier"]["without"]
out["falsifier"]["limits"] = {n: next((k for k in range(n + 1) if binom.sf(k - 1, n, p) < .05), None) for n in (20, 30, 40)}
(ROOT / "results/followup.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
