"""run.py --seeds 7001:7006 --world a --split known,held-out --methods falsify,closed --output results/full/x.json"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from openw import baselines as B, faults, policy as Q, scoring, worlds_study  # noqa: E402
from openw.evidence import Engine  # noqa: E402
from openw.laws import HOME  # noqa: E402
from seek import policies as old, study  # noqa: E402
from seek.menu import menu as old_menu  # noqa: E402
from seek.safety import Envelope as OldEnvelope  # noqa: E402

CFG = json.loads((ROOT / "configs/noise.json").read_text())
PRE = json.loads((ROOT / "configs/preregistered.json").read_text()) if (ROOT / "configs/preregistered.json").exists() else {}
T = PRE.get("thresholds", dict(detect=9.0, reject=2.0, misfit=2.0, change=14.0))
METHODS = ("falsify", "posterior", "information", "lookahead", "long", "closed", "old greedy", "old witness", "fixed")
OPEN = {"falsify": (Q.Falsify, {}), "posterior": (Q.Falsify, dict(exonerate=False)), "information": (Q.Information, {}),
        "lookahead": (B.LookAhead, {}), "long": (Q.Falsify, dict(max_steps=10, budget=80.0)), "nometer": (Q.Falsify, {})}
OLD_LIBRARY = ("standstill zero",)


def pack(v, fam, r, **extra):
    s = scoring.score(v, fam)
    return dict(score=s, kind=v["kind"], known=sorted(v["top"][0]), open=v["top"][1], components=sorted(v["components"] or ()), law=v["law"], p=float(v["p"]),
                unverified=sorted({str(k[1]) for k in v["unverified"]}), cost=r["cost"], energy=r["energy"], seconds=r["seconds"], steps=[t["name"] for t in r["trace"]],
                peak=[float(q) for q in r["peak"]], think=r["think"], **extra)


def truth_excluded(f, against):
    """True if every class that puts the unknown law at the true place (beside the true known causes) has an e-value of 20 or more."""
    known, unknown = frozenset(f.known), f.component - {HOME[k] for k in f.known}
    if len(unknown) != 1:
        return None
    mine = [v for k, v in against.items() if k[0] == known and k[1] and unknown <= set(Q.where_key((frozenset(), k[1])))]
    return bool(mine and min(mine) >= np.log(20))


def job(args):
    seed, world, splits, methods, only = args
    q, anchor, chi, W = worlds_study.commissioned(seed, CFG, world)
    engine, closed = Engine(anchor, CFG), Engine(anchor, CFG, False)
    rows = []
    for n, f in enumerate(faults.KNOWN + faults.FAMILIES):
        if f.split not in splits or (only and f.name not in only):
            continue
        m, _ = faults.episode(q, f, seed, n, W)
        data, ctx = Q.begin(m, anchor, CFG)
        engine.x = None
        first = engine.update(data)
        tag = dict(seed=seed, world=world, family=f.name, split=f.split, truth=sorted(f.component), truth_known=sorted(f.known), laws=list(f.law))
        for name in methods:
            clone = study.fork(m)
            if name in OPEN:
                rule, change = OPEN[name]
                menu = Q.menu(voltmeter=name != "nometer")
                r = Q.investigate(rule(), clone, engine, menu, data, ctx, first, {**Q.SETTINGS, **change})
                e = r["verdict"]["against"]
                extra = dict(excluded_truth=truth_excluded(f, e),
                             evidence={str((sorted(k[0]), k[1])): round(float(v), 2) for k, v in e.items() if not k[0]})
                rows.append(dict(tag, method=name, **pack(r["verdict"], f, r, **extra)))
                if name == "falsify":
                    v = B.sparse_identification(engine, r["data"])
                    rows.append(dict(tag, method="sparse identification", **pack(v, f, r)))
                    t = time.perf_counter()
                    fold = B.Folded(engine)
                    for s, z in r["data"].items:
                        fold.fold(s, z)
                    b = fold.belief()
                    t = time.perf_counter() - t
                    v = Q.claims(b, Q.SETTINGS, True, (), final=True)
                    full = Q.claims(r["belief"], Q.SETTINGS, True, (), final=True)
                    gap = np.abs((b.log - b.log[0]) - (r["belief"].log - r["belief"].log[0]))[r["belief"].prob > .01]
                    rows.append(dict(tag, method="bounded memory", **pack(v, f, r, same=bool(v["kind"] == full["kind"] and v["top"] == full["top"]),
                                     same_top=bool(v["top"] == full["top"]), gap=float(gap.max()), bytes=fold.bytes(), fold_seconds=t / len(r["data"].items))))
            elif name == "closed":
                r = Q.investigate(Q.Information(), clone, closed, Q.menu(), data, ctx, None, {**Q.SETTINGS, "exonerate": False})
                stat = float(B.misfit(r["data"], r["belief"].mean[r["belief"].lead[0]], closed.mean, closed.P0))
                rows.append(dict(tag, method="closed greedy", **pack(r["verdict"], f, r, stat=stat)))
                v = r["verdict"] if stat < T["misfit"] else B.verdict_of((), None, (), "outside")
                rows.append(dict(tag, method="open-set rejection", **pack(v, f, r, stat=stat)))
            elif name in ("old greedy", "old witness"):
                start = old.passive_phase(clone, anchor, CFG)
                rule = old.Greedy() if name == "old greedy" else old.Witness()
                r = old.investigate(rule, clone, anchor, CFG, old_menu(), start, {**old.SETTINGS, "envelope": OldEnvelope()})
                cause = r["cause"] or frozenset()
                v = B.verdict_of(cause, None, (HOME[c] for c in cause), {"resolved": "known" if cause else "healthy", "ambiguous": "ambiguous", "unexplained": "outside"}[r["kind"]])
                rows.append(dict(tag, method=name, **pack(v, f, r)))
            elif name == "fixed":
                r = Q.investigate(Q.Fixed(), clone, closed, Q.menu(), data, ctx, None, {**Q.SETTINGS, "exonerate": False, "confidence": 1.1})
                v, stat, fit = B.residual_bank(closed, r["data"], T["detect"], T["reject"])
                rows.append(dict(tag, method="residual bank", **pack(v, f, r, stat=stat, fit=fit)))
                track = B.change_detector(engine, r["data"])
                rows.append(dict(tag, method="change detection", **pack(v, f, r, track=track)))
                rows[-1]["score"] = "alarm" if max(track) >= T["change"] else "quiet"
                rows[-1]["latency"] = next((k for k, t in enumerate(track) if t >= T["change"]), None)
        if "oracle" in splits or "falsify" in methods:  # can the full menu tell this episode from every known or healthy explanation?
            clone = study.fork(m)
            c2 = {**ctx, "log": []}
            d2 = type(data)(data.base, CFG)
            d2.items = list(data.items)
            for e in Q.menu():
                Q.record(clone, e, c2, d2, anchor.base)
            engine.x = None
            b = engine.update(d2)
            inside = max(l for h, l in zip(b.labels, b.log) if h.key[1] is None and (h.known <= frozenset(f.known) or f.split == "known" or True))
            outside = max(l for h, l in zip(b.labels, b.log) if h.key[1] is not None)
            for r in rows:
                if r["family"] == f.name:
                    r["separable"] = float(outside - inside)
    return dict(seed=seed, chi=chi, rows=rows, broken=[engine.broken, closed.broken])


def parse(text):
    a, b = map(int, text.split(":"))
    return list(range(a, b + 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--world", default="a")
    p.add_argument("--split", default="known,development,held-out")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--families", default="")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    t = time.time()
    work = [(s, a.world, a.split.split(","), a.methods.split(","), set(filter(None, a.families.split(",")))) for s in parse(a.seeds)]
    quiet = lambda: os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    with Pool(a.workers, initializer=quiet) as pool:
        out = pool.map(job, work, chunksize=1)
    rows = [r for o in out for r in o["rows"]]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(dict(world=a.world, seconds=time.time() - t, chi=[o["chi"] for o in out], broken=[o["broken"] for o in out], rows=rows)))
    from collections import Counter
    print(f"{time.time() - t:.0f} s, {len(rows)} rows")
    for m in dict.fromkeys(r["method"] for r in rows):
        sub = [r for r in rows if r["method"] == m]
        c = Counter(r["score"] for r in sub)
        print(f"{m:24s}", {k: round(v / len(sub), 3) for k, v in c.most_common()}, f"cost {np.mean([r['cost'] for r in sub]):.1f}")
