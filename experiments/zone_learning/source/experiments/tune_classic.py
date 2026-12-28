"""Tune EWMA, CUSUM and fixed thresholds on development seeds: lowest missed time with healthy false alarms <= 0.5% per channel."""
import itertools
from multiprocessing import Pool

from bench import *
from closure import plant
from lifetime import cases, tour

MARGIN = [0.025, 0.005, 0.13, 0.035, 0.05]
BASE = [0.030, 0.0065, 0.17, 0.08, 0.20]  # margin plus typical error, per channel


def options(kind, scale, speed):
    lam = [0.5, 0.5, 0.5, min(1, 0.1 * speed), min(1, 0.2 * speed)]
    # No chart may signal inside the specified healthy tolerance, whatever the tuning says.
    config = {"lam": lam, "k": [max(m, 0.5 * scale * b) for m, b in zip(MARGIN, BASE, strict=True)], "h": [max(m, scale * b) for m, b in zip(MARGIN, BASE, strict=True)]}
    if kind == "cusum":
        config["h"] = [scale * b * f * speed for b, f in zip(BASE, (1, 1, 1, 3, 3), strict=True)]
    if kind == "adaptive_ewma":
        config["track"] = 0.02 * speed
    return config


def job(seed):
    machines, crec, model = common.fleet(seed)
    book = cases()
    names = [n for n in book if n.endswith("_healthy") or n.startswith("B_")]
    plans = [{"machine": m, "seed": [seed, 9, m], "sessions": tour(book[n]["tour"]), "fault": book[n]["fault"],
              "loss": book[n].get("loss", 0.0)} for n in names for m in range(5)]
    rec = plant.simulate(machines, plans)
    out = {}
    for kind, scale, speed in itertools.product(("shewhart", "ewma", "cusum", "adaptive_ewma"), (0.35, 0.5, 0.7, 1, 1.4, 2, 2.8, 4), (0.5, 1, 2)):
        if kind == "shewhart" and speed != 1:
            continue
        monitor = classic.ClassicMonitor(kind, options(kind, scale, speed)).commission(crec, model)
        monitor.score(rec)
        alarm = (monitor.ratio > 1).any(-1).reshape(len(names), 5, -1, 6)
        for c, fault in enumerate(("current_sensor", "magnet", "friction", "resistance", "cooling")):
            false = np.mean([alarm[i, ..., c].mean() for i, n in enumerate(names) if n.endswith("_healthy")])
            i = names.index(f"B_{fault}")
            miss = (~alarm[i, ..., c])[:, np.abs(book[names[i]]["fault"][:, ::5]).max(0) > 0].mean()
            out[kind, c, scale, speed] = false, miss
    return out


if __name__ == "__main__":
    with Pool(3) as pool:
        got = pool.map(job, [101, 102, 103])
    chosen, table = {}, []
    for kind in ("shewhart", "ewma", "cusum", "adaptive_ewma"):
        picks = []
        for c in range(5):
            rows = [(k, *np.mean([g[k] for g in got], 0)) for k in got[0] if k[:2] == (kind, c)]
            table += [{"kind": kind, "channel": c, "scale": k[2], "speed": k[3], "false_alarm": f, "missed": q} for k, f, q in rows]
            good = [r for r in rows if r[1] <= 0.005] or [min(rows, key=lambda r: r[1])]
            picks.append(min(good, key=lambda r: (r[2], r[1])))
        print(kind, [(k[2:], f"{100 * f:.2f}% / {100 * q:.0f}%") for k, f, q in picks])
        parts = [options(kind, *k[2:]) for k, _, _ in picks]
        chosen[kind] = {key: [part[key][c] for c, part in enumerate(parts)] for key in ("lam", "k", "h")}
        if kind == "adaptive_ewma":
            chosen[kind]["track"] = [part["track"] for part in parts]
    (HERE / "configs/classic.json").write_text(json.dumps({
        "rule": "per channel: lowest missed time with healthy false alarms <= 0.5%", "seeds": [101, 102, 103],
        "chosen": chosen, "grid": table}, indent=1) + "\n")
