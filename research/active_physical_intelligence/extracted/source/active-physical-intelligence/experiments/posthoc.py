"""Explanations looked for after the held-out runs. Not part of the criteria.

anchor: how far commissioning was from the truth, in units of its own stated uncertainty, for every main machine.
heat:   winding temperature at normal duty alone in every episode that left the envelope.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import run as R
import numpy as np

from seek import study
from seek.menu import menu
from seek.model import I

NAMES = ("R", "K", "tc", "b", "J", "Gwh", "Gha", "Ch", "Cw")


def anchor(seed):
    q, a, chi = study.commissioned(seed, R.CFG)
    err = np.array([np.log(q[n] / a.base[k]) for k, n in enumerate(NAMES)])
    keys = ("R", "K", "friction", "viscous", "J", "Gwh", "Gha", "Ch", "Cw")
    x = err.copy()
    x[3] -= x[2]
    j = [I[k] for k in keys]
    C = a.cov[np.ix_(j, j)]
    return dict(seed=seed, chi=float(chi), error=dict(zip(NAMES, err.tolist())), z=dict(zip(keys, (x / np.sqrt(np.diag(C))).tolist())),
                distance=float(x @ np.linalg.solve(C, x)))


def heat(args):
    seed, scenario = args
    q, _, _ = study.commissioned(seed, R.CFG)
    m, _ = study.episode(q, scenario, seed, list(study.SCENARIOS).index(scenario))
    by = {e.name: e for e in menu()}
    m.peak[:] = (-1e9, 0, 0)
    for _ in range(6):
        m.execute(by["watch 10 min"])
    return dict(seed=seed, scenario=scenario, duty_winding=float(m.peak[0]))


if __name__ == "__main__":
    full = R.ROOT / "results/full"
    rows = [r for f in sorted(full.glob("main_*.json")) for r in json.loads(f.read_text())["rows"]]
    hot = sorted({(r["seed"], r["scenario"]) for r in rows if r["peak"][0] > 70})
    with Pool(4) as pool:
        a, h = pool.map(anchor, sorted({r["seed"] for r in rows}), chunksize=1), pool.map(heat, hot)
    (full / "posthoc.json").write_text(json.dumps(dict(anchor=a, heat=h)))
    for r in sorted(a, key=lambda r: -r["distance"])[:6]:
        print(r["seed"], round(r["chi"], 2), "distance^2", round(r["distance"], 1), "(9 expected)", {k: round(v, 1) for k, v in r["z"].items()})
    print("median distance^2", np.median([r["distance"] for r in a]).round(1))
    print(h)
