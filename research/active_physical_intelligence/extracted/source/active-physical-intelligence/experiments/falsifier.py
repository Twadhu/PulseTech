"""Dry run of the proposed falsification experiment: warm air (+6 K) against a thermistor that reads 6 K high.

One motor per seed, both set-ups, every experiment that needs no reference instrument, once each. Then the air
thermometer is allowed. The decision is the more probable of the two explanations.

    python experiments/falsifier.py --seeds 6001:6040 --output results/full/falsifier.json
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import run as R  # sets thread limits and the path
import numpy as np

from seek import infer as F, policies as Q, study
from seek.menu import menu

CFG = R.CFG
PAIR = [F.LABELS.index(("warm surroundings",)), F.LABELS.index(("thermistor+",))]


def job(seed):
    q, anchor, _ = study.commissioned(seed, CFG)
    out = []
    for truth in (0, 1):
        m, _ = study.episode(q, "healthy", seed, 400 + truth)
        k = R.study.Machine(dict(zip(study.P, m.p)) | ({"env": 6.0} if truth == 0 else {"bT": m.p[study.P["bT"]] + 6.0, "env": 0.0}), m.rng, ambient=m.ambient)
        data, context, _ = Q.passive_phase(k, anchor, CFG)
        def odds():
            b = F.compare(data, anchor, labels=PAIR)
            p = dict(zip(b.index, b.prob))
            return float(np.log(p[PAIR[truth]] + 1e-300) - np.log(p[PAIR[1 - truth]] + 1e-300) - (1 if truth == 0 else -1) * (F.LOG_PRIOR[PAIR[0]] - F.LOG_PRIOR[PAIR[1]]))
        passive = odds()
        for e in menu(("uncouple", "lock")):
            F.run(k, e, context, data)
        without = odds()
        F.run(k, next(e for e in menu() if e.name == "air temperature at motor"), context, data)
        out.append(dict(seed=seed, truth=truth, passive=passive, without=without, thermometer=odds()))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with Pool(a.workers) as pool:
        rows = [r for x in pool.map(job, R.parse(a.seeds), chunksize=1) for r in x]
    Path(a.output).write_text(json.dumps(dict(rows=rows)))
    for k in ("passive", "without", "thermometer"):
        print(k, "right", np.mean([r[k] > 0 for r in rows]).round(3), "median log odds for the truth", np.median([r[k] for r in rows]).round(2))
