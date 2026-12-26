"""Which experiment separates which pair of explanations, and what stays impossible.

For each pair the passive record of a machine that really has the first cause is taken, both explanations are fitted, and
the least separation D (nuisances free to help the wrong explanation) is computed for every experiment and every class of
menu. D >= 18.4 guarantees a pairwise error below 5 % for equally likely explanations (linear Gaussian model).

    python experiments/distinctions.py --seeds 3901:3912 --output results/distinctions.json
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import run as R  # sets thread limits and the path
import numpy as np

from seek import infer as F, policies as Q, study
from seek.menu import menu
from seek.model import I, N, THETA
from seek.safety import Envelope

CFG = R.CFG
Q.SETTINGS["envelope"] = Envelope(encoder_margin=0.0)  # as in rounds 1 and 2
ONE = lambda c: [l for l in F.LABELS if len(l) == 1 and F.CAUSE[l[0]] == c]
PAIRS = {  # name: (scenario, own labels, rival labels)
    "friction | unknown load": ("friction", ONE("friction"), [()]),
    "magnet | encoder scale": ("magnet", ONE("magnet"), ONE("encoder scale")),
    "magnet | encoder scale, friction baseline lost": ("magnet", ONE("magnet"), ONE("encoder scale")),
    "cooling | warm surroundings": ("cooling", ONE("cooling"), ONE("warm surroundings")),
    "cooling | thermistor": ("cooling", ONE("cooling"), ONE("thermistor")),
    "warm surroundings | thermistor": ("healthy, warm surroundings", ONE("warm surroundings"), ONE("thermistor")),
    "resistance | thermistor (hot copper)": ("resistance", ONE("resistance"), ONE("thermistor")),
    "resistance | current gain": ("resistance", ONE("resistance"), ONE("current gain")),
    "current offset | friction": ("current offset", ONE("current offset"), ONE("friction")),
}
GROUPS = {"loaded, no tools": lambda e: not e.needs, "+ uncoupling and rotor lock": lambda e: e.needs != "tool", "+ instruments": lambda e: True}
ENOUGH = 8 * np.log(.5 / .05)


def job(seed):
    out, experiments = [], menu()
    q, anchor0, _ = study.commissioned(seed, CFG)
    for number, (name, (scenario, own, rival)) in enumerate(PAIRS.items()):
        lost = "lost" in name
        anchor = anchor0.without_friction_baseline() if lost else anchor0
        machine, _ = study.episode(q, scenario, seed, 300 + number, lost)
        data, context, _ = Q.passive_phase(machine, anchor, CFG)
        labels = [F.LABELS.index(l) for l in own + rival]
        belief = F.compare(data, anchor, labels=labels)
        at = {j: k for k, j in enumerate(belief.index)}
        a = min(at[F.LABELS.index(l)] for l in own)
        b = min(at[F.LABELS.index(l)] for l in rival)
        st = Q.State(anchor, CFG, experiments, context, belief, data, None, Q.SETTINGS)
        table = st.predictions([a, b])
        pair = Q.make_pair(a, b, ENOUGH, [(r[0][0], r[0][1], r[1][0], r[1][1], np.linalg.inv(C)) for r, C in table], belief.cov[a], belief.cov[b])
        value = lambda n: float(min(pair.worst(n)[0], Q.Witness.refine(st, pair, n)[0]))
        eye = np.eye(len(experiments))
        single = [value(n) for n in eye]
        linear = [pair.worst(n)[0] for n in eye]
        best = (0.0, None)
        for x in range(len(eye)):
            for y in range(x):
                both = pair.worst(eye[x] + eye[y])[0]
                gain = both - linear[x] - linear[y]
                if gain > best[0]:
                    best = (float(gain), [experiments[x].name, experiments[y].name, linear[x], linear[y], both])
        row = dict(seed=seed, pair=name, passive_log_odds=float(np.log(belief.prob[a] / max(belief.prob[b], 1e-300))), single=single,
                   allowed=st.allowed.tolist(), synergy=best[1])
        for g, f in GROUPS.items():
            inside = np.array([f(e) for e in experiments])
            row[g] = value(3.0 * (inside & st.allowed))
            row[g + ", unrestricted"] = value(3.0 * inside)
        plan = Q.plan([pair], st.cost, st.allowed, 3) if row["+ instruments"] >= ENOUGH else None
        row["cheapest"] = None if plan is None else dict(cost=plan.cost, plan=[[experiments[k].name, int(plan.times[k])] for k in np.flatnonzero(plan.times)])
        out.append(row)
    # local practical identifiability from the passive record alone: every parameter free, no anchor
    machine, _ = study.episode(q, "healthy", seed, 0)
    data, _, belief = Q.passive_phase(machine, anchor0, CFG)
    H = data.normal(belief.mean[0])[0]
    scale = np.array([.02, .01, .1, .1, .01, .1, .1, .1, .1, .015, .006, .003, .5, 1.0, .03, .5, .2, .1])
    s = np.linalg.svd(H * np.outer(scale, scale), compute_uv=False)
    P = np.linalg.inv(H + np.linalg.inv(anchor0.prior(())[1]))
    fisher = dict(singular_values=s.tolist(), sd_with_anchor=dict(zip(THETA, np.sqrt(np.diag(P)).tolist())),
                  sd_prior=dict(zip(THETA, np.sqrt(np.diag(anchor0.prior(())[1])).tolist())))
    return dict(rows=out, fisher=fisher)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    quiet = lambda: os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # HiGHS prints from C++
    with Pool(a.workers, initializer=quiet) as pool:
        parts = pool.map(job, R.parse(a.seeds), chunksize=1)
    rows = [r for x in parts for r in x["rows"]]
    names = [e.name for e in menu()]
    Path(a.output).write_text(json.dumps(dict(enough=ENOUGH, experiments=names, rows=rows, fisher=[x["fisher"] for x in parts])))
    for name in PAIRS:
        r = [x for x in rows if x["pair"] == name]
        m = np.median([x["single"] for x in r], 0)
        print(f"{name:48s}", " ".join(f"{np.median([x[g] for x in r]):8.1f}" for g in GROUPS), "| best:", ", ".join(f"{names[k]} {m[k]:.1f}" for k in np.argsort(-m)[:3]))
        s = max((x["synergy"] for x in r if x["synergy"]), key=lambda v: v[4] - v[2] - v[3], default=None)
        print("     synergy", s)
    print("passive singular values (median)", np.median([x["fisher"]["singular_values"] for x in parts], 0).round(4))
