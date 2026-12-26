"""Three checks of what the witness calculation claims.

bound   Two witness states get the same exhaustive experiments (every allowed one, three times). The most powerful test
        between them must not beat the bound Phi(-sqrt(S)/2). Data come from the inference model and from the full plant.
predict Predicted separation of single experiments against the realised change of log odds.
advice  Episodes left open with a limited menu are continued with the full menu: does the named missing evidence resolve them?

    python experiments/certificate.py --study bound --seeds 3201:3212 --output results/certificate_bound.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R  # noqa: E402  (sets thread limits and the path)
import numpy as np  # noqa: E402
from scipy.stats import binom, norm  # noqa: E402

from seek import infer as F, policies as Q, study  # noqa: E402
from seek.menu import menu  # noqa: E402
from seek.model import I, N, Setup, noise_covariance  # noqa: E402
from seek.plant import KEYS, Machine  # noqa: E402
from seek.safety import Envelope

CFG = R.CFG
Q.SETTINGS["envelope"] = Envelope(encoder_margin=0.0)  # as in rounds 1 and 2


def start(seed, number, scenario, experiments):
    q, anchor, _ = study.commissioned(seed, CFG)
    machine, truth = study.episode(q, scenario, seed, number)
    data, context, belief = Q.passive_phase(machine, anchor, CFG)
    st = Q.State(anchor, CFG, experiments, context, belief, data, None, {**Q.SETTINGS, "reserve": 3.0})
    return q, anchor, machine, truth, data, context, belief, st


def as_machine(anchor, theta, q, rng, ambient, state):
    """The full plant with the parameters of a witness state."""
    r = dict(q)
    base = dict(zip(("R", "K", "tc", "b", "J", "Gwh", "Gha", "Ch", "Cw", "alpha", "kb", "eta", "JL"), anchor.base))
    t = {k: theta[I[k]] for k in I}
    r.update(R=base["R"] * np.exp(t["R"]), K=base["K"] * np.exp(t["K"]), tc=base["tc"] * np.exp(t["friction"]),
             b=base["b"] * np.exp(t["friction"] + t["viscous"]), J=base["J"] * np.exp(t["J"]), Gwh=base["Gwh"] * np.exp(t["Gwh"]),
             Gha=base["Gha"] * np.exp(t["Gha"]), Ch=base["Ch"] * np.exp(t["Ch"]), Cw=base["Cw"] * np.exp(t["Cw"]),
             JL=base["JL"] * np.exp(t["JL"]), oi=t["oi"], gi=t["gi"], gw=t["gw"], bT=t["bT"], env=t["env"], load=max(t["load"], 0),
             kappa=t["kappa"], kb=base["kb"] * np.exp(t["kb"]), gV=0.0)
    m = Machine(r, rng, ambient=ambient)
    m.state[:] = state
    return m


def bound(seed):
    out = []
    experiments = menu(())
    for number, scenario in enumerate(study.SCENARIOS):
        if number % 3 != seed % 3:
            continue
        q, anchor, machine, truth, data, context, belief, st = start(seed, number, scenario, experiments)
        pairs = Q.Witness().pairs(st)
        times = st.allowed * 3.0
        if not pairs:
            continue
        found = sorted(((p.worst(times), p) for p in pairs), key=lambda v: v[0][0])
        (linear, _), p = found[0]
        D, z = Q.Witness.refine(st, p, times)
        price = float(z @ p.Q @ z)
        S = D - price
        a, b = belief.mean[p.a] + z[:N], belief.mean[p.b] + z[N:]
        rng = np.random.default_rng([seed, 9, number])
        limit = float(norm.cdf(-np.sqrt(S) / 2))
        row = dict(seed=seed, scenario=scenario, pair=["+".join(F.LABELS[belief.index[k]]) or "healthy" for k in (p.a, p.b)],
                   D=D, linear_D=linear, S=S, price=price, bound=limit)
        # inference model, non-linear, Gaussian noise
        runs, wrong, exact = 400, 0, 0.0
        parts = []
        for s, n in zip(st.setups, times):
            if n:
                ya, Sa, A = s.linear(anchor.base, a)
                yb = s.predict(anchor.base, b)[0]
                C = noise_covariance(s, A, CFG)
                parts += [(ya, yb, C)] * int(n)
                exact += n * float((ya - yb) @ np.linalg.solve(C, ya - yb))
        llr = np.zeros((2, runs))
        for ya, yb, C in parts:
            L, W = np.linalg.cholesky(C), np.linalg.inv(C)
            for side, y in enumerate((ya, yb)):
                x = y + rng.normal(size=(runs, len(y))) @ L.T
                da, db = x - ya, x - yb
                llr[side] += .5 * (np.einsum("ij,jk,ik->i", db, W, db) - np.einsum("ij,jk,ik->i", da, W, da))
        wrong = int((llr[0] < 0).sum() + (llr[1] >= 0).sum())
        row.update(model_error=wrong / (2 * runs), model_trials=2 * runs, S_nonlinear=exact, bound_nonlinear=float(norm.cdf(-np.sqrt(exact) / 2)))
        # full plant: same test, realistic physics; one sweep of the allowed menu
        reps, wrong = 16, 0
        s1 = 0.0
        for rep in range(reps):
            for side, theta in enumerate((a, b)):
                m = as_machine(anchor, theta, q, np.random.default_rng([seed, 11, number, rep, side]), machine.ambient, machine.state)
                m.state[2:4] = machine.state[2:4] + truth["bT"] - theta[I["bT"]]  # both states show the same thermometer reading now
                c, total = dict(context), 0.0
                c["Th"] = float(m.state[3] + theta[I["bT"]])
                d = F.Data(anchor.base, CFG)
                for e, ok in zip(experiments, st.allowed):
                    if ok:
                        F.run(m, e, c, d)
                for s, x in d.items:
                    ya, _, A = s.linear(anchor.base, a)
                    yb = s.predict(anchor.base, b)[0]
                    W = np.linalg.inv(noise_covariance(s, A, CFG))
                    total += .5 * ((x - yb) @ W @ (x - yb) - (x - ya) @ W @ (x - ya))
                    if rep == 0 and side == 0:
                        s1 += float((ya - yb) @ W @ (ya - yb))
                wrong += (total < 0) if side == 0 else (total >= 0)
        row.update(plant_error=wrong / (2 * reps), plant_trials=2 * reps, bound_one_sweep=float(norm.cdf(-np.sqrt(s1) / 2)))
        out.append(row)
    return out


def predict(seed):
    out = []
    experiments = menu()
    for number, scenario in enumerate(study.SCENARIOS):
        if number % 2 != seed % 2:
            continue
        q, anchor, machine, truth, data, context, belief, st = start(seed, number, scenario, experiments)
        cause = frozenset(study.SCENARIOS[scenario])
        own = [k for k in range(len(belief.prob)) if F.CLASS[belief.index[k]] == cause]
        other = [k for k in range(len(belief.prob)) if F.CLASS[belief.index[k]] != cause and belief.prob[k] > .003]
        if not own or not other:
            continue
        keep = [own[0], other[0]]
        labels = [belief.index[k] for k in keep]
        before = float(np.log(belief.prob[keep[0]] / belief.prob[keep[1]]))
        for u, (rows, C) in enumerate(st.predictions(keep)):
            if not st.allowed[u]:
                continue
            p = Q.make_pair(0, 1, 1.0, [(rows[0][0], rows[0][1], rows[1][0], rows[1][1], np.linalg.inv(C))], belief.cov[keep[0]], belief.cov[keep[1]])
            D, _ = p.worst([1.0])
            m, c, d = study.fork(machine), dict(context), F.Data(anchor.base, CFG)
            d.items = list(data.items)
            F.run(m, experiments[u], c, d)
            after = F.compare(d, anchor, labels=labels)
            at = {i: x for i, x in zip(after.index, after.prob)}
            odds = float(np.log(max(at[labels[0]], 1e-300) / max(at[labels[1]], 1e-300)))
            out.append(dict(seed=seed, scenario=scenario, experiment=experiments[u].name, predicted=D / 2, realised=odds - before))
    return out


def advice(seed):
    out = []
    small, full = menu(()), menu()
    for number, scenario in enumerate(study.SCENARIOS):
        q, anchor, machine, truth, data, context, belief, st = start(seed, number, scenario, small)
        r = Q.investigate(Q.Witness(), machine, anchor, CFG, small, (data, context, belief), keep=True)
        if r["kind"] != "ambiguous":
            continue
        where = r.pop("final")
        st = Q.State(anchor, CFG, full, where[1], where[2], where[0], None, Q.SETTINGS)
        w = Q.Witness()
        w.choose(st)
        named = [n for n, _ in w.log[-1].get("plan", [])]
        row = dict(seed=seed, scenario=scenario, named=named, needs=sorted({e.needs for e in full if e.name in named and e.needs}))
        for name, policy in (("witness", Q.Witness()), ("greedy", Q.Greedy()), ("fixed", Q.Fixed(("reference tachometer", "reference thermometer", "reference current clamp", "air temperature at motor", "idle coast-down"), True))):
            x = Q.investigate(policy, study.fork(machine), anchor, CFG, full, where)
            row[name] = dict(solved=x["kind"] == "resolved" and x["cause"] == frozenset(study.SCENARIOS[scenario]),
                             error=x["kind"] == "resolved" and x["cause"] != frozenset(study.SCENARIOS[scenario]), cost=x["cost"], steps=len(x["trace"]))
        out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", required=True, choices=["bound", "predict", "advice"])
    p.add_argument("--seeds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    t = time.time()
    quiet = lambda: os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    with Pool(a.workers, initializer=quiet) as pool:
        rows = [r for part in pool.map(globals()[a.study], R.parse(a.seeds), chunksize=1) for r in part]
    Path(a.output).write_text(json.dumps(dict(study=a.study, seconds=time.time() - t, rows=rows)))
    print(a.study, len(rows), "rows", round(time.time() - t), "s")
    if a.study == "bound":
        for k, b, n in (("model_error", "bound_nonlinear", "model_trials"), ("plant_error", "bound_one_sweep", "plant_trials")):
            low = [binom.cdf(round(r[k] * r[n]), r[n], r[b]) for r in rows]
            print(k, "mean", np.mean([r[k] for r in rows]).round(3), "mean bound", np.mean([r[b] for r in rows]).round(3), "smallest p-value", np.min(low).round(4), "Bonferroni", round(.05 / len(rows), 4))
        print("linear vs non-linear S:", [(round(r["S"], 2), round(r["S_nonlinear"], 2)) for r in rows[:8]])
    if a.study == "predict":
        x, y = np.array([r["predicted"] for r in rows]), np.array([r["realised"] for r in rows])
        for lo, hi in ((0, .3), (.3, 1), (1, 3), (3, 10), (10, 1e9)):
            k = (x >= lo) & (x < hi)
            if k.any():
                print(f"predicted {lo}-{hi}: n={k.sum()} mean predicted {x[k].mean():.2f} realised {y[k].mean():.2f} median {np.median(y[k]):.2f}")
    if a.study == "advice":
        for n in ("witness", "greedy", "fixed"):
            print(n, "solved", np.mean([r[n]["solved"] for r in rows]).round(3), "error", np.mean([r[n]["error"] for r in rows]).round(3), "cost", np.mean([r[n]["cost"] for r in rows]).round(2))
