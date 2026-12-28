"""Why did one pair of the previous study beat its 'impossibility' bound (9 % errors against a stated 36 %)?

The old bound used the noise covariance of the *inference* model, which contains allowances for model error (constant and
slowly varying terms). In the plant those terms are not random. A lower bound on the error needs a covariance that the
real noise dominates; an upper bound needs one that dominates the real noise. The same matrix cannot serve both.

The pair is rebuilt exactly. Then the error of the old test is measured with more repetitions, the real noise covariance and
the real mean difference are estimated from the plant, and the bound is recomputed with them.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from scipy.stats import norm, binom

from seek import infer as F, policies as Q, study
from seek.menu import menu
from seek.model import I, N, noise_covariance
from seek.plant import Machine
from seek.safety import Envelope

CFG = json.loads((ROOT / "configs/noise.json").read_text())
Q.SETTINGS["envelope"] = Envelope(encoder_margin=0.0)
CASES = [(5622, "friction"), (5627, "current offset"), (5623, "encoder scale"), (5601, "healthy")]


def as_machine(anchor, theta, q, rng, ambient, state):
    r = dict(q)
    base = dict(zip(("R", "K", "tc", "b", "J", "Gwh", "Gha", "Ch", "Cw", "alpha", "kb", "eta", "JL"), anchor.base))
    t = {k: theta[I[k]] for k in I}
    r.update({k: base[k] * np.exp(t[k]) for k in ("R", "K", "J", "Gwh", "Gha", "Ch", "Cw", "JL", "kb")})
    r.update(tc=base["tc"] * np.exp(t["friction"]), b=base["b"] * np.exp(t["friction"] + t["viscous"]), oi=t["oi"], gi=t["gi"], gw=t["gw"],
             bT=t["bT"], env=t["env"], load=max(t["load"], 0), kappa=t["kappa"], gV=0.0)
    m = Machine(r, rng, ambient=ambient)
    m.state[:] = state
    return m


def case(args):
    seed, scenario, reps = args
    experiments = menu(())
    number = list(study.SCENARIOS).index(scenario)
    q, anchor, _ = study.commissioned(seed, CFG)
    machine, truth = study.episode(q, scenario, seed, number)
    data, context, belief = Q.passive_phase(machine, anchor, CFG)
    st = Q.State(anchor, CFG, experiments, context, belief, data, None, {**Q.SETTINGS, "reserve": 3.0})
    times = st.allowed * 3.0
    found = sorted(((p.worst(times)[0], k, p) for k, p in enumerate(Q.Witness().pairs(st))), key=lambda v: v[:2])
    p = found[0][2]
    _, z = Q.Witness.refine(st, p, times)
    a, b = belief.mean[p.a] + z[:N], belief.mean[p.b] + z[N:]
    llr, raw = [[], []], [[], []]
    s_model = 0.0
    for rep in range(reps):
        for side, theta in enumerate((a, b)):
            m = as_machine(anchor, theta, q, np.random.default_rng([seed, 11, number, rep, side]), machine.ambient, machine.state)
            m.state[2:4] = machine.state[2:4] + truth["bT"] - theta[I["bT"]]
            c, total = dict(context), 0.0
            c["Th"] = float(m.state[3] + theta[I["bT"]])
            d = F.Data(anchor.base, CFG)
            for e, ok in zip(experiments, st.allowed):
                if ok:
                    F.run(m, e, c, d)
            res = []
            for s, x in d.items:
                ya, _, A = s.linear(anchor.base, a)
                yb = s.predict(anchor.base, b)[0]
                W = np.linalg.inv(noise_covariance(s, A, CFG))
                total += .5 * ((x - yb) @ W @ (x - yb) - (x - ya) @ W @ (x - ya))
                if rep == 0 and side == 0:
                    s_model += float((ya - yb) @ W @ (ya - yb))
                res.append(np.array([(x - ya) @ W @ (ya - yb)]))  # the coordinate on which the old test decides
            llr[side].append(total), raw[side].append(np.concatenate(res))
    la, lb = map(np.array, llr)
    half = [np.array(r) for r in raw]
    # best linear combination of the per-experiment coordinates, learned on one half and scored on the other
    n = reps // 2
    mu = half[0][:n].mean(0) - half[1][:n].mean(0)
    C = (np.cov(half[0][:n].T) + np.cov(half[1][:n].T)) / 2
    w = np.linalg.solve(C + 1e-6 * np.trace(C) / len(C) * np.eye(len(C)), mu)
    cut = w @ (half[0][:n].mean(0) + half[1][:n].mean(0)) / 2
    held = ((half[0][n:] @ w <= cut).sum() + (half[1][n:] @ w > cut).sum()) / (2 * (reps - n))
    d_real = (la.mean() - lb.mean()) / np.sqrt((la.var() + lb.var()) / 2)
    return dict(seed=seed, scenario=scenario, reps=reps, pair=["+".join(F.LABELS[belief.index[k]]) or "healthy" for k in (p.a, p.b)],
                stated_bound=float(norm.cdf(-np.sqrt(s_model) / 2)), old_test_error=float(((la < 0).sum() + (lb >= 0).sum()) / (2 * reps)),
                llr_mean=[float(la.mean()), float(lb.mean())], llr_sd=[float(la.std()), float(lb.std())], llr_sd_assumed=float(np.sqrt(s_model)),
                llr_gap_assumed=s_model, noise_ratio=float(((la.var() + lb.var()) / 2) / s_model), gap_ratio=float((la.mean() - lb.mean()) / s_model),
                corrected_bound_same_statistic=float(norm.cdf(-d_real / 2)), learned_test_error=float(held))


if __name__ == "__main__":
    with Pool(4) as pool:
        rows = pool.map(case, [(s, c, 400) for s, c in CASES], chunksize=1)
    (ROOT / "results/bound_discrepancy.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
