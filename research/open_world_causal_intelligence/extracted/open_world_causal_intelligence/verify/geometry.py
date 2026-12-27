"""Which component can be told from which, on the real menu, and is the e-value valid for the motor under a hostile planner?

Localisation. After healthy scatter is integrated out, the data of the whole menu hold the information matrix H. For the
law space of component c (all its laws and known causes, in units of a material change) and of a rival r,
    D(c | r) = H_cc - H_cr (H_rr + I)^-1 H_rc
is the squared distance of a law of c from everything r can imitate. Its smallest eigenvalue belongs to the hardest law of c, the
share of random material laws with D/2 >= log 20 tells how often a law is told apart.

python verify/geometry.py -> results/geometry.json (about two minutes, one core)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from openw import faults, policy as Q, worlds_study
from openw.evidence import Data, Engine, evidence, lse, marginalise
from openw.laws import COMPONENTS, DIM, FI, HOME, LAW
from openw.physics import VARIANTS, covariance, variants
from seek.infer import CAUSE, MODES
from seek.model import I

CFG = json.loads((ROOT / "configs/noise.json").read_text())
rng = np.random.default_rng(5)
SPACE = {c: ([(FI[k], LAW[k][1]) for k in LAW if LAW[k][0] == c] + sorted({(I[MODES[m][0]], abs(MODES[m][1])) for m in MODES if HOME.get(CAUSE[m]) == c}))
         for c in COMPONENTS}
SPACE = {c: v for c, v in SPACE.items() if v}


def full_menu(seed):
    q, anchor, _, _ = worlds_study.commissioned(seed, CFG)
    e = Engine(anchor, CFG)
    m, _ = faults.episode(q, faults.KNOWN[0], seed, 0)
    d, c = Q.begin(m, anchor, CFG)
    for x in Q.menu():
        Q.record(m, x, c, d, anchor.base)
    return e, d


def separation(e, d):
    H, g, c, _ = d.normal(e.mean, variant=0)
    Ht = marginalise(H, g, c, e.mean, e.mean, e.P0).H
    share, hard = {}, {}
    for a, A in SPACE.items():
        ia, sa = np.array([i for i, _ in A]), np.array([s for _, s in A])
        for b, B in SPACE.items():
            if a == b:
                continue
            ib, sb = np.array([i for i, _ in B]), np.array([s for _, s in B])
            Haa, Hbb = Ht[np.ix_(ia, ia)] * np.outer(sa, sa), Ht[np.ix_(ib, ib)] * np.outer(sb, sb)
            Hab = Ht[np.ix_(ia, ib)] * np.outer(sa, sb)
            D = Haa - Hab @ np.linalg.solve(Hbb + np.eye(len(ib)) / 9, Hab.T)
            u = rng.normal(size=(4000, len(ia))); u /= np.linalg.norm(u, axis=1)[:, None]
            share.setdefault(a, {})[b] = float((.5 * np.einsum("ij,jk,ik->i", u, D, u) >= np.log(20)).mean())
            hard.setdefault(a, {})[b] = float(np.linalg.eigvalsh(D)[0])
    return share, hard


full, hardest, passive = [], [], []
for seed in (131, 132, 133, 134):
    e, d = full_menu(seed)
    s, h = separation(e, d)
    full.append(s); hardest.append(h)
    d.items = d.items[:1]
    passive.append(separation(e, d)[0])
mean = lambda t: {a: {b: round(float(np.mean([m[a][b] for m in t])), 3) for b in t[0][a]} for a in t[0]}

# --- e-value of the true class with a planner that wants to exclude it (linear-Gaussian version of motor 131)
e, d = full_menu(131)
parts = []
for s, _ in d.items:
    _, S, A = s.linear(e.anchor.base, e.mean)
    Cs = variants(s, S, covariance(s, A, CFG), CFG)
    parts.append([(S, C, np.linalg.solve(C, S), np.linalg.slogdet(C)[1]) for C in Cs])
L = np.linalg.cholesky(e.P0 + 1e-14 * np.eye(DIM))
runs, steps, hit, fixed_hit = 500, 6, {}, {}
keys = {}
for j, h in enumerate(e.labels):
    keys.setdefault(h.key, []).append(j)
lp = np.array([h.logprior for h in e.labels])
true_classes = [("friction", ("", "friction")), ("voltage sensor", ("", "voltage sensor")), ("healthy", ("", None))]
for name, key in true_classes:
    js = np.array(keys[(frozenset(), key[1])]); others = np.setdiff1d(np.arange(len(lp)), js)
    pj, po = lp[js] - lse(lp[js]), lp[others] - lse(lp[others])
    count = {"hostile": 0, "random": 0}
    for mode in count:
        for _ in range(runs // 2):
            h = e.labels[rng.choice(js, p=np.exp(pj))]
            x = L @ rng.normal(size=DIM)
            for k, mu, v in zip(h.index, h.mean, h.var):
                x[k] += mu + np.sqrt(v) * rng.normal()
            v0 = VARIANTS.index(h.variant)
            Hs, gs, cs = np.zeros((len(VARIANTS), DIM, DIM)), np.zeros((len(VARIANTS), DIM)), np.zeros(len(VARIANTS))
            left, top, u = list(range(1, len(parts))), -np.inf, 0
            for t in range(steps + 1):
                S, C, _, _ = parts[u][v0]
                y = S @ x + np.linalg.cholesky(C) @ rng.normal(size=len(C))
                for v, (S, C, CS, ld) in enumerate(parts[u]):
                    Hs[v] += S.T @ CS; gs[v] += CS.T @ y; cs[v] += y @ np.linalg.solve(C, y) + ld
                marg = [marginalise(Hs[v], gs[v], cs[v], np.zeros(DIM), np.zeros(DIM), e.P0) for v in range(len(VARIANTS))]
                ev = evidence(marg, e.labels)
                top = max(top, lse(ev[others] + po) - lse(ev[js] + pj))
                if mode == "random":
                    u = left.pop(rng.integers(len(left)))
                else:  # the experiment on which the best false explanation and the best true one differ most right now
                    a, b = others[np.argmax(ev[others] + po)], js[np.argmax(ev[js] + pj)]
                    est = []
                    for j in (a, b):
                        q = e.P0.copy(); mu = np.zeros(DIM); lab = e.labels[j]
                        q[lab.index, lab.index] += lab.var; mu[lab.index] += lab.mean
                        vv = VARIANTS.index(lab.variant)
                        est.append(mu + np.linalg.solve(np.eye(DIM) + q @ Hs[vv], q @ (gs[vv] - Hs[vv] @ mu)))
                    gap = [(est[0] - est[1]) @ (parts[w][0][0].T @ parts[w][0][2]) @ (est[0] - est[1]) for w in left]
                    u = left.pop(int(np.argmax(gap)))
            count[mode] += top >= np.log(20)
    hit[name] = {k: v / (runs // 2) for k, v in count.items()}
    print(name, hit[name], flush=True)
out = dict(share_of_random_material_laws_separated=mean(full), same_with_the_passive_record_only=mean(passive), hardest_law=mean(hardest), exclusion_of_the_true_class=dict(runs=runs // 2, steps=steps, level=.05, rate=hit))
(ROOT / "results/geometry.json").write_text(json.dumps(out, indent=1))
for k in ("share_of_random_material_laws_separated", "same_with_the_passive_record_only"):
    for a, r in out[k].items():
        print(f"{a:16s}", r)
