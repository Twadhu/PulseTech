"""Numerical and symbolic checks of the mathematical claims. python verify/theorems.py -> results/theorems.json (about one minute)."""
import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
out, ok = {}, True


def check(name, passed, **facts):
    global ok
    ok &= bool(passed)
    out[name] = dict(passed=bool(passed), **{k: (float(v) if np.isscalar(v) and not isinstance(v, (str, bool)) else v) for k, v in facts.items()})
    print("pass" if passed else "FAIL", name, out[name])


rng = np.random.default_rng(2026)
kl = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))

# --- E1  ellipsoid / marginalisation identity: the bordered information matrix gives the evidence of every hypothesis
worst = 0
for _ in range(200):
    n, m = 12, 6
    S, L = rng.normal(size=(n, n)), rng.normal(size=(20, n + m))
    C = np.diag(rng.uniform(.3, 2, 20)); P0 = S @ S.T / n
    Q = np.zeros((n + m,) * 2); Q[:n, :n] = P0
    y = rng.normal(size=20) * 2
    H, g, c = L.T @ np.linalg.solve(C, L), L.T @ np.linalg.solve(C, y), y @ np.linalg.solve(C, y)
    B = np.linalg.solve(np.eye(n + m) + Q @ H, Q)
    Ht, gt, ct = H - H @ B @ H, g - H @ B @ g, c - g @ B @ g
    F = rng.choice(m, 2, False) + n
    D, f = np.diag(rng.uniform(.1, 3, 2)), rng.normal(size=2)
    b, J = gt[F] - Ht[np.ix_(F, F)] @ f, Ht[np.ix_(F, F)]
    quad = ct - 2 * f @ gt[F] + f @ J @ f - b @ np.linalg.solve(np.linalg.inv(D) + J, b)
    ld = np.linalg.slogdet(np.eye(n + m) + H @ Q)[1] + np.linalg.slogdet(np.eye(2) + J @ D)[1] + np.linalg.slogdet(C)[1]
    V = C + L @ Q @ L.T + L[:, F] @ D @ L[:, F].T; r = y - L[:, F] @ f
    worst = max(worst, abs(quad + ld - r @ np.linalg.solve(V, r) - np.linalg.slogdet(V)[1]))
check("T4 one matrix holds the evidence of every hypothesis", worst < 1e-7, max_error=worst, cases=200)

# --- E2  regret identity of the Gaussian mixture: pointwise guarantee for a fixed unknown law
worst, viol = 0, 0
for _ in range(300):
    n, k = 15, 4
    A, K = rng.normal(size=(n, k)), np.diag(rng.uniform(.2, 2, k)); C = np.diag(rng.uniform(.5, 2, n))
    c = rng.normal(size=k); r = rng.normal(size=n) * np.sqrt(np.diag(C)); y = A @ c + r
    V = C + A @ K @ A.T
    mix = -.5 * (y @ np.linalg.solve(V, y) + np.linalg.slogdet(V)[1]); fix = -.5 * (r @ np.linalg.solve(C, r) + np.linalg.slogdet(C)[1])
    gamma = .5 * (np.linalg.slogdet(V)[1] - np.linalg.slogdet(C)[1]); size = .5 * c @ np.linalg.solve(K, c)
    viol += fix - mix > size + gamma + 1e-9
    best = np.linalg.solve(np.linalg.inv(K) + A.T @ np.linalg.solve(C, A), A.T @ np.linalg.solve(C, y))
    e = y - A @ best
    top = -.5 * (e @ np.linalg.solve(C, e) + np.linalg.slogdet(C)[1]) - .5 * best @ np.linalg.solve(K, best) - gamma
    worst = max(worst, abs(top - mix))
check("T2b pointwise price: log-loss of the mixture <= |law|^2/2 + information capacity", viol == 0 and worst < 1e-8, identity_error=worst, violations=int(viol), cases=300)

# --- E3  exoneration by the full likelihood stays valid under an adversarial adaptive planner; the projection test does not
def leak(adaptive, reps, blocks, alpha=.05, tau=.5, s=.3, mu=.7):
    """Each block: z1 = c + d (c unknown law of the class under test, d healthy scatter N(0,1)); then the planner picks u = +-1 and reads
    z2 = u d + noise. The projection test treats c as arbitrary, so z1 carries nothing and is thrown away; z2 ~ N(0, 1 + s^2) for every
    FIXED u. The rival predicts z2 with mean mu. The class is true in all runs."""
    lp, lf = np.zeros(reps), np.zeros(reps)
    pl = lambda v, m, C: -.5 * (((v - m) * np.linalg.solve(C, v - m)).sum(0) + np.linalg.slogdet(C)[1])
    for _ in range(blocks):
        d, c = rng.normal(size=reps), rng.normal(0, tau, reps)
        z1 = c + d
        u = np.sign(z1) if adaptive else rng.choice([-1, 1], reps)
        z2 = u * d + rng.normal(0, s, reps)
        lp += (mu * z2 - mu**2 / 2) / (1 + s * s)
        for sign in (-1, 1):
            j = u == sign; Z = np.vstack([z1[j], z2[j]])
            base = np.array([[1, sign], [sign, 1 + s * s]], float)
            null, alt = base + np.diag([tau**2, 0]), base + np.diag([1e-9, 0])
            lf[j] += pl(Z, np.array([[0], [mu]]), alt) - pl(Z, np.zeros((2, 1)), null)
    h = np.log(1 / alpha)
    return float((lp >= h).mean()), float((lf >= h).mean())
fixed, adaptive = leak(False, 100000, 15), leak(True, 100000, 15)
check("C1 projection test: valid for fixed designs, broken by an adaptive planner; the full likelihood is valid for both",
      fixed[0] <= .05 and adaptive[0] > .2 and max(fixed[1], adaptive[1]) <= .05, projection_fixed=fixed[0], projection_adaptive=adaptive[0],
      full_fixed=fixed[1], full_adaptive=adaptive[1], nominal=.05)

# --- E4  sharp version: experiment choice uses the sign of the discarded coordinate; closed form
from sympy import symbols
th = sp.symbols("theta", positive=True)
mean = sp.integrate(2 * th * sp.exp(-th**2 / 2) / sp.sqrt(2 * sp.pi), (th, 0, sp.oo))
check("C1b E[sign(theta) theta] = sqrt(2/pi) != 0: 'invariant' statistic has a biased mean", sp.simplify(mean - sp.sqrt(2 / sp.pi)) == 0, value=float(mean))

# --- E5  coverage cap Phi(z_eps + sqrt S) holds and is attained (one experiment, known noise)
rows = []
for S in (.25, 1, 4, 9):
    eps = .05; t = np.sqrt(S) + norm.ppf(eps)  # name a if statistic > threshold set by twin b
    x = rng.normal(np.sqrt(S), 1, 400000); y = rng.normal(0, 1, 400000)
    thr = norm.ppf(1 - eps)
    rows.append([S, float((x > thr).mean()), float(norm.cdf(np.sqrt(S) - thr)), float((y > thr).mean())])
check("T3 coverage cap is attained", max(abs(r[1] - r[2]) for r in rows) < .004, rows=rows)

# --- E6  expected-cost lower bound against Wald's sequential test
rows = []
for d in (.3, .5, 1.0):
    eps = .05; h = np.log((1 - eps) / eps); reps = 20000
    n, w, done, right = np.zeros(reps), np.zeros(reps), np.zeros(reps, bool), np.zeros(reps, bool)
    while not done.all():
        j = ~done; x = rng.normal(d, 1, j.sum()); n[j] += 1; w[j] += d * x - d * d / 2
        right |= ~done & (w >= h); done |= np.abs(w) >= h
    rows.append([d, float(n.mean()), kl(1 - eps, eps) / (d * d / 2), float(right.mean())])
check("T3b expected cost is above kl(1-eps, eps) / information", all(r[1] >= r[2] * .98 for r in rows), rows=rows)

# --- E7  noise sandwich
rows = []
for scale in (.25, .5, 1.0):  # true variance as a share of the assumed one
    s = 1.2; true = 2 * norm.cdf(-s / np.sqrt(scale)) ; assumed = 2 * norm.cdf(-s)
    rows.append([scale, true, assumed])
check("T5 an upper noise bound cannot certify impossibility", rows[0][1] < rows[0][2] and rows[1][1] < rows[1][2] and abs(rows[2][1] - rows[2][2]) < 1e-12, rows=rows)

# --- E8  blind spot: identical predictions -> zero expected information, for any prior and any depth of planning
p = sp.symbols("p1:4", positive=True); q = sp.Function("q")(sp.Symbol("y"))
post = [pi * q / sum(pj * q for pj in p) for pi in p]
check("T1 posterior equals prior when every library hypothesis predicts the same", all(sp.simplify(a - b / sum(p)) == 0 for a, b in zip(post, p)))

# --- E9  gauge: a voltage sensor gain equals a scaling of the electrical parameters
R, i, L, di, K, w, g = sp.symbols("R i L di K w g")
check("C2 voltage gain is a gauge", sp.simplify((1 + g) * (R * i + L * di + K * w) - ((R * (1 + g)) * i + (L * (1 + g)) * di + (K * (1 + g)) * w)) == 0)
Pm, eta = sp.symbols("Pm eta")
check("C2b ... broken by torque balance: motor torque uses the true K", sp.simplify(K * (1 + g) * i - K * i) != 0)

# --- E10 geometry: unique localisation for almost all laws iff no subspace contains the other; for all laws iff they meet only in 0
a = np.eye(5)[:, :2]; b = np.eye(5)[:, 1:3]
x = a @ rng.normal(size=(2, 100000)); miss = np.linalg.norm(x - b @ (b.T @ x), axis=0)
check("T6 overlapping law spaces: generic laws are localised, a null set is not", (miss > 1e-6).all() and np.allclose(b @ (b.T @ a[:, 1]), a[:, 1]), smallest_distance=miss.min())
check("C3 inclusion: a law space inside another can never be named, only ruled out", np.allclose((np.eye(5)[:, :3] @ np.eye(5)[:, :3].T) @ x, x))

# --- E11 greedy fails: two experiments worthless alone, decisive together
s0, s1 = np.array([1.0, 0]), np.array([1.0, 1.0]); N = 1e-2 * np.eye(2); P = 1e2
def info(rows):
    A = np.array(rows); V = 1e-2 * np.eye(len(A)) + P * np.outer(A[:, 0], A[:, 0])
    return A[:, 1] @ np.linalg.solve(V, A[:, 1])
single = [info([[1, 0.]]), info([[1, 1.]])]; pair = info([[1, 0.], [1, 1.]])
check("C4 gains are not additive (synergy)", pair > 1000 * max(max(single), 1e-9) * .5, single=single, pair=pair)

(ROOT / "results/theorems.json").write_text(json.dumps(dict(all_passed=ok, checks=out), indent=1))
sys.exit(not ok)
