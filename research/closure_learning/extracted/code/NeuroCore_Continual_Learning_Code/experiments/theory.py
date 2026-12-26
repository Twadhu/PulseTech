"""Check every analytic claim numerically, including where it stops holding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import *

from closure import theory as T


def scalar_and_noise(rng):
    """The scalar law, its denominator with noise, and what correlated noise does to it."""
    rows = []
    n = 60
    for qn, qf, r, rho in ((1, 1, 0, 0), (1, 4, 0, 0), (1, 1, 2, 0), (1, 1, 2, 0.95)):
        one = np.ones((n, 1))
        C = (rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))) if rho else np.eye(n)
        R = r * C + 1e-9 * np.eye(n)
        exact = T.absorption_operator(one, qn * np.eye(1), one, qf * np.eye(1), R)[0, 0]
        S = (qn + qf) * np.ones((n, n)) + R
        gain = qn * np.linalg.solve(S, one)[:, 0]
        y = 1.0 + np.linalg.cholesky(R) @ rng.normal(size=(n, 20000))
        white = qn * np.linalg.solve((qn + qf) * np.ones((n, n)) + (r + 1e-9) * np.eye(n), one)[:, 0]
        rows.append({"q_n": qn, "q_f": qf, "r": r, "noise_correlation": rho, "simple_law": qn / (qn + qf),
                     "exact": exact, "monte_carlo": float((gain @ y).mean()), "estimate_sd": float((gain @ y).std()),
                     "sd_if_correlation_ignored": float((white @ y).std())})
    return rows


def matrix_operator(rng):
    Jh, Jf = rng.normal(size=(12, 3)), rng.normal(size=(12, 2))
    Jf[:, 0] = Jh[:, 0] + 0.1 * rng.normal(size=12)  # nearly the same signature
    Sh, Sf, R = np.diag([1.0, 0.5, 2.0]), np.diag([1.0, 1.0]), 0.05 * np.eye(12)
    A = T.absorption_operator(Jh, Sh, Jf, Sf, R)
    theta = rng.normal(size=(3, 200000)) * np.sqrt(np.diag(Sh))[:, None]
    f = rng.normal(size=(2, 200000))
    y = Jh @ theta + Jf @ f + np.sqrt(0.05) * rng.normal(size=(12, 200000))
    est = Sh @ Jh.T @ np.linalg.solve(Jh @ Sh @ Jh.T + Jf @ Sf @ Jf.T + R, y)
    fit = np.linalg.lstsq(np.vstack([f, theta]).T, est.T, rcond=None)[0][:2].T
    return {"operator": A.tolist(), "monte_carlo": fit.tolist(), "max_difference": float(np.abs(A - fit).max()),
            "overlap_angles_deg": T.overlap_angles(Jh, Jf).tolist()}


def safe_directions(rng):
    """Persistent fault f constant in time against a context map: contrasts are safe, the level is not."""
    phi = np.array([0, 1, 0, 2, 0, 1.0])
    Jh = np.stack([np.ones(6), phi], 1)
    Jf = np.ones((6, 1))
    basis = T.safe_functionals(Jh, Jf)
    stay = T.safe_functionals(np.stack([np.ones(6), np.array([0, 1, 1, 1, 1, 1.0])], 1),
                              np.stack([np.ones(6), np.array([0, 1, 1, 1, 1, 1.0])], 1))
    return {"safe_basis_level_slope": basis.tolist(), "dimension_when_fault_moves_with_context": len(stay)}


def conservation(rng):
    """Same signature: adaptation error + assimilation >= 1, for linear and nonlinear learners."""
    n, u = 40, 1.0
    out = {"linear": [], "separated": []}
    for eta in np.linspace(0, 1, 6):
        out["linear"].append({"adaptation_error": 1 - eta, "assimilation": eta})
    learners = {"mean": lambda y: y.mean(0), "half": lambda y: 0.5 * y.mean(0),
                "threshold": lambda y: np.where(y.mean(0) < 0.5, y.mean(0), 0.0),
                "median_gate": lambda y: np.where(np.median(y, 0) < 1.05, np.median(y, 0), 0.0)}
    for gap in (0.0, 0.05, 0.1, 0.2, 0.4):
        # The fault leaves a small extra mark ``gap`` on every second sample.
        Jh, Jf = np.ones((n, 1)), np.ones((n, 1))
        Jf[::2, 0] += gap
        R = 0.25 * np.eye(n)
        floor = T.confusion_floor(Jh, np.array([u]), Jf, np.array([u]), R)
        noise = 0.5 * rng.normal(size=(n, 40000))
        yh, yf = Jh * u + noise, Jf * u + noise[:, ::-1]
        row = {"gap": gap, "floor": float(floor)}
        # The optimal test between the two worlds attains the floor.
        d = (Jf - Jh)[:, 0]
        if gap:
            cut = d @ (Jh[:, 0] + Jf[:, 0]) / 2
            learners["best_test"] = lambda y, d=d, cut=cut: np.where(d @ y < cut, 1.0, 0.0)
        for name, g in learners.items():
            error = np.minimum(np.abs(g(yh) - u) / u, 1).mean()
            took = np.minimum(np.abs(g(yf)) / u, 1).mean()
            row[name] = float(error + took)
        out["separated"].append(row)
    return out


def timescales():
    """A learner cannot separate by speed what overlaps in speed."""
    omega = np.logspace(-4, 0, 200)
    walk = lambda q: q / (2 - 2 * np.cos(omega))  # noqa: E731
    rows = {}
    for ratio in (0.01, 1.0, 100.0):
        share = T.spectral_share(walk(1e-4 * ratio), walk(1e-4), 0.05)
        rows[f"q_ratio_{ratio:g}"] = {"slow_limit": float(share[0]), "predicted": ratio / (1 + ratio),
                                      "fast_limit": float(share[-1])}
    return rows


FEATURE = {"base": [-0.1, -0.19, 0, 0, 0], "cold": [-1.0, 0.8, 0, 0, -0.1], "enclosed": [0.5, 0.05, -0.8, 0, 0.6],
           "heavy": [0.2, -0.16, 0, -0.1, 0.4], "fan": [-0.4, -0.04, 1, 0, -0.3], "hot": [0.6, 0.16, 0, 0, 0]}
TOURS = {
    "closed tour": "base cold base enclosed base heavy base cold fan hot base cold enclosed base",
    "stay, one return": "base cold cold cold cold cold cold cold base cold base cold base cold",
    "stay, before return": "base cold cold cold cold cold cold cold",
    "never return": "cold enclosed heavy fan hot",
}


def certificates(rng):
    """Session-level reduced model with the frozen design constants: predicted assimilation."""
    design = 0.55
    out = {}
    for name, names in TOURS.items():
        phi = np.array([FEATURE[c] for c in names.split()], float)
        prior = 0.35**2 * np.eye(5)
        row = {}
        for label, start, walk in (("closure", (0.2 * design) ** 2, (0.001 * design) ** 2 * 1200),
                                   ("regression_without_fault_state", 1e-8, 1e-10)):
            G, sd = T.session_gains(phi, prior, walk, start, 0.02**2)
            bound = T.monotone_certificate(G)
            n = len(phi)
            ramp = np.linspace(0, 1, n)
            draws = np.sort(rng.random((4000, n)), 1)
            step = np.triu(np.ones((n, n)))
            attained = np.abs(G @ step.T).max(1)
            row[label] = {"ramp_assimilation_rms": float(np.sqrt(np.mean((G @ ramp) ** 2))),
                          "worst_monotone_rms": float(np.sqrt(np.mean(bound**2))),
                          "bound_violations": int((np.abs(draws @ G.T) > bound + 1e-12).sum()),
                          "bound_attained_by_step": bool(np.allclose(attained, bound)),
                          "stated_sd_last": float(sd[-1])}
        out[name] = row
    # Bracketing: healthy contrast from A1 B A2 cancels linear drift, and is off by at most half the closure error.
    f = np.sort(rng.random((100000, 3)), 1)
    contamination = f[:, 1] - (f[:, 0] + f[:, 2]) / 2
    out["bracketing"] = {"max_ratio_to_closure_error": float((np.abs(contamination) / (f[:, 2] - f[:, 0])).max()),
                         "claimed": 0.5}
    return out


def predictions():
    """Assimilation predicted for the lifetime studies before looking at any filter output.

    Inputs: approximate context features, the frozen prior and drift settings, and a 0.02
    session noise. The fault profile is averaged per session.
    """
    design, n = 0.55, 14
    G = {}
    for name in ("closed tour", "stay, one return"):
        phi = np.array([FEATURE[c] for c in TOURS[name].split()], float)
        G[name] = lambda k, phi=phi: T.session_gains(phi[:k], 0.35**2 * np.eye(5), (0.001 * design) ** 2 * 1200,
                                                     (0.2 * design) ** 2, 0.02**2)[0]
    grid = (np.arange(n)[:, None] + (np.arange(20) + 0.5) / 20)
    ramp = lambda a, w: np.clip((grid - a) / w, 0, 1).mean(1)  # noqa: E731
    step = (np.arange(n) >= 1).astype(float)
    book = {"B_friction": ("closed tour", ramp(0.5, 13)), "F_step_on_arrival": ("closed tour", step),
            "F_fast_wear_on_arrival": ("closed tour", ramp(1, 1)), "F_stay_fault": ("stay, one return", step)}
    out = {}
    for name, (where, f) in book.items():
        rms = [float(np.sqrt(np.mean((G[where](k) @ f[:k]) ** 2)) / max(f[k - 1], 1e-9)) if f[k - 1] > 0.05 else None
               for k in range(1, n + 1)]
        out[name] = {"final": rms[-1], "peak": max(x for x in rms if x is not None)}
    return out


def nonlinearity():
    """Where the linear absorption prediction fails for the friction coordinate exp(q)."""
    rows = []
    for size in (0.05, 0.2, 0.5, 1.0, 1.5):
        eta = 0.5
        # MAP split of an exactly observed exp(theta + f): log-coordinates keep the law exact,
        # while a learner linearised in raw torque splits exp(size) - 1 instead.
        rows.append({"true_log_fault": size, "log_coordinates": eta * size, "raw_linearised": eta * float(np.expm1(size)),
                     "relative_error": float(np.expm1(size) / size - 1)})
    return rows


def retention_and_recovery(rng):
    """Monotone variance, bounded drift, 1/n convergence and order independence."""
    phi = np.array([FEATURE[c] for c in (TOURS["closed tour"] + " " + TOURS["closed tour"]).split()], float)
    prior, start, walk, noise = 0.35**2 * np.eye(5), 0.11**2, (0.001 * 0.55) ** 2 * 1200, 0.02**2
    target = np.array([FEATURE["cold"]], float)
    sd = [float(T.session_gains(phi[:k], prior, walk, start, noise, target)[1][0]) for k in range(1, len(phi) + 1)]
    # Bounded drift: E[(m_t - m_s)^2] = V_s - V_t.
    n, runs, s = len(phi), 40000, 6
    w = 0.35 * rng.normal(size=(runs, 5))
    f = np.sqrt(start) * rng.normal(size=(runs, 1)) + np.sqrt(walk) * np.cumsum(rng.normal(size=(runs, n)), 1)
    y = w @ phi.T + f + np.sqrt(noise) * rng.normal(size=(runs, n))
    Gs, Vs = T.session_gains(phi[:s], prior, walk, start, noise, target)
    Gt, Vt = T.session_gains(phi, prior, walk, start, noise, target)
    move = float(np.mean(((y @ Gt.T) - (y[:, :s] @ Gs.T)) ** 2))
    conv = []
    for visits in (1, 2, 4, 8, 16, 32):
        ab = np.array([FEATURE["base"], FEATURE["cold"]] * visits, float)
        contrast = (ab[1] - ab[0])[None]
        v = T.session_gains(ab, prior, walk, start, noise, contrast)[1][0]
        conv.append({"visits": visits, "sd": float(v), "bound": float(np.sqrt((walk + 2 * noise) / visits))})
    # A provisional mistake: fault begins on first visit to a new context, later the machine returns.
    names = "base base cold cold cold base cold".split()
    P = np.array([FEATURE[c] for c in names], float)
    fault = np.array([0, 0, 1, 1, 1, 1, 1.0])
    took = [float((T.session_gains(P[:k], prior, walk, start, noise, target)[0] @ fault[:k])[0]) for k in range(1, 8)]
    return {"sd_of_cold_knowledge": sd, "never_increases": bool(np.all(np.diff(sd) <= 1e-12)),
            "drift_msq": move, "drift_predicted": float(Vs[0] ** 2 - Vt[0] ** 2), "convergence": conv,
            "bound_holds": all(c["sd"] <= c["bound"] for c in conv),
            "provisional_mistake": {"sessions": names, "share_of_fault_learned_as_healthy": took}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "results/theory.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    out = {"scalar": scalar_and_noise(rng), "matrix": matrix_operator(rng), "safe_directions": safe_directions(rng),
           "conservation": conservation(rng), "timescales": timescales(), "certificates": certificates(rng),
           "predictions": predictions(),
           "nonlinearity": nonlinearity(), "retention": retention_and_recovery(rng)}
    Path(args.output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
