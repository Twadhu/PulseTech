"""How much spring-fault information does each formulation of P8.2/P8.3 keep?

Three questions, all noise-model based and evaluated at the true parameters:

1. Is the published rank 2/3 result a property of the simulated plant, or only of
   the scalar abstraction ``k(c, d) = k0 + kc c + kd d`` it was derived from?
2. What is the Cramer-Rao bound on the spring fault from whole trajectories?
3. How much of that survives the one-step velocity-difference regression?
"""

from __future__ import annotations

import numpy as np

from ..industrial.p8_2_information import DT, PARAMETERS

POSITION_STD, VELOCITY_STD = 0.008, 0.015
REFERENCE_STD = (0.012, 0.025)
NAMES = ("fault", "load", "mass", "damping", "gain", "bias_x", "bias_v", "x0", "v0")


def simulate(entity, actions, theta, onset, load=1.55, x0=0.2, v0=0.0):
    """Noise-free P7/P8 plant. ``theta`` is a perturbation in the order of NAMES."""
    mass0, spring0, damping0, gain0, delay = PARAMETERS[entity]
    fault, dload, dm, dc, dg, bx, bv, dx, dv = theta
    load = load + dload
    mass = mass0 * np.exp(dm) + 0.32 * load
    damping = damping0 * np.exp(dc) * (1 + 0.1 * load)
    gain = gain0 * np.exp(dg) / (1 + 0.22 * load)
    x, v = x0 + dx, v0 + dv
    out = np.empty((len(actions), 2))
    for t in range(len(actions)):
        drive, brake = actions[t - delay] if t >= delay else (0.0, 0.0)
        spring = spring0 * (1 + 0.16 * load) * np.exp(fault if t >= onset else 0.0)
        acc = (-spring * x - 0.22 * x**3 - damping * v
               - 0.18 * max(0.0, brake) * v + gain * drive) / mass
        v += DT * acc
        x += DT * v
        out[t] = x + (bx if t >= onset else 0.0), v + (bv if t >= onset else 0.0)
    return out


def drive_sequence(rng, steps, load=1.55):
    drive, actions = 0.0, np.zeros((steps, 2))
    for t in range(steps):
        drive = 0.82 * drive + 0.18 * rng.uniform(-1, 1) + 0.12 * np.sin(t * 0.071 + load)
        actions[t] = drive, 0.5 + 0.45 * np.sin(t * 0.037 + 2 * load)
    return actions


def trajectory_jacobian(entity, actions, onset, fault=0.0):
    base = np.zeros(len(NAMES))
    base[0] = fault
    columns = []
    for j in range(len(NAMES)):
        step = np.zeros(len(NAMES))
        step[j] = 1e-5
        columns.append((simulate(entity, actions, base + step, onset)
                        - simulate(entity, actions, base - step, onset)) / 2e-5)
    return np.stack(columns, axis=-1)  # (time, channel, parameter)


def projected_information(jacobian, target, nuisance, prior=None):
    """Schur complement of the target after eliminating nuisance columns."""
    a = jacobian[:, [target]]
    n = jacobian[:, nuisance]
    gram = n.T @ n + (np.diag(prior) if prior is not None else 0)
    cross = n.T @ a
    return float((a.T @ a - cross.T @ np.linalg.pinv(gram, rcond=1e-12) @ cross)[0, 0])


def rank_report(jacobian):
    scaled = jacobian / np.linalg.norm(jacobian, axis=0)
    s = np.linalg.svd(scaled, compute_uv=False)
    return {"rank": int((s > 1e-7 * s[0]).sum()), "columns": jacobian.shape[1],
            "scaled_condition_number": float(s[0] / s[-1])}


def one_step_information(entity, actions, onset, window, load=1.55):
    """Information kept by regressing velocity differences of the *reference* stream.

    This is the P8.2-D / P8.3 physical residual. Nuisances are known exactly here,
    so the number is an upper bound on what the published mechanism could use.
    """
    mass0, spring0, *_ = PARAMETERS[entity]
    states = simulate(entity, actions, np.zeros(9), onset, load)
    x = np.r_[0.2, states[:-1, 0]]
    row = -DT * spring0 * (1 + 0.16 * load) * x / (mass0 + 0.32 * load)
    segment = row[onset:onset + window]
    # Differencing makes the noise MA(1); use its exact covariance.
    n = len(segment)
    covariance = REFERENCE_STD[1] ** 2 * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    white = float(segment @ segment / (2 * REFERENCE_STD[1] ** 2))
    return white, float(segment @ np.linalg.solve(covariance, segment))


def study(seeds=range(20), steps=128, onset=70, windows=(5, 10, 20, 40, 58)):
    whiten = 1 / np.array([POSITION_STD, VELOCITY_STD])
    loads = {"rank_observation_only": {}, "information": []}
    for entity in PARAMETERS:
        actions = drive_sequence(np.random.default_rng(0), steps)
        jac = trajectory_jacobian(entity, actions, onset=0) * whiten[None, :, None]
        flat = jac.reshape(-1, len(NAMES))
        loads["rank_observation_only"][entity] = {
            "load_fault_bias_x": rank_report(flat[:, [1, 0, 5]]),
            "all_nine": rank_report(flat),
        }
    for entity in PARAMETERS:
        for window in windows:
            full, known, white, coloured = [], [], [], []
            for seed in seeds:
                actions = drive_sequence(np.random.default_rng(seed), steps)
                jac = trajectory_jacobian(entity, actions, onset)[: onset + window]
                flat = (jac * whiten[None, :, None]).reshape(-1, len(NAMES))
                # Nuisances free, no load sensor and no reference: observations only.
                full.append(projected_information(flat, 0, [1, 2, 3, 4, 5, 6, 7, 8]))
                known.append(projected_information(flat, 0, [7, 8]))
                one, exact = one_step_information(entity, actions, onset, window)
                white.append(one)
                coloured.append(exact)
            loads["information"].append({
                "entity": entity, "samples_after_onset": window,
                "one_step_known_nuisance": float(np.median(white)),
                "one_step_with_correct_ma1_covariance": float(np.median(coloured)),
                "trajectory_known_nuisance": float(np.median(known)),
                "trajectory_unknown_nuisance_observation_only": float(np.median(full)),
                "gain_known": float(np.median(np.array(known) / np.array(white))),
                # Noncentral shift of a one-sided z-test for the benchmark fault ln(2.4).
                "z_one_step": float(np.log(2.4) * np.sqrt(np.median(white))),
                "z_trajectory_unknown_nuisance": float(np.log(2.4) * np.sqrt(np.median(full))),
            })
    return loads


if __name__ == "__main__":
    import json
    print(json.dumps(study(), indent=1))
