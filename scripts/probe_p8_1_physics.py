"""Development probe for semi-parametric Euler consistency evidence.

Channel semantics are explicit: channel 0 is position and channel 1 is velocity.
Only observations, delayed actions, health masks, and declared-normal fitting
segments are used. No simulator parameters or deviation labels are inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from machinepulse.industrial.p7_benchmark import make_synthetic_episodes
from machinepulse.industrial.p8_expanded import make_expanded_episodes

DT = 0.055


def samples(episode, start=0, stop=None):
    stop = len(episode.observations) if stop is None else min(stop, len(episode.observations))
    rows = []
    for index in range(max(2, start), stop):
        health = episode.health[index - 1] * episode.health[index]
        if np.any(health <= 0):
            continue
        previous = episode.observations[index - 1]
        current = episode.observations[index]
        x, v = previous
        drive1, brake1 = episode.actions[index - 1]
        drive2, brake2 = episode.actions[index - 2]
        features = DT * np.asarray([
            x, x**3, v, v * brake1, v * brake2, drive1, drive2, 1.0,
        ])
        dynamic_target = current[1] - v
        kinematic_target = current[0] - x
        kinematic_prediction = DT * current[1]
        rows.append((index, features, dynamic_target, kinematic_target, kinematic_prediction))
    return rows


def fit_coefficients(episodes, segmented=False):
    entities = sorted({episode.entity_id for episode in episodes})
    output = {}
    for entity in [*entities, "global"]:
        selected = episodes if entity == "global" else [episode for episode in episodes if episode.entity_id == entity]
        rows = []
        for episode in selected:
            stop = episode.adaptation_steps if segmented and episode.adaptation_steps else None
            rows.extend(samples(episode, stop=stop))
        if not rows:
            continue
        design = np.asarray([row[1] for row in rows])
        target = np.asarray([row[2] for row in rows])
        ridge = 1e-3 * np.eye(design.shape[1])
        output[entity] = np.linalg.solve(design.T @ design + ridge, design.T @ target)
    return output


def residuals(episode, coefficients):
    coefficient = coefficients.get(episode.entity_id, coefficients["global"])
    output = []
    for index, features, target, kinematic_target, kinematic_prediction in samples(episode):
        output.append({
            "entity": episode.entity_id,
            "session": episode.session_id,
            "index": index,
            "residual": np.asarray([target - features @ coefficient, kinematic_target - kinematic_prediction]),
            "deviation": bool(episode.deviation[index]),
        })
    return output


def fit_scales(rows):
    scales = {}
    for entity in sorted({row["entity"] for row in rows} | {"global"}):
        selected = rows if entity == "global" else [row for row in rows if row["entity"] == entity]
        values = np.asarray([row["residual"] for row in selected])
        scales[entity] = np.maximum(np.sqrt(np.mean(values**2, axis=0)), 1e-6)
    return scales


def add_scores(rows, scales, alpha):
    states = {}
    output = []
    for row in rows:
        session = row["session"]
        if session not in states:
            states[session] = np.zeros(2)
        scale = scales.get(row["entity"], scales["global"])
        standardized = row["residual"] / scale
        if alpha == 1.0:
            evidence = np.abs(standardized)
        else:
            states[session] = (1 - alpha) * states[session] + alpha * standardized
            evidence = np.abs(states[session])
        item = dict(row)
        item["score"] = float(np.sqrt(np.mean(evidence**2)))
        output.append(item)
    return output


def evaluate(calibration, target, scales, alpha):
    calibration_scored = add_scores(calibration, scales, alpha)
    target_scored = add_scores(target, scales, alpha)
    threshold = float(np.quantile([row["score"] for row in calibration_scored], 0.95))
    normal = [row for row in target_scored if not row["deviation"]]
    abnormal = [row for row in target_scored if row["deviation"]]
    return {
        "threshold": threshold,
        "false_alarm": float(np.mean([row["score"] > threshold for row in normal])) if normal else None,
        "missed": float(np.mean([row["score"] <= threshold for row in abnormal])) if abnormal else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--output", default="reports/p8_1/physics_probe.json")
    args = parser.parse_args()
    results = []
    for seed in tuple(int(value) for value in args.seeds.split(",")):
        splits = make_synthetic_episodes(seed, length=args.length)
        # Adapt only on the same declared-normal prefix available to P8, then
        # recalibrate the changed residual representation on normal calibration.
        adapted = fit_coefficients([*splits["train"], *splits["unseen"]], segmented=True)
        calibration = [row for episode in splits["calibration"] for row in residuals(episode, adapted)]
        scales = fit_scales(calibration)
        targets = {
            "novel": [row for episode in splits["novel"] for row in residuals(episode, adapted)],
            "deviation": [row for episode in splits["deviation"] for row in residuals(episode, adapted)],
        }
        for scenario, episodes in make_expanded_episodes(seed, args.length).items():
            targets[scenario] = [row for episode in episodes for row in residuals(episode, adapted)]
        for alpha in (1.0, 0.20, 0.10, 0.05):
            row = {"seed": seed, "alpha": alpha}
            for name, target in targets.items():
                row[name] = evaluate(calibration, target, scales, alpha)
            results.append(row)
    report = {
        "schema": "machinepulse.p8-1-physics-development-probe",
        "setting": "physics-informed position/velocity Euler consistency; observation/action inputs only",
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in results:
        print(
            f"seed={row['seed']} alpha={row['alpha']:.2f} "
            f"FA={row['novel']['false_alarm']:.3f} miss={row['deviation']['missed']:.3f} "
            f"bias={row['sensor_bias']['missed']:.3f} drift={row['sensor_drift']['missed']:.3f} "
            f"gradual={row['gradual_deviation']['missed']:.3f} combined={row['combined_disturbance']['missed']:.3f} "
            f"transition_FA={row['legitimate_transition']['false_alarm']:.3f}"
        )
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
