"""Development probe: persistent level and signed-innovation evidence.

This is deliberately detection-only. It reuses the frozen P8 conservative
predictor/calibration and never uses deviation labels to fit scores.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from machinepulse.industrial.p7_benchmark import make_synthetic_episodes
from machinepulse.industrial.p8_benchmark import trace_candidate, valid_rows
from machinepulse.industrial.p8_candidates import build_p8_models
from machinepulse.industrial.p8_expanded import make_expanded_episodes


def replay(model, episodes):
    """Replay calibration from the same initial transient conditions as fitting."""
    rows = []
    for episode in episodes:
        rows.extend(trace_candidate(model, episode))
    return rows


def calibration_replay(model, episodes):
    scoring = copy.deepcopy(model)
    scoring.physical.circuit.sessions = {}
    scoring.monitor.sessions = {}
    return replay(scoring, episodes)


def add_evidence(rows, model, alpha):
    states = {}
    prepared = []
    for row in rows:
        key = (row["entity"], row["context"], row["session"])
        if key not in states:
            states[key] = {
                "level": row["observed"].copy(),
                "innovation": np.zeros(2),
            }
        state = states[key]
        healthy = row["health"] > 0
        scale, _ = model.monitor._scale_for(row["entity"])
        signed = np.zeros(2)
        signed[healthy] = row["physical_residual"][healthy] / scale[healthy]
        if not row["warmup"]:
            state["level"][healthy] = (
                (1 - alpha) * state["level"][healthy] + alpha * row["observed"][healthy]
            )
            state["innovation"][healthy] = (
                (1 - alpha) * state["innovation"][healthy] + alpha * signed[healthy]
            )
        item = dict(row)
        item["level_vector"] = state["level"].copy()
        item["innovation_vector"] = state["innovation"].copy()
        prepared.append(item)
    return prepared


def fit_level_reference(rows):
    references = {}
    for entity in sorted({row["entity"] for row in rows} | {"global"}):
        selected = rows if entity == "global" else [row for row in rows if row["entity"] == entity]
        selected = [row for row in valid_rows(selected) if row["index"] >= 8]
        values = np.asarray([row["level_vector"] for row in selected])
        health = np.asarray([row["health"] for row in selected])
        center = np.sum(values * health, axis=0) / np.maximum(health.sum(axis=0), 1)
        scale = np.sqrt(
            np.sum(((values - center) * health) ** 2, axis=0)
            / np.maximum(health.sum(axis=0), 1)
        )
        references[entity] = (center, np.maximum(scale, 1e-6))
    return references


def score_rows(rows, references, mode):
    scores = []
    for row in rows:
        if row["warmup"] or not np.any(row["health"] > 0):
            scores.append(0.0)
            continue
        center, scale = references.get(row["entity"], references["global"])
        healthy = row["health"] > 0
        level = np.sqrt(np.mean(((row["level_vector"][healthy] - center[healthy]) / scale[healthy]) ** 2))
        innovation = np.sqrt(np.mean(row["innovation_vector"][healthy] ** 2))
        if mode == "level":
            score = level
        elif mode == "innovation":
            score = innovation
        else:
            score = max(level, innovation)
        scores.append(float(score))
    return np.asarray(scores)


def detection(calibration, target, references, mode):
    threshold = float(np.quantile(score_rows(calibration, references, mode), 0.95))
    normal = valid_rows(target)
    scores = score_rows(target, references, mode)
    indexed_scores = {id(row): score for row, score in zip(target, scores)}
    normal_scores = [indexed_scores[id(row)] for row in normal]
    abnormal = [row for row in normal if row["deviation"]]
    healthy = [row for row in normal if not row["deviation"]]
    false_alarm = float(np.mean([indexed_scores[id(row)] > threshold for row in healthy])) if healthy else None
    missed = float(np.mean([indexed_scores[id(row)] <= threshold for row in abnormal])) if abnormal else None
    return {
        "threshold": threshold,
        "false_alarm": false_alarm,
        "missed": missed,
        "normal_scores_p95": float(np.quantile(normal_scores, 0.95)) if normal_scores else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--output", default="reports/p8_1/probe.json")
    args = parser.parse_args()
    configurations = [(alpha, mode) for alpha in (0.02, 0.05, 0.10) for mode in ("level", "innovation", "opponent")]
    results = []
    for seed in tuple(int(value) for value in args.seeds.split(",")):
        splits = make_synthetic_episodes(seed, length=args.length)
        model = build_p8_models()["p8_aux_conservative"]
        model.fit_shared(splits["train"])
        model.fit_adapters(splits["train"])
        model.calibrate(splits["calibration"])
        calibration = calibration_replay(model, splits["calibration"])
        targets = {
            "novel": replay(model, splits["novel"]),
            "deviation": replay(model, splits["deviation"]),
        }
        for scenario, episodes in make_expanded_episodes(seed, args.length).items():
            targets[scenario] = replay(model, episodes)
        for alpha, mode in configurations:
            calibration_alpha = add_evidence(calibration, model, alpha)
            references = fit_level_reference(calibration_alpha)
            row = {"seed": seed, "alpha": alpha, "mode": mode}
            for name, target_rows in targets.items():
                prepared = add_evidence(target_rows, model, alpha)
                row[name] = detection(calibration_alpha, prepared, references, mode)
            results.append(row)
    report = {"schema": "machinepulse.p8-1-development-probe", "results": results}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in results:
        print(
            f"seed={row['seed']} alpha={row['alpha']:.2f} mode={row['mode']:10s} "
            f"FA={row['novel']['false_alarm']:.3f} miss={row['deviation']['missed']:.3f} "
            f"bias={row['sensor_bias']['missed']:.3f} drift={row['sensor_drift']['missed']:.3f} "
            f"gradual={row['gradual_deviation']['missed']:.3f} combined={row['combined_disturbance']['missed']:.3f} "
            f"transition_FA={row['legitimate_transition']['false_alarm']:.3f}"
        )
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
