"""Controlled P8.2 information-value experiment with synthetic extra sensors.

Simulator truth is used only to synthesize noisy, delayed, incomplete load and
reference measurements. Inference receives InformationEpisode, which contains
no true state, true load, fault parameters, or fault labels for scoring.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

DT = 0.055
LOADS = {"condition-0": 0.15, "condition-1": 0.8, "condition-2": 1.55, "condition-3": 2.25}
PARAMETERS = {
    "entity-a": (1.0, 1.2, 0.18, 0.9, 1),
    "entity-b": (1.5, 0.8, 0.24, 1.2, 2),
    "entity-c": (0.8, 1.6, 0.14, -0.75, 1),
}
CONFIGURATIONS = {
    "A_observation_only": {"context": False, "reference": False, "hybrid": False, "parametric": False},
    "B_noisy_load": {"context": True, "reference": False, "hybrid": False, "parametric": True},
    "C_load_and_reference": {"context": True, "reference": True, "hybrid": False, "parametric": True},
    "D_hybrid": {"context": True, "reference": True, "hybrid": True, "parametric": True},
}


@dataclass
class InformationEpisode:
    entity_id: str
    context_id: str
    session_id: str
    split: str
    observations: np.ndarray
    actions: np.ndarray
    health: np.ndarray
    deviation: np.ndarray
    load: np.ndarray
    load_health: np.ndarray
    reference: np.ndarray
    reference_health: np.ndarray
    adaptation_steps: int = 0


@dataclass(frozen=True)
class IdentifiedModel:
    mass: float
    spring: float
    damping: float
    gain: float
    delay: int


def generate(
    rng,
    measurement_rng,
    entity_id,
    context_id,
    session_id,
    split,
    steps,
    adaptation_steps=0,
    *,
    transition=False,
    process_deviation=False,
    gradual=False,
    sensor_bias=False,
    sensor_drift=False,
    combined=False,
    honor_context=False,
):
    mass0, spring0, damping0, gain0, delay = PARAMETERS[entity_id]
    observations = np.zeros((steps, 2))
    actions = np.zeros((steps, 2))
    health = np.ones((steps, 2))
    deviation = np.zeros(steps, dtype=bool)
    load_measurements = np.zeros(steps)
    load_health = np.ones(steps)
    reference = np.zeros((steps, 2))
    reference_health = np.ones((steps, 2))
    history = np.zeros((3, 2))
    state = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.1, 0.1)])
    previous_true = state.copy()
    previous_load = LOADS[context_id]
    drive = 0.0
    # P8.2/P8.3 ran every split at load 2.25 whatever ``context_id`` said. The
    # default keeps those published numbers; ``honor_context`` is the fix.
    episode_load = LOADS[context_id] if honor_context else 2.25
    reference_offset = np.array([0.025, -0.035])
    for index in range(steps):
        fraction = index / steps
        load = episode_load if not transition or fraction >= 0.55 else 0.8
        drive = 0.82 * drive + 0.18 * rng.uniform(-1, 1)
        drive += 0.12 * np.sin(index * 0.071 + load)
        brake = 0.5 + 0.45 * np.sin(index * 0.037 + load * 2)
        actions[index] = [drive, brake]
        history[1:] = history[:-1]
        history[0] = actions[index]
        delayed = history[min(delay, 2)]
        active = (gradual or combined) and fraction >= 0.45
        deviation[index] = (
            active
            or (process_deviation and index >= int(steps * 0.55))
            or (sensor_bias and fraction >= 0.55)
            or (sensor_drift and fraction >= 0.40)
        )
        if gradual or combined:
            spring_scale = 1.0 + 1.4 * min(1.0, max(0.0, (fraction - 0.45) / 0.35))
        elif process_deviation and deviation[index]:
            spring_scale = 2.4
        else:
            spring_scale = 1.0
        drift = 1.0 + (
            0.35 * max(0.0, index - steps * 0.35) / steps if split == "unseen" else 0.0
        )
        mass = mass0 + 0.32 * load
        spring = spring0 * (1 + 0.16 * load) * spring_scale
        damping = damping0 * drift * (1 + 0.1 * load)
        gain = gain0 / (1 + 0.22 * load)
        position, velocity = state
        acceleration = (
            -spring * position - 0.22 * position**3 - damping * velocity
            - 0.18 * max(0.0, delayed[1]) * velocity + gain * delayed[0]
        ) / mass
        velocity = np.clip(velocity + DT * acceleration, -4, 4)
        position = np.clip(position + DT * velocity, -3, 3)
        state = np.array([position, velocity])
        observations[index] = state + rng.normal([0, 0], [0.008, 0.015])
        if sensor_bias and fraction >= 0.55:
            observations[index, 0] += 0.12
        if sensor_drift and fraction >= 0.40:
            observations[index, 1] += 0.30 * (fraction - 0.40)
        dropout = rng.random(2) < 0.025
        if index % 79 in (30, 31, 32, 33, 34):
            dropout[index % 2] = True
        if index % 113 in (60, 61, 62):
            dropout[:] = True
        if combined and index % 97 in (40, 41, 42, 43, 44, 45, 46):
            dropout[0] = True
        health[index, dropout] = 0.0
        observations[index, dropout] = 0.0

        measured_load = load if index == 0 else previous_load
        load_measurements[index] = measured_load + measurement_rng.normal(0, 0.04)
        if measurement_rng.random() < 0.06:
            load_health[index] = 0.0
            load_measurements[index] = 0.0
        reference_state = state if index == 0 else previous_true
        reference[index] = (
            reference_state + reference_offset + measurement_rng.normal([0, 0], [0.012, 0.025])
        )
        missing_reference = measurement_rng.random(2) < 0.08
        reference_health[index, missing_reference] = 0.0
        reference[index, missing_reference] = 0.0
        previous_true = state.copy()
        previous_load = load
    return InformationEpisode(
        entity_id, context_id, session_id, split, observations, actions, health,
        deviation, load_measurements, load_health, reference, reference_health,
        adaptation_steps,
    )


def make_splits(seed, length, honor_context=False):
    rng = np.random.default_rng(seed)
    measurement_rng = np.random.default_rng(seed + 77117)
    splits = {name: [] for name in ("train", "calibration", "unseen", "novel", "deviation")}
    for entity in ("entity-a", "entity-b"):
        for context in ("condition-0", "condition-1"):
            splits["train"].append(generate(
                rng, measurement_rng, entity, context, f"train-{entity}-{context}-s{seed}",
                "train", length, honor_context=honor_context,
            ))
            splits["calibration"].append(generate(
                rng, measurement_rng, entity, context, f"calibration-{entity}-{context}-s{seed}",
                "calibration", length // 2, honor_context=honor_context,
            ))
    for entity in PARAMETERS:
        splits["unseen"].append(generate(
            rng, measurement_rng, entity, "condition-2", f"unseen-{entity}-s{seed}",
            "unseen", length, length // 3, honor_context=honor_context,
        ))
        splits["novel"].append(generate(
            rng, measurement_rng, entity, "condition-3", f"novel-{entity}-s{seed}",
            "novel", length // 2, honor_context=honor_context,
        ))
        splits["deviation"].append(generate(
            rng, measurement_rng, entity, "condition-2", f"deviation-{entity}-s{seed}",
            "deviation", length, process_deviation=True, honor_context=honor_context,
        ))
    return splits


def make_expanded(seed, length):
    scenarios = {}
    definitions = {
        "extended_normal": (PARAMETERS, 2 * length, {}),
        "legitimate_transition": (("entity-a", "entity-b"), length, {"transition": True}),
        "sensor_bias": (("entity-a", "entity-b"), length, {"sensor_bias": True}),
        "sensor_drift": (("entity-a", "entity-b"), length, {"sensor_drift": True}),
        "gradual_deviation": (PARAMETERS, length, {"gradual": True}),
        "combined_disturbance": (("entity-a", "entity-b"), length, {"combined": True, "sensor_bias": True}),
    }
    for scenario, (entities, steps, options) in definitions.items():
        scenarios[scenario] = []
        for entity in entities:
            rng = np.random.default_rng(seed + 9109 + sum(map(ord, scenario)))
            measurement_rng = np.random.default_rng(
                seed + 88111 + sum(map(ord, scenario + entity))
            )
            scenarios[scenario].append(generate(
                rng, measurement_rng, entity, "condition-3",
                f"p8-2-{scenario}-{entity}-s{seed}", scenario, steps, **options,
            ))
    return scenarios


def calibrate_reference(splits):
    differences = []
    for episode in [*splits["calibration"], *splits["unseen"]]:
        stop = len(episode.observations) if episode.split != "unseen" else episode.adaptation_steps
        for index in range(1, stop):
            healthy = (episode.health[index - 1] > 0) & (episode.reference_health[index] > 0)
            if np.any(healthy):
                differences.append((episode.reference[index] - episode.observations[index - 1])[healthy])
    offset = np.mean(np.concatenate(differences), axis=0)
    for episodes in splits.values():
        for episode in episodes:
            episode.reference -= offset
    return offset


def base_features(episode, index, measurements):
    x, v = measurements[index - 1]
    drive1, brake1 = episode.actions[index - 1]
    drive2, brake2 = episode.actions[index - 2]
    return DT * np.asarray([x, x**3, v, v * brake1, v * brake2, drive1, drive2, 1.0])


def design(features, load, use_context):
    return np.concatenate([features, load * features]) if use_context else features


def fit_coefficients(episodes, use_context, segmented=False):
    output = {}
    for entity in sorted({episode.entity_id for episode in episodes} | {"global"}):
        selected = episodes if entity == "global" else [
            episode for episode in episodes if episode.entity_id == entity
        ]
        rows = []
        for episode in selected:
            stop = episode.adaptation_steps if segmented and episode.adaptation_steps else len(episode.observations)
            for index in range(2, stop):
                if np.any(episode.health[index - 1] <= 0) or np.any(episode.health[index] <= 0):
                    continue
                if use_context and episode.load_health[index] <= 0:
                    continue
                features = base_features(episode, index, episode.observations)
                load = episode.load[index] if use_context else 0.0
                target = episode.observations[index, 1] - episode.observations[index - 1, 1]
                rows.append((design(features, load, use_context), target))
        matrix = np.asarray([row[0] for row in rows])
        target = np.asarray([row[1] for row in rows])
        output[entity] = np.linalg.solve(
            matrix.T @ matrix + 1e-3 * np.eye(matrix.shape[1]), matrix.T @ target
        )
    return output


def identified_prediction(episode, index, measurements, load, model):
    x, v = measurements[index - 1]
    delayed = episode.actions[index - model.delay]
    drive = delayed[0]
    brake = max(0.0, delayed[1])
    acceleration = (
        -model.spring * (1 + 0.16 * load) * x - 0.22 * x**3
        - model.damping * (1 + 0.1 * load) * v - 0.18 * brake * v
        + model.gain / (1 + 0.22 * load) * drive
    ) / (model.mass + 0.32 * load)
    return DT * acceleration


def fit_identified(episodes):
    models = {}
    diagnostics = {}
    for entity in sorted({episode.entity_id for episode in episodes}):
        selected = [episode for episode in episodes if episode.entity_id == entity]
        best = None
        for delay in (1, 2):
            rows = []
            for episode in selected:
                stop = episode.adaptation_steps if episode.adaptation_steps else len(episode.observations)
                for index in range(2, stop):
                    if np.any(episode.health[index - 1] <= 0) or np.any(episode.health[index] <= 0):
                        continue
                    if episode.load_health[index] <= 0:
                        continue
                    rows.append((episode, index, episode.observations[index, 1] - episode.observations[index - 1, 1]))

            def residual(parameters, delay=delay, rows=rows):
                model = IdentifiedModel(*parameters, delay)
                return np.asarray([
                    target - identified_prediction(episode, index, episode.observations, episode.load[index], model)
                    for episode, index, target in rows
                ])

            fit = least_squares(
                residual, np.asarray([1.0, 1.0, 0.2, 0.5]),
                bounds=([0.1, 0.05, 0.001, -5.0], [5.0, 5.0, 2.0, 5.0]),
                max_nfev=100,
            )
            error = float(np.sqrt(np.mean(fit.fun ** 2)))
            if best is None or error < best[0]:
                best = (error, delay, fit)
        error, delay, fit = best
        models[entity] = IdentifiedModel(*fit.x, delay)
        singular = np.linalg.svd(fit.jac, compute_uv=False)
        diagnostics[entity] = {
            "parameters": dict(zip(("mass", "spring", "damping", "gain"), fit.x.tolist())),
            "selected_delay_from_normal_fit": delay,
            "normal_fit_rmse": error,
            "jacobian_singular_values": singular.tolist(),
            "jacobian_rank": int(np.sum(singular > 1e-8)),
            "jacobian_condition_number": float(singular[0] / singular[-1]),
        }
    return models, diagnostics


def episode_rows(episode, coefficients, use_context, use_reference):
    physical = episode.reference if use_reference else episode.observations
    physical_health = episode.reference_health if use_reference else episode.health
    shift = 1 if use_reference else 0
    output = []
    for index in range(3, len(episode.observations)):
        physical_index = index - shift
        physical_residual = None
        if (
            physical_index >= 2
            and np.all(physical_health[index - 1] > 0)
            and np.all(physical_health[index] > 0)
            and (not use_context or episode.load_health[index] > 0)
        ):
            features = base_features(episode, physical_index, physical)
            load = episode.load[index] if use_context else 0.0
            model = coefficients.get(episode.entity_id, coefficients.get("global"))
            target = physical[index, 1] - physical[index - 1, 1]
            if isinstance(model, IdentifiedModel):
                predicted = identified_prediction(episode, physical_index, physical, load, model)
            else:
                predicted = design(features, load, use_context) @ model
            dynamic = target - predicted
            kinematic = physical[index, 0] - physical[index - 1, 0] - DT * physical[index, 1]
            physical_residual = np.asarray([dynamic, kinematic])
        sensor_residual = None
        if use_reference and np.all(episode.reference_health[index] > 0) and np.all(episode.health[index - 1] > 0):
            sensor_residual = episode.observations[index - 1] - episode.reference[index]
        output.append({
            "entity": episode.entity_id,
            "session": episode.session_id,
            "index": index,
            "deviation": bool(episode.deviation[index]),
            "physical": physical_residual,
            "sensor": sensor_residual,
        })
    return output


def fit_scales(rows):
    scales = {}
    for entity in sorted({row["entity"] for row in rows} | {"global"}):
        selected = rows if entity == "global" else [row for row in rows if row["entity"] == entity]
        scales[entity] = {}
        for channel in ("physical", "sensor"):
            values = [row[channel] for row in selected if row[channel] is not None]
            scales[entity][channel] = (
                np.maximum(np.sqrt(np.mean(np.asarray(values) ** 2, axis=0)), 1e-6)
                if values else None
            )
    return scales


def score_rows(rows, scales, alpha):
    states = {}
    output = []
    for row in rows:
        state = states.setdefault(row["session"], {"physical": np.zeros(2), "sensor": np.zeros(2)})
        entity_scale = scales.get(row["entity"], scales["global"])
        components = {}
        for channel in ("physical", "sensor"):
            residual = row[channel]
            scale = entity_scale[channel]
            if residual is None or scale is None:
                continue
            standardized = residual / scale
            if alpha < 1.0:
                state[channel] = (1 - alpha) * state[channel] + alpha * standardized
                evidence = np.abs(state[channel])
            else:
                evidence = np.abs(standardized)
            components[channel] = float(np.sqrt(np.mean(evidence ** 2)))
        item = dict(row)
        item["components"] = components
        item["score"] = max(components.values()) if components else None
        item["abstain"] = not components
        output.append(item)
    return output


def evaluate(calibration, targets, alpha):
    calibration_scored = score_rows(calibration[0], calibration[1], alpha)
    available = [row for row in calibration_scored if not row["abstain"]]
    threshold = float(np.quantile([row["score"] for row in available], 0.95))
    component_thresholds = {}
    for channel in ("physical", "sensor"):
        values = [row["components"][channel] for row in available if channel in row["components"]]
        component_thresholds[channel] = float(np.quantile(values, 0.95)) if values else None
    results = {}
    for name, rows in targets.items():
        scored = score_rows(rows, calibration[1], alpha)
        diagnoses = Counter()
        alarms = []
        normal_abstain = []
        fault_abstain = []
        for row in scored:
            if row["abstain"]:
                diagnosis = "insufficient_evidence"
            else:
                physical_alarm = (
                    "physical" in row["components"]
                    and row["components"]["physical"] > component_thresholds["physical"]
                )
                sensor_alarm = (
                    "sensor" in row["components"]
                    and component_thresholds["sensor"] is not None
                    and row["components"]["sensor"] > component_thresholds["sensor"]
                )
                if physical_alarm and sensor_alarm:
                    diagnosis = "combined_disturbance"
                elif sensor_alarm:
                    diagnosis = "sensor_abnormality"
                elif physical_alarm:
                    diagnosis = "physical_or_context_deviation"
                elif row["score"] > threshold:
                    diagnosis = "ambiguous_deviation"
                else:
                    diagnosis = "healthy"
            alarm = not row["abstain"] and row["score"] > threshold
            if row["deviation"]:
                alarms.append(alarm)
                fault_abstain.append(row["abstain"])
            else:
                normal_abstain.append(row["abstain"])
            diagnoses[diagnosis] += 1
        normal = [row for row in scored if not row["deviation"]]
        normal_alarms = [not row["abstain"] and row["score"] > threshold for row in normal]
        results[name] = {
            "count": len(scored),
            "false_alarm": float(np.mean(normal_alarms)) if normal_alarms else None,
            "missed": float(np.mean([not alarm for alarm in alarms])) if alarms else None,
            "normal_abstention": float(np.mean(normal_abstain)) if normal_abstain else None,
            "fault_abstention": float(np.mean(fault_abstain)) if fault_abstain else None,
            "diagnostic_coverage": float(1 - np.mean([row["abstain"] for row in scored])),
            "diagnosis_counts": dict(sorted(diagnoses.items())),
        }
    return threshold, results


def run_seed(seed, length):
    splits = make_splits(seed, length)
    reference_offset = calibrate_reference(splits)
    expanded = make_expanded(seed, length)
    for episodes in expanded.values():
        for episode in episodes:
            episode.reference -= reference_offset
    output = {"seed": seed, "estimated_reference_offset": reference_offset.tolist(), "configurations": {}}
    identified, identification = fit_identified([*splits["train"], *splits["unseen"]])
    for name, options in CONFIGURATIONS.items():
        coefficients = (
            identified if options["parametric"] else fit_coefficients(
                [*splits["train"], *splits["unseen"]], options["context"], segmented=True
            )
        )
        calibration = [
            row for episode in splits["calibration"]
            for row in episode_rows(episode, coefficients, options["context"], options["reference"])
        ]
        scales = fit_scales(calibration)
        targets = {
            "novel": [row for episode in splits["novel"] for row in episode_rows(
                episode, coefficients, options["context"], options["reference"]
            )],
            "deviation": [row for episode in splits["deviation"] for row in episode_rows(
                episode, coefficients, options["context"], options["reference"]
            )],
        }
        for scenario, episodes in expanded.items():
            targets[scenario] = [row for episode in episodes for row in episode_rows(
                episode, coefficients, options["context"], options["reference"]
            )]
        alpha = 0.1 if options["hybrid"] else 1.0
        threshold, metrics = evaluate((calibration, scales), targets, alpha)
        output["configurations"][name] = {
            "alpha": alpha,
            "threshold": threshold,
            "identification": identification if options["parametric"] else None,
            "information_budget": {
                "primary_channels": 2,
                "noisy_load_channels": int(options["context"]),
                "delayed_redundant_channels": 2 * int(options["reference"]),
            },
            "metrics": metrics,
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--output", default="reports/p8_2/information_development.json")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    results = [run_seed(seed, args.length) for seed in seeds]
    aggregates = {}
    for name in CONFIGURATIONS:
        aggregates[name] = {}
        for scenario in results[0]["configurations"][name]["metrics"]:
            aggregates[name][scenario] = {}
            for metric in ("false_alarm", "missed", "normal_abstention", "fault_abstention", "diagnostic_coverage"):
                values = np.asarray([
                    result["configurations"][name]["metrics"][scenario][metric]
                    for result in results
                    if result["configurations"][name]["metrics"][scenario][metric] is not None
                ], dtype=float)
                if len(values):
                    aggregates[name][scenario][metric] = {
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    }
    report = {
        "schema": "machinepulse.p8-2-information-value",
        "configuration": {
            "seeds": seeds,
            "length": args.length,
            "load_noise_std": 0.04,
            "load_delay_samples": 1,
            "load_missing_probability": 0.06,
            "reference_noise_std": [0.012, 0.025],
            "reference_delay_samples": 1,
            "reference_missing_probability_per_channel": 0.08,
            "reference_true_calibration_offset_before_estimation": [0.025, -0.035],
            "threshold": "normal calibration p95 per configuration",
            "hybrid_alpha_pre_registered": 0.1,
            "abstained_faults_count_as_missed": True,
            "labels_used_for_inference": False,
        },
        "results": results,
        "aggregates": aggregates,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for result in results:
        for name, configuration in result["configurations"].items():
            metrics = configuration["metrics"]
            print(
                f"seed={result['seed']} {name:23s} "
                f"FA={metrics['novel']['false_alarm']:.3f} miss={metrics['deviation']['missed']:.3f} "
                f"bias={metrics['sensor_bias']['missed']:.3f} drift={metrics['sensor_drift']['missed']:.3f} "
                f"gradual={metrics['gradual_deviation']['missed']:.3f} combined={metrics['combined_disturbance']['missed']:.3f} "
                f"transition_FA={metrics['legitimate_transition']['false_alarm']:.3f} "
                f"abstain={metrics['deviation']['fault_abstention']:.3f}"
            )
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
