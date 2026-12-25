"""P8.3 active identification and nuisance-profiled diagnostic experiment.

The proposed monitor uses only measured actions, noisy load, and delayed noisy
reference/primary streams. Simulator labels are retained solely for scoring.
Passive and active episodes share random streams and exactly matched drive RMS.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .p8_2_information import (
    DT,
    LOADS,
    PARAMETERS,
    InformationEpisode,
    calibrate_reference,
    episode_rows,
    evaluate,
    fit_identified,
    fit_scales,
    identified_prediction,
    make_expanded,
    make_splits,
)
from .p8_3_design import excitation, schur_profile, sensor_selection, structural_counterexample

MODES = ("passive", "multisine", "optimized")
FORGETTING = 0.90
SENSOR_ALPHA = 0.10
INFO_QUANTILE = 0.10


def generate_active(
    rng,
    measurement_rng,
    entity_id,
    context_id,
    session_id,
    split,
    steps,
    passive_actions,
    mode,
    adaptation_steps=0,
    *,
    transition=False,
    process_deviation=False,
    gradual=False,
    sensor_bias=False,
    sensor_drift=False,
    combined=False,
):
    """P8.2 generator with a prescribed, energy-matched active drive."""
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
    passive_rms = float(np.sqrt(np.mean(passive_actions[:, 0] ** 2)))
    active_drive = excitation(mode, entity_id, context_id, steps) * passive_rms
    reference_offset = np.array([0.025, -0.035])
    for index in range(steps):
        fraction = index / steps
        load = 2.25 if not transition or fraction >= 0.55 else 0.8
        random_drive = rng.uniform(-1, 1)  # Preserve the passive random stream.
        drive = 0.82 * drive + 0.18 * random_drive
        drive += 0.12 * np.sin(index * 0.071 + load)
        drive = active_drive[index]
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


def make_active_splits(seed, length, passive, mode):
    rng = np.random.default_rng(seed)
    measurement_rng = np.random.default_rng(seed + 77117)
    splits = {name: [] for name in ("train", "calibration", "unseen", "novel", "deviation")}
    for entity in ("entity-a", "entity-b"):
        for context in ("condition-0", "condition-1"):
            for name, steps in (("train", length), ("calibration", length // 2)):
                index = len(splits[name])
                source = passive[name][index]
                splits[name].append(generate_active(
                    rng, measurement_rng, entity, context, source.session_id, name, steps,
                    source.actions, mode,
                ))
    for entity in PARAMETERS:
        for name, context, steps, adaptation, options in (
            ("unseen", "condition-2", length, length // 3, {}),
            ("novel", "condition-3", length // 2, 0, {}),
            ("deviation", "condition-2", length, 0, {"process_deviation": True}),
        ):
            index = len(splits[name])
            source = passive[name][index]
            splits[name].append(generate_active(
                rng, measurement_rng, entity, context, source.session_id, name, steps,
                source.actions, mode, adaptation, **options,
            ))
    return splits


def make_active_expanded(seed, length, passive, mode):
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
        for index, entity in enumerate(entities):
            rng = np.random.default_rng(seed + 9109 + sum(map(ord, scenario)))
            measurement_rng = np.random.default_rng(seed + 88111 + sum(map(ord, scenario + entity)))
            source = passive[scenario][index]
            scenarios[scenario].append(generate_active(
                rng, measurement_rng, entity, "condition-3", source.session_id,
                scenario, steps, source.actions, mode, **options,
            ))
    return scenarios


def ldl_solve(matrix, right):
    """Small unpivoted LDL' solve; no SVD/QR in the online monitor."""
    matrix = np.asarray(matrix, dtype=float)
    right = np.asarray(right, dtype=float)
    size = matrix.shape[0]
    lower = np.eye(size)
    diagonal = np.zeros(size)
    tolerance = 1e-10 * max(1.0, float(np.max(np.diag(matrix))))
    for row in range(size):
        diagonal[row] = matrix[row, row] - sum(
            lower[row, k] ** 2 * diagonal[k] for k in range(row)
        )
        if diagonal[row] <= tolerance:
            return None
        for lower_row in range(row + 1, size):
            lower[lower_row, row] = (
                matrix[lower_row, row] - sum(
                    lower[lower_row, k] * lower[row, k] * diagonal[k] for k in range(row)
                )
            ) / diagonal[row]
    intermediate = np.zeros(size)
    for row in range(size):
        intermediate[row] = right[row] - sum(lower[row, k] * intermediate[k] for k in range(row))
    scaled = intermediate / diagonal
    solution = np.zeros(size)
    for row in range(size - 1, -1, -1):
        solution[row] = scaled[row] - sum(lower[k, row] * solution[k] for k in range(row + 1, size))
    return solution


def physical_rows(episode, model):
    """Create causal physical/sensor residuals and local physical Jacobians."""
    output = []
    for index in range(3, len(episode.observations)):
        physical_index = index - 1
        residual = None
        jacobian = None
        if (
            physical_index >= 2
            and np.all(episode.reference_health[index - 1] > 0)
            and np.all(episode.reference_health[index] > 0)
            and episode.load_health[index] > 0
        ):
            load = episode.load[index]
            physical = episode.reference
            target = physical[physical_index, 1] - physical[physical_index - 1, 1]
            prediction = identified_prediction(episode, physical_index, physical, load, model)
            residual = float(target - prediction)
            position, velocity = physical[physical_index - 1]
            delayed = episode.actions[physical_index - model.delay]
            mass = model.mass + 0.32 * load
            jacobian = np.asarray([
                -prediction / mass,
                -DT * (1 + 0.1 * load) * velocity / mass,
                DT * delayed[0] / ((1 + 0.22 * load) * mass),
                -DT * model.spring * (1 + 0.16 * load) * position / mass,
            ])
        sensor = None
        if np.all(episode.reference_health[index] > 0) and np.all(episode.health[index - 1] > 0):
            sensor = episode.observations[index - 1] - episode.reference[index]
        output.append({
            "entity": episode.entity_id,
            "session": episode.session_id,
            "index": index,
            "deviation": bool(episode.deviation[index]),
            "residual": residual,
            "jacobian": jacobian,
            "sensor": sensor,
        })
    return output


def fit_profile_scales(episodes, models):
    rows = [row for episode in episodes for row in physical_rows(episode, models[episode.entity_id])]
    dynamic = {}
    sensor = {}
    for entity in sorted({row["entity"] for row in rows} | {"global"}):
        selected = rows if entity == "global" else [row for row in rows if row["entity"] == entity]
        residuals = [row["residual"] for row in selected if row["residual"] is not None]
        sensors = [row["sensor"] for row in selected if row["sensor"] is not None]
        dynamic[entity] = max(float(np.sqrt(np.mean(np.square(residuals)))), 1e-6)
        sensor[entity] = np.maximum(np.sqrt(np.mean(np.square(sensors), axis=0)), 1e-6)
    return dynamic, sensor


def entity_value(values, entity):
    return values.get(entity, values["global"])


def score_profile_episode(episode, model, scales, thresholds=None):
    """Recursive normal equations followed by a 3x3 LDL' nuisance solve."""
    dynamic_scale, sensor_scale = scales
    information = np.zeros((4, 4))
    right = np.zeros(4)
    sensor_state = np.zeros(2)
    output = []
    for row in physical_rows(episode, model):
        entity = row["entity"]
        raw_information = None
        estimate = None
        statistic = None
        if row["residual"] is not None:
            jacobian = row["jacobian"] / entity_value(dynamic_scale, entity)
            residual = row["residual"] / entity_value(dynamic_scale, entity)
            information = FORGETTING * information + np.outer(jacobian, jacobian)
            right = FORGETTING * right + jacobian * residual
            nuisance = information[:3, :3] + 1e-9 * np.eye(3)
            coupling = information[:3, 3]
            solved_coupling = ldl_solve(nuisance, coupling)
            solved_right = ldl_solve(nuisance, right[:3])
            if solved_coupling is not None and solved_right is not None:
                raw_information = float(max(0.0, information[3, 3] - coupling @ solved_coupling))
                projected_right = float(right[3] - coupling @ solved_right)
                if raw_information > 1e-12:
                    estimate = projected_right / raw_information
                    statistic = max(0.0, projected_right / np.sqrt(raw_information))
        sensor_score = None
        if row["sensor"] is not None:
            standardized = row["sensor"] / entity_value(sensor_scale, entity)
            sensor_state = (1 - SENSOR_ALPHA) * sensor_state + SENSOR_ALPHA * standardized
            sensor_score = float(np.sqrt(np.mean(sensor_state**2)))
        item = dict(row)
        item.update({
            "information": raw_information,
            "degradation_estimate": estimate,
            "physical_statistic": statistic,
            "sensor_statistic": sensor_score,
        })
        if thresholds is not None:
            information_threshold = entity_value(thresholds["information"], entity)
            sufficient = raw_information is not None and raw_information >= information_threshold
            physical_component = (
                statistic / thresholds["physical"] if sufficient and statistic is not None else None
            )
            sensor_component = (
                sensor_score / thresholds["sensor"] if sensor_score is not None else None
            )
            components = [
                component for component in (physical_component, sensor_component) if component is not None
            ]
            score = max(components) if components else None
            alarm = score is not None and score > thresholds["overall"]
            physical_alarm = physical_component is not None and physical_component > thresholds["overall"]
            sensor_alarm = sensor_component is not None and sensor_component > thresholds["overall"]
            if not components:
                diagnosis = "insufficient_information"
            elif physical_alarm and sensor_alarm:
                diagnosis = "combined_disturbance"
            elif sensor_alarm:
                diagnosis = "sensor_abnormality"
            elif physical_alarm:
                diagnosis = "physical_degradation"
            elif not sufficient:
                diagnosis = "insufficient_excitation"
            else:
                diagnosis = "healthy_or_ambiguous"
            item.update({
                "information_sufficient": sufficient,
                "score": score,
                "alarm": alarm,
                "abstain": not components,
                "diagnosis": diagnosis,
                "learning_authorized": bool(components and not alarm and sufficient),
            })
        output.append(item)
    return output


def calibrate_profile(episodes, models):
    scales = fit_profile_scales(episodes, models)
    raw = {
        episode.session_id: score_profile_episode(episode, models[episode.entity_id], scales)
        for episode in episodes
    }
    entities = sorted({row["entity"] for rows in raw.values() for row in rows} | {"global"})
    information = {}
    for entity in entities:
        values = [
            row["information"] for rows in raw.values() for row in rows
            if (entity == "global" or row["entity"] == entity) and row["information"] is not None
        ]
        information[entity] = float(np.quantile(values, INFO_QUANTILE))
    thresholds = {"information": information, "physical": 1.0, "sensor": 1.0, "overall": 1.0}
    physical_values = []
    sensor_values = []
    for rows in raw.values():
        for row in rows:
            if row["physical_statistic"] is not None and row["information"] >= information[row["entity"]]:
                physical_values.append(row["physical_statistic"])
            if row["sensor_statistic"] is not None:
                sensor_values.append(row["sensor_statistic"])
    thresholds["physical"] = max(float(np.quantile(physical_values, 0.95)), 1e-9)
    thresholds["sensor"] = max(float(np.quantile(sensor_values, 0.95)), 1e-9)
    normalized = []
    for episode in episodes:
        scored = score_profile_episode(episode, models[episode.entity_id], scales, thresholds)
        normalized.extend(row["score"] for row in scored if row["score"] is not None)
    thresholds["overall"] = max(float(np.quantile(normalized, 0.95)), 1e-9)
    return scales, thresholds


def profile_metrics(scored):
    normal = [row for rows in scored.values() for row in rows if not row["deviation"]]
    fault = [row for rows in scored.values() for row in rows if row["deviation"]]
    all_rows = normal + fault
    events = []
    latencies = []
    for rows in scored.values():
        deviant = [row for row in rows if row["deviation"]]
        if not deviant:
            continue
        first = min(row["index"] for row in deviant)
        alarms = [row for row in deviant if row["alarm"]]
        events.append(bool(alarms))
        if alarms:
            latencies.append(min(row["index"] for row in alarms) - first)
    diagnoses = Counter(row["diagnosis"] for row in all_rows)
    return {
        "count": len(all_rows),
        "false_alarm": float(np.mean([row["alarm"] for row in normal])) if normal else None,
        "missed": float(np.mean([not row["alarm"] for row in fault])) if fault else None,
        "diagnostic_coverage": float(np.mean([not row["abstain"] for row in all_rows])) if all_rows else None,
        "insufficient_excitation": float(np.mean([
            row["diagnosis"] == "insufficient_excitation" for row in all_rows
        ])) if all_rows else None,
        "event_miss": float(np.mean([not detected for detected in events])) if events else None,
        "mean_detection_latency_samples": float(np.mean(latencies)) if latencies else None,
        "normal_episode_alarm_rate": float(np.mean([
            any(row["alarm"] for row in rows if not row["deviation"])
            for rows in scored.values()
        ])) if scored else None,
        "diagnosis_counts": dict(sorted(diagnoses.items())),
    }


def evaluate_profile(calibration, targets, models):
    scales, thresholds = calibrate_profile(calibration, models)
    results = {}
    for scenario, episodes in targets.items():
        scored = {
            episode.session_id: score_profile_episode(
                episode, models[episode.entity_id], scales, thresholds
            )
            for episode in episodes
        }
        results[scenario] = profile_metrics(scored)
    return results, thresholds


def evaluate_d(calibration, targets, models):
    rows = [row for episode in calibration for row in episode_rows(episode, models, True, True)]
    scales = fit_scales(rows)
    target_rows = {
        name: [row for episode in episodes for row in episode_rows(episode, models, True, True)]
        for name, episodes in targets.items()
    }
    _threshold, metrics = evaluate((rows, scales), target_rows, 0.1)
    return metrics


def information_metrics(episodes, models, scales):
    matrices = {entity: [] for entity in models}
    for episode in episodes:
        for row in physical_rows(episode, models[episode.entity_id]):
            if row["jacobian"] is not None:
                matrices[row["entity"]].append(
                    row["jacobian"] / entity_value(scales[0], row["entity"])
                )
    output = {}
    for entity, rows in matrices.items():
        profile = schur_profile(np.asarray(rows))
        count = len(rows)
        output[entity] = {
            "samples": count,
            "fault_information_per_sample": profile["fault_information"] / count,
            "fault_direction_rms": profile["fault_direction_norm"] / np.sqrt(count),
            **profile["metrics"],
        }
    return output


def parameter_metrics(models, diagnostics):
    normalized_errors = []
    boundary_count = 0
    conditions = []
    for entity, model in models.items():
        truth = PARAMETERS[entity][:4]
        scale = np.asarray([1.0, 1.0, 0.2, 1.0])
        normalized_errors.append(np.square((np.asarray([model.mass, model.spring, model.damping, model.gain]) - truth) / scale))
        conditions.append(diagnostics[entity]["jacobian_condition_number"])
        values = np.asarray([model.mass, model.spring, model.damping, model.gain])
        lower = np.asarray([0.1, 0.05, 0.001, -5.0])
        upper = np.asarray([5.0, 5.0, 2.0, 5.0])
        boundary_count += int(np.sum((np.abs(values - lower) < 1e-5) | (np.abs(values - upper) < 1e-5)))
    return {
        "normalized_parameter_rmse": float(np.sqrt(np.mean(normalized_errors))),
        "parameters_at_optimization_boundaries": boundary_count,
        "mean_jacobian_condition_number": float(np.mean(conditions)),
        "per_entity": diagnostics,
    }


def excitation_metrics(protocols):
    output = {}
    for mode, (splits, expanded) in protocols.items():
        current = [episode for group in splits.values() for episode in group]
        current += [episode for group in expanded.values() for episode in group]
        # The session map includes both split and expanded sources exactly once.
        passive_map = {
            episode.session_id: episode
            for group in [*protocols["passive"][0].values(), *protocols["passive"][1].values()]
            for episode in group
        }
        ratios = [np.mean(episode.actions[:, 0] ** 2) / np.mean(passive_map[episode.session_id].actions[:, 0] ** 2) for episode in current]
        output[mode] = {
            "episodes": len(current),
            "mean_energy_ratio_to_paired_passive": float(np.mean(ratios)),
            "maximum_energy_ratio_error": float(np.max(np.abs(np.asarray(ratios) - 1))),
            "maximum_absolute_drive": float(max(np.max(np.abs(episode.actions[:, 0])) for episode in current)),
            "duration_samples": sorted({len(episode.actions) for episode in current}),
        }
    return output


def run_seed(seed, length):
    passive_splits = make_splits(seed, length)
    passive_expanded = make_expanded(seed, length)
    protocols = {"passive": (passive_splits, passive_expanded)}
    for mode in MODES[1:]:
        protocols[mode] = (
            make_active_splits(seed, length, passive_splits, mode),
            make_active_expanded(seed, length, passive_expanded, mode),
        )
    output = {"seed": seed, "configurations": {}, "identification": {}, "information": {}}
    models_by_mode = {}
    for mode, (splits, expanded) in protocols.items():
        offset = calibrate_reference(splits)
        for episodes in expanded.values():
            for episode in episodes:
                episode.reference -= offset
        models, diagnostics = fit_identified([*splits["train"], *splits["unseen"]])
        models_by_mode[mode] = models
        targets = {"novel": splits["novel"], "deviation": splits["deviation"], **expanded}
        profile, thresholds = evaluate_profile(splits["calibration"], targets, models)
        output["configurations"][f"P8_3_profile_{mode}"] = {
            "metrics": profile, "thresholds": thresholds,
        }
        output["identification"][mode] = parameter_metrics(models, diagnostics)
        information_episodes = [*splits["calibration"], *splits["unseen"]]
        scales = fit_profile_scales(information_episodes, models)
        output["information"][mode] = information_metrics(information_episodes, models, scales)
        if mode in ("passive", "optimized"):
            output["configurations"][f"P8_2_D_{mode}"] = {
                "metrics": evaluate_d(splits["calibration"], targets, models)
            }
    output["excitation"] = excitation_metrics(protocols)
    return output


def aggregate(results):
    output = {}
    for name in results[0]["configurations"]:
        output[name] = {}
        for scenario in results[0]["configurations"][name]["metrics"]:
            output[name][scenario] = {}
            metrics = results[0]["configurations"][name]["metrics"][scenario]
            for metric in (
                "false_alarm", "missed", "diagnostic_coverage", "insufficient_excitation",
                "event_miss", "mean_detection_latency_samples", "normal_episode_alarm_rate",
            ):
                if metric not in metrics:
                    continue
                values = np.asarray([
                    result["configurations"][name]["metrics"][scenario][metric]
                    for result in results
                    if result["configurations"][name]["metrics"][scenario].get(metric) is not None
                ], dtype=float)
                if len(values):
                    output[name][scenario][metric] = {
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--output", default="reports/p8_3/active_development.json")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    results = [run_seed(seed, args.length) for seed in seeds]
    report = {
        "schema": "machinepulse.p8-3-active-intelligence",
        "configuration": {
            "seeds": seeds,
            "length": args.length,
            "modes": list(MODES),
            "fixed_multisine_frequencies_rad_per_sample": [0.11, 0.31],
            "optimized_objective": "maximum Schur-projected spring-degradation information",
            "optimized_frequency_grid": [0.07, 0.11, 0.17, 0.23, 0.31, 0.41],
            "drive_rms": "exactly matched to paired passive episode",
            "nominal_position_limit": 2.5,
            "nominal_velocity_limit": 3.5,
            "forgetting": FORGETTING,
            "sensor_ewma_alpha": SENSOR_ALPHA,
            "information_gate": "normal calibration q10 per entity",
            "alarm_threshold": "normal calibration p95 of maximum normalized component",
            "abstained_faults_count_as_missed": True,
            "simulated_measurements_only": True,
            "labels_used_for_inference": False,
        },
        "structural": structural_counterexample(),
        "sensor_selection": sensor_selection(),
        "results": results,
        "aggregates": aggregate(results),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for result in results:
        for name, configuration in result["configurations"].items():
            metrics = configuration["metrics"]
            print(
                f"seed={result['seed']} {name:28s} "
                f"FA={metrics['novel']['false_alarm']:.3f} miss={metrics['deviation']['missed']:.3f} "
                f"bias={metrics['sensor_bias']['missed']:.3f} drift={metrics['sensor_drift']['missed']:.3f} "
                f"transition={metrics['legitimate_transition']['false_alarm']:.3f}"
            )
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
