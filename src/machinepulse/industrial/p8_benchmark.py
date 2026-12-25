"""P8 candidate evaluation with explicit physical/auxiliary metric separation."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from .p7_benchmark import Episode, make_synthetic_episodes, rollout, run_model_seed
from .p8_candidates import P8Model, build_p8_models
from .p8_expanded import make_expanded_episodes


def trace_candidate(
    model: P8Model,
    episode: Episode,
    *,
    learn: bool = False,
    skip_before: int = 0,
) -> list[dict[str, Any]]:
    rows = []
    for index, observed in enumerate(episode.observations):
        requested = bool(learn and index < episode.adaptation_steps)
        step = model.observe(episode, index, learn=requested)
        decision = model.last_decision
        assert decision is not None
        row = {
            "entity": episode.entity_id,
            "context": episode.context_id,
            "session": episode.session_id,
            "split": episode.split,
            "index": index,
            "observed": observed.copy(),
            "physical_predicted": step.predicted.copy(),
            "auxiliary_predicted": decision.auxiliary_predicted.copy(),
            "physical_residual": (observed - step.predicted) * episode.health[index],
            "auxiliary_residual": decision.residual.copy(),
            "health": episode.health[index].copy(),
            "interval_half_width": decision.interval_half_width.copy(),
            "score": float(decision.evidence),
            "threshold": float(decision.threshold),
            "alarm": bool(decision.alarm),
            "abstain": bool(decision.abstain),
            "deviation": bool(episode.deviation[index]),
            "update": bool(step.update_applied),
            "eligible": bool(requested and np.any(episode.health[index] > 0)),
            "authorized": bool(decision.learning_authorized),
            "quantile_updated": bool(decision.quantile_updated),
            "fallback": bool(decision.unseen_entity_fallback),
            "skip": bool(index < skip_before),
            "warmup": bool(step.warmup),
        }
        rows.append(row)
    return rows


def valid_rows(rows: list[dict[str, Any]], *, skip: bool = True) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if not row["warmup"] and np.any(row["health"] > 0) and not (skip and row["skip"])
    ]


def rmse(rows: list[dict[str, Any]], key: str = "physical_residual") -> float:
    selected = valid_rows(rows)
    squared = sum(float(row[key] @ row[key]) for row in selected)
    count = sum(float(row["health"].sum()) for row in selected)
    return float(np.sqrt(squared / max(count, 1)))


def interval_coverage(rows: list[dict[str, Any]]) -> float | None:
    values = []
    for row in valid_rows(rows):
        healthy = row["health"] > 0
        values.extend((
            np.abs(row["auxiliary_residual"])[healthy]
            <= row["interval_half_width"][healthy]
        ).tolist())
    return float(np.mean(values)) if values else None


def detection_summary(
    novel: list[dict[str, Any]],
    deviation: list[dict[str, Any]],
) -> dict[str, Any]:
    normal = valid_rows(novel)
    abnormal = [row for row in valid_rows(deviation) if row["deviation"]]
    false_alarm = float(np.mean([row["alarm"] for row in normal])) if normal else 0.0
    missed = float(np.mean([not row["alarm"] for row in abnormal])) if abnormal else 1.0
    coverage = interval_coverage(novel)
    return {
        "false_alarm_rate": false_alarm,
        "missed_deviation_rate": missed,
        "normal_count": len(normal),
        "deviation_count": len(abnormal),
        "auxiliary_interval_95_coverage": coverage,
        "calibration_coverage_error": abs(coverage - 0.95) if coverage is not None else None,
        "balanced_accuracy": 0.5 * ((1 - false_alarm) + (1 - missed)),
    }


def matched_false_alarm_curve(
    novel: list[dict[str, Any]],
    deviation: list[dict[str, Any]],
) -> list[dict[str, float]]:
    """Post-hoc operating-point description, never used to fit a candidate."""

    normal_scores = [row["score"] for row in valid_rows(novel)]
    abnormal = [row for row in valid_rows(deviation) if row["deviation"]]
    output = []
    for target in (0.01, 0.025, 0.05, 0.10):
        threshold = float(np.quantile(normal_scores, 1.0 - target)) if normal_scores else 0.0
        output.append({
            "requested_false_alarm": target,
            "posthoc_threshold": threshold,
            "observed_false_alarm": float(np.mean([score > threshold for score in normal_scores])),
            "missed_deviation_rate": float(np.mean([row["score"] <= threshold for row in abnormal])),
        })
    return output


def summarize_candidate(
    by_split: dict[str, list[dict[str, Any]]],
    multi_squared: np.ndarray,
    multi_counts: np.ndarray,
) -> dict[str, Any]:
    detection = detection_summary(by_split["novel"], by_split["deviation"])
    updates = sum(row["update"] for row in by_split["unseen"] if row["eligible"])
    eligible = sum(row["eligible"] for row in by_split["unseen"])
    coverage = detection["auxiliary_interval_95_coverage"]
    return {
        **detection,
        "novel_physical_rmse": rmse(by_split["novel"]),
        "novel_auxiliary_rmse": rmse(by_split["novel"], "auxiliary_residual"),
        "unseen_rmse": rmse(by_split["unseen"]),
        "retention_rmse": rmse(by_split["retention"]),
        "deviation_physical_rmse": rmse(by_split["deviation"]),
        "update_frequency": updates / max(eligible, 1),
        "updates": int(updates),
        "eligible_learning_observations": int(eligible),
        "authorized_learning_observations": sum(
            row["authorized"] for row in by_split["unseen"]
        ),
        "quantile_updates": sum(row["quantile_updated"] for row in by_split["unseen"]),
        "unseen_entity_fallback_observations": sum(
            row["fallback"] for rows in by_split.values() for row in rows
        ),
        "multi_step_rmse_by_horizon": np.sqrt(
            multi_squared / np.maximum(multi_counts, 1)
        ).tolist(),
        "h8_rmse": float(np.sqrt(multi_squared[7] / max(multi_counts[7], 1))),
        "matched_false_alarm_posthoc": matched_false_alarm_curve(
            by_split["novel"], by_split["deviation"]
        ),
        "interval_target": 0.95,
        "interval_coverage_is_auxiliary_not_physical": coverage is not None,
    }


def expanded_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    normal = [row for row in valid_rows(rows) if not row["deviation"]]
    abnormal = [row for row in valid_rows(rows) if row["deviation"]]
    coverage = interval_coverage(rows)
    return {
        "count": len(valid_rows(rows)),
        "physical_rmse": rmse(rows),
        "auxiliary_rmse": rmse(rows, "auxiliary_residual"),
        "false_alarm_rate": float(np.mean([row["alarm"] for row in normal])) if normal else None,
        "missed_deviation_rate": float(np.mean([not row["alarm"] for row in abnormal])) if abnormal else None,
        "auxiliary_interval_95_coverage": coverage,
        "calibration_coverage_error": abs(coverage - 0.95) if coverage is not None else None,
    }


def run_candidate_seed(
    model: P8Model,
    seed: int,
    *,
    length: int = 256,
    expanded: bool = False,
) -> dict[str, Any]:
    splits = make_synthetic_episodes(seed, length=length)
    model.fit_shared(splits["train"])
    model.fit_adapters(splits["train"])
    model.calibrate(splits["calibration"])
    by_split: dict[str, list[dict[str, Any]]] = {}
    multi_squared = np.zeros(8)
    multi_counts = np.zeros(8)
    for split_name in ("novel", "unseen", "retention", "deviation"):
        split_rows = []
        for episode in splits[split_name]:
            episode_start = copy.deepcopy(model)
            split_rows.extend(trace_candidate(
                model,
                episode,
                learn=split_name == "unseen",
                skip_before=episode.adaptation_steps if split_name == "unseen" else 0,
            ))
            rollout_start = (
                episode.adaptation_steps
                if split_name == "unseen"
                else min(32, len(episode.observations) // 3)
            )
            rollout_model = episode_start
            for index in range(rollout_start):
                rollout_model.observe(
                    episode,
                    index,
                    learn=split_name == "unseen" and index < episode.adaptation_steps,
                )
            squared, counts = rollout(rollout_model, episode, rollout_start)
            multi_squared += squared
            multi_counts += counts
        by_split[split_name] = split_rows
    reference_resources = model.resource_report()
    expanded_results = {}
    if expanded:
        for scenario, episodes in make_expanded_episodes(seed, length).items():
            rows = []
            for episode in episodes:
                rows.extend(trace_candidate(model, episode))
            expanded_results[scenario] = expanded_summary(rows)
    return {
        "model": model.name,
        "seed": seed,
        "calibration_records": model.calibration_record_count,
        "threshold_normal_calibration_p95": model.monitor.threshold,
        "summary": summarize_candidate(by_split, multi_squared, multi_counts),
        "per_split_rmse": {name: rmse(rows) for name, rows in by_split.items()},
        "expanded": expanded_results,
        "reference_resources_before_expanded": reference_resources,
        "resources": model.resource_report(),
        "energy": "not_measured",
    }


def aggregate_candidate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate pooled primary metrics and retain across-seed dispersion."""

    # Recompute pooled metrics from the sufficient per-seed counts where exact
    # pooling is unavailable; per-seed distributions remain authoritative.
    keys = (
        "false_alarm_rate", "missed_deviation_rate", "calibration_coverage_error",
        "h8_rmse", "update_frequency", "unseen_rmse", "retention_rmse",
        "novel_physical_rmse", "novel_auxiliary_rmse",
    )
    dispersion = {}
    for key in keys:
        values = np.asarray([result["summary"][key] for result in results], dtype=float)
        dispersion[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
            "descriptive_95_interval": [
                float(values.mean() - 1.96 * values.std(ddof=1) / np.sqrt(len(values))),
                float(values.mean() + 1.96 * values.std(ddof=1) / np.sqrt(len(values))),
            ] if len(values) > 1 else [float(values[0]), float(values[0])],
        }
    normal_count = sum(result["summary"]["normal_count"] for result in results)
    deviation_count = sum(result["summary"]["deviation_count"] for result in results)
    false_alarm = sum(
        result["summary"]["false_alarm_rate"] * result["summary"]["normal_count"]
        for result in results
    ) / max(normal_count, 1)
    missed = sum(
        result["summary"]["missed_deviation_rate"] * result["summary"]["deviation_count"]
        for result in results
    ) / max(deviation_count, 1)
    # The primary aggregate is explicitly the mean over the frozen seeds; pooled
    # detection counts are also disclosed to avoid hiding unequal episode counts.
    primary = {key: dispersion[key]["mean"] for key in keys}
    primary.update({
        "pooled_false_alarm_rate": float(false_alarm),
        "pooled_missed_deviation_rate": float(missed),
        "seeds": [result["seed"] for result in results],
        "dispersion": dispersion,
    })
    targets = {
        "false_alarm_rate": ("lt", 0.05),
        "missed_deviation_rate": ("lt", 0.40),
        "calibration_coverage_error": ("lt", 0.10),
        "h8_rmse": ("le", 0.11714182897),
        "update_frequency": ("le", 0.40),
        "unseen_rmse": ("le", 0.0615401838),
        "retention_rmse": ("le", 0.0390750465),
    }
    checks = {}
    for key, (operator, target) in targets.items():
        value = primary[key]
        checks[key] = {"value": value, "target": target, "pass": bool(value < target if operator == "lt" else value <= target)}
    primary["acceptance_checks"] = checks
    primary["all_primary_targets_pass"] = all(item["pass"] for item in checks.values())
    primary["resource_budget_pass"] = all(
        result["reference_resources_before_expanded"]["combined_array_payload_bytes"] <= 16 * 1024
        and result["reference_resources_before_expanded"]["prediction_multiply_adds"] <= 90
        for result in results
    )
    return primary


def run_p8_benchmark(
    *,
    seeds: tuple[int, ...] = (1, 7, 42),
    length: int = 256,
    candidates: tuple[str, ...] | None = None,
    expanded: bool = False,
    include_p7: bool = True,
) -> dict[str, Any]:
    available = build_p8_models()
    selected = candidates or tuple(available)
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"unknown P8 candidates: {sorted(unknown)}")
    results = []
    p7_results = []
    for name in selected:
        for seed in seeds:
            model = build_p8_models()[name]
            results.append(run_candidate_seed(model, seed, length=length, expanded=expanded))
    if include_p7:
        from .p7_benchmark import P7Model

        for seed in seeds:
            p7_results.append(run_model_seed(P7Model(), seed, length=length))
    return {
        "schema": "machinepulse.p8-synthetic-benchmark",
        "version": 1,
        "configuration": {
            "seeds": list(seeds),
            "length": length,
            "candidates": list(selected),
            "expanded": expanded,
            "thresholds": "normal source calibration only; frozen p95",
            "physical_prediction": "P7 with monitor-authorized normal-only adaptation",
            "auxiliary_intervals": "coverage applies to auxiliary detection predictor",
            "test_labels_used_for_training_calibration_or_thresholds": False,
            "energy": "not_measured",
        },
        "results": results,
        "aggregates": {
            name: aggregate_candidate([row for row in results if row["model"] == name])
            for name in selected
        },
        "p7_control": p7_results,
        "matched_false_alarm_is_posthoc_not_tuning": True,
    }
