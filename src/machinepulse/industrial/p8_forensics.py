"""Controlled P7 calibration forensics without changing predictor behavior."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

import numpy as np

from .p7_benchmark import Episode, P7Model, make_synthetic_episodes, rollout

NORMALIZER = 0.6744897501960817


def trace_episode(
    model: P7Model,
    episode: Episode,
    *,
    learn: bool = False,
    force_learning: bool = False,
) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    persistence_previous: np.ndarray | None = None
    for index, observed in enumerate(episode.observations):
        persistence_predicted = (
            observed.copy() if persistence_previous is None else persistence_previous.copy()
        )
        authorized = bool(learn and index < episode.adaptation_steps)
        if force_learning:
            authorized = True
        step = model.observe(episode, index, learn=authorized)
        persistence_previous = (
            episode.health[index] * observed
            + (1.0 - episode.health[index]) * persistence_predicted
        )
        if step.warmup or not np.any(episode.health[index] > 0):
            continue
        health = episode.health[index]
        residual = (observed - step.predicted) * health
        traces.append({
            "entity": episode.entity_id,
            "context": episode.context_id,
            "session": episode.session_id,
            "split": episode.split,
            "index": index,
            "observed": observed.copy(),
            "predicted": step.predicted.copy(),
            "persistence_predicted": persistence_predicted,
            "predicted_std": step.predicted_std.copy(),
            "residual": residual,
            "health": health.copy(),
            "surprise": float(step.surprise),
            "error": float(np.sqrt(np.mean(residual[health > 0] ** 2))),
            "deviation": bool(episode.deviation[index]),
            "update": bool(step.update_applied),
            "authorized": authorized,
            "skip": index < episode.adaptation_steps and episode.split == "unseen",
        })
    return traces


def robust_scale(residuals: np.ndarray) -> np.ndarray:
    return np.maximum(np.median(np.abs(residuals), axis=0) / NORMALIZER, 1e-6)


def rms_scale(residuals: np.ndarray, health: np.ndarray) -> np.ndarray:
    return np.maximum(
        np.sqrt(np.sum(residuals**2, axis=0) / np.maximum(health.sum(axis=0), 1.0)),
        1e-6,
    )


def calibration_scales(calibration: list[dict[str, Any]]) -> dict[str, Any]:
    residuals = np.asarray([row["residual"] for row in calibration])
    health = np.asarray([row["health"] for row in calibration])
    result: dict[str, Any] = {
        "global_robust": robust_scale(residuals),
        "global_rms": rms_scale(residuals, health),
        "entity_robust": {},
        "entity_rms": {},
    }
    for entity in sorted({row["entity"] for row in calibration}):
        selected = [row for row in calibration if row["entity"] == entity]
        entity_residuals = np.asarray([row["residual"] for row in selected])
        entity_health = np.asarray([row["health"] for row in selected])
        result["entity_robust"][entity] = robust_scale(entity_residuals)
        result["entity_rms"][entity] = rms_scale(entity_residuals, entity_health)
    return result


def base_score(row: dict[str, Any], method: str, scales: dict[str, Any]) -> float:
    health = row["health"] > 0
    residual = row["residual"]
    if method == "p7_ewma":
        return row["surprise"]
    if method == "raw_error":
        return row["error"]
    if method.startswith("global"):
        scale = scales["global_robust" if "robust" in method else "global_rms"]
    else:
        family = "entity_robust" if "robust" in method else "entity_rms"
        fallback = "global_robust" if "robust" in method else "global_rms"
        scale = scales[family].get(row["entity"], scales[fallback])
    standardized = np.abs(residual[health]) / scale[health]
    if method.endswith("max"):
        return float(np.max(standardized))
    return float(np.sqrt(np.mean(standardized**2)))


def add_scores(
    calibration: list[dict[str, Any]],
    targets: list[dict[str, Any]],
) -> dict[str, Any]:
    scales = calibration_scales(calibration)
    methods = (
        "p7_ewma",
        "raw_error",
        "global_rms",
        "global_robust",
        "entity_rms",
        "entity_robust",
        "entity_robust_max",
    )
    for row in [*calibration, *targets]:
        for method in methods:
            row[method] = base_score(row, method, scales)

    # Sequential evidence is computed per recording without crossing sessions.
    for rows in (calibration, targets):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[row["session"]].append(row)
        for session_rows in grouped.values():
            cusum = 0.0
            fast = 0.0
            slow = 0.0
            signed_fast = np.zeros(2)
            signed_slow = np.zeros(2)
            positive_cusum = np.zeros(2)
            negative_cusum = np.zeros(2)
            dropout_streak = np.zeros(2, dtype=int)
            for row in sorted(session_rows, key=lambda item: item["index"]):
                z = row["entity_robust"]
                cusum = max(0.0, 0.90 * cusum + z - 1.25)
                fast = 0.35 * z + 0.65 * fast
                slow = 0.03 * z + 0.97 * slow
                row["entity_robust_cusum"] = cusum
                row["entity_robust_timescales"] = max(fast, slow)
                healthy = row["health"] > 0
                scale = scales["entity_robust"].get(
                    row["entity"], scales["global_robust"]
                )
                signed = row["residual"] / scale
                signed_fast[healthy] = (
                    0.20 * signed[healthy] + 0.80 * signed_fast[healthy]
                )
                signed_slow[healthy] = (
                    0.02 * signed[healthy] + 0.98 * signed_slow[healthy]
                )
                row["entity_signed_timescales"] = float(np.sqrt(np.mean(
                    np.maximum(np.abs(signed_fast), np.abs(signed_slow))[healthy] ** 2
                )))
                positive_cusum[healthy] = np.maximum(
                    0.0, 0.90 * positive_cusum[healthy] + signed[healthy] - 0.75
                )
                negative_cusum[healthy] = np.maximum(
                    0.0, 0.90 * negative_cusum[healthy] - signed[healthy] - 0.75
                )
                row["entity_signed_cusum"] = float(np.sqrt(np.mean(
                    np.maximum(positive_cusum, negative_cusum)[healthy] ** 2
                )))
                current_dropout = dropout_streak + (row["health"] <= 0)
                factor = 1.0 + 0.25 * current_dropout
                healthy = row["health"] > 0
                standardized = (
                    np.abs(row["residual"])[healthy]
                    / (scales["entity_robust"].get(
                        row["entity"], scales["global_robust"]
                    )[healthy] * factor[healthy])
                )
                row["entity_robust_health"] = float(np.sqrt(np.mean(standardized**2)))
                dropout_streak = np.where(row["health"] > 0, 0, dropout_streak + 1)
    return {
        "methods": [
            *methods,
            "entity_robust_cusum",
            "entity_robust_timescales",
            "entity_signed_timescales",
            "entity_signed_cusum",
            "entity_robust_health",
        ],
        "scales": scales,
    }


def interval_coverage(
    rows: list[dict[str, Any]],
    scale: np.ndarray,
) -> float:
    coverage = []
    for row in rows:
        healthy = row["health"] > 0
        coverage.extend(
            (np.abs(row["residual"])[healthy] <= 1.96 * scale[healthy]).tolist()
        )
    return float(np.mean(coverage)) if coverage else 0.0


def detection_metrics(
    calibration: list[dict[str, Any]],
    novel: list[dict[str, Any]],
    deviation: list[dict[str, Any]],
) -> dict[str, Any]:
    scored = add_scores(calibration, [*novel, *deviation])
    results = {}
    for method in scored["methods"]:
        threshold = float(np.quantile([row[method] for row in calibration], 0.95))
        false_alarm = float(np.mean([row[method] > threshold for row in novel]))
        abnormal = [row for row in deviation if row["deviation"]]
        missed = float(np.mean([row[method] <= threshold for row in abnormal]))
        results[method] = {
            "threshold_calibration_p95": threshold,
            "novel_false_alarm_rate": false_alarm,
            "missed_deviation_rate": missed,
        }
    for name, scale in (
        ("global_rms", scored["scales"]["global_rms"]),
        ("global_robust", scored["scales"]["global_robust"]),
    ):
        coverage = interval_coverage(novel, scale)
        results[name]["novel_interval_95_coverage"] = coverage
        results[name]["novel_calibration_coverage_error"] = abs(coverage - 0.95)
    for entity in sorted(scored["scales"]["entity_robust"]):
        selected = [row for row in novel if row["entity"] == entity]
        for name in ("entity_rms", "entity_robust"):
            coverage = interval_coverage(selected, scored["scales"][name][entity])
            results[name].setdefault("novel_interval_95_coverage_by_entity", {})[entity] = coverage
    for name in ("entity_rms", "entity_robust"):
        coverage_values = []
        for row in novel:
            healthy = row["health"] > 0
            scale = scored["scales"][name].get(
                row["entity"], scored["scales"]["global_" + name.removeprefix("entity_")]
            )
            coverage_values.extend(
                (np.abs(row["residual"])[healthy] <= 1.96 * scale[healthy]).tolist()
            )
        coverage = float(np.mean(coverage_values))
        results[name]["novel_interval_95_coverage"] = coverage
        results[name]["novel_calibration_coverage_error"] = abs(coverage - 0.95)
    return results


def blend_diagnostics(
    calibration: list[dict[str, Any]],
    by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Development-only persistence/P7 convex predictor comparison."""

    output = {}
    for p7_weight in (0.0, 0.25, 0.50, 0.75, 1.0):
        def blended(
            rows: list[dict[str, Any]], weight: float = p7_weight
        ) -> list[dict[str, Any]]:
            result = []
            for original in rows:
                row = original.copy()
                prediction = (
                    weight * original["predicted"]
                    + (1.0 - weight) * original["persistence_predicted"]
                )
                row["residual"] = (
                    (original["observed"] - prediction) * original["health"]
                )
                row["error"] = float(np.sqrt(np.mean(
                    row["residual"][row["health"] > 0] ** 2
                )))
                result.append(row)
            return result

        blended_calibration = blended(calibration)
        blended_novel = blended(by_split["novel"])
        blended_deviation = blended(by_split["deviation"])
        detection = detection_metrics(
            blended_calibration, blended_novel, blended_deviation
        )
        selected_methods = (
            "global_rms",
            "global_robust",
            "entity_robust_cusum",
            "entity_robust_timescales",
            "entity_signed_timescales",
            "entity_signed_cusum",
        )
        prediction_rmse = {}
        for name, rows in by_split.items():
            selected = [row for row in blended(rows) if not row["skip"]]
            prediction_rmse[name] = float(np.sqrt(np.mean([
                row["error"] ** 2 for row in selected
            ])))
        output[f"p7_weight_{p7_weight:.2f}"] = {
            "prediction_rmse": prediction_rmse,
            "detection": {name: detection[name] for name in selected_methods},
        }
    return output


def distribution_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for split in sorted({row["split"] for row in rows}):
        selected = [row for row in rows if row["split"] == split and not row["skip"]]
        residuals = np.asarray([row["residual"] for row in selected])
        output[split] = {}
        for channel in range(residuals.shape[1]):
            values = residuals[:, channel]
            output[split][f"channel_{channel}"] = {
                "count": len(values),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "median": float(np.median(values)),
                "median_absolute_residual": float(np.median(np.abs(values))),
                "q90_absolute": float(np.quantile(np.abs(values), 0.90)),
                "q95_absolute": float(np.quantile(np.abs(values), 0.95)),
                "q99_absolute": float(np.quantile(np.abs(values), 0.99)),
                "lag1_autocorrelation": float(np.corrcoef(values[:-1], values[1:])[0, 1])
                if len(values) > 2 and np.std(values[:-1]) > 0 and np.std(values[1:]) > 0
                else None,
            }
    return output


def grouped_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[f"split:{row['split']}"].append(row)
        groups[f"entity:{row['entity']}"].append(row)
        groups[f"context:{row['context']}"].append(row)
        groups["warmup:first_16" if row["index"] < 16 else "after:first_16"].append(row)
        if row["split"] == "unseen":
            groups["drift:late" if row["index"] >= 90 else "drift:early"].append(row)
        groups["health:partial" if np.any(row["health"] == 0) else "health:full"].append(row)
        groups["deviation" if row["deviation"] else "normal"].append(row)
    return {
        name: {
            "count": len(selected),
            "rmse": float(np.sqrt(np.mean([
                row["error"] ** 2 for row in selected
            ]))),
            "p7_surprise_mean": float(np.mean([row["surprise"] for row in selected])),
            "p7_surprise_p95": float(np.quantile([row["surprise"] for row in selected], 0.95)),
            "update_rate": float(np.mean([row["update"] for row in selected])),
        }
        for name, selected in sorted(groups.items())
    }


def horizon_diagnostics(
    calibrated_model: P7Model,
    novel: list[Episode],
    deviation: list[Episode],
) -> dict[str, Any]:
    groups = (("novel", novel, 32),)
    output = {}
    for name, episodes, start in groups:
        squared = np.zeros(8)
        counts = np.zeros(8)
        for episode in episodes:
            model = copy.deepcopy(calibrated_model)
            for index in range(min(start, len(episode.observations))):
                model.observe(episode, index)
            step_squared, step_counts = rollout(model, episode, start)
            squared += step_squared
            counts += step_counts
        output[name] = {
            "rmse_by_horizon": np.sqrt(squared / np.maximum(counts, 1)).tolist()
        }
    for onset in (True, False):
        squared = np.zeros(8)
        counts = np.zeros(8)
        for episode in deviation:
            model = copy.deepcopy(calibrated_model)
            start = int(len(episode.observations) * 0.55) if onset else 32
            for index in range(start):
                model.observe(episode, index)
            step_squared, step_counts = rollout(model, episode, start)
            squared += step_squared
            counts += step_counts
        output["deviation_onset" if onset else "deviation_early"] = {
            "rmse_by_horizon": np.sqrt(squared / np.maximum(counts, 1)).tolist()
        }
    return output


def abnormal_learning_probe(model: P7Model, episodes: list[Episode]) -> dict[str, Any]:
    frozen = copy.deepcopy(model)
    contaminated = copy.deepcopy(model)
    frozen_rows = []
    contaminated_rows = []
    for episode in episodes:
        frozen_rows.extend(trace_episode(frozen, episode))
        contaminated_rows.extend(trace_episode(contaminated, episode, force_learning=True))
    abnormal_frozen = [row for row in frozen_rows if row["deviation"]]
    abnormal_contaminated = [row for row in contaminated_rows if row["deviation"]]
    return {
        "authorization": "deliberate abnormal-learning stress probe; excluded from valid benchmarks",
        "frozen_abnormal_rmse": float(np.sqrt(np.mean([row["error"] ** 2 for row in abnormal_frozen]))),
        "contaminated_abnormal_rmse": float(np.sqrt(np.mean([row["error"] ** 2 for row in abnormal_contaminated]))),
        "frozen_surprise_mean": float(np.mean([row["surprise"] for row in abnormal_frozen])),
        "contaminated_surprise_mean": float(np.mean([row["surprise"] for row in abnormal_contaminated])),
        "contaminated_updates": sum(row["update"] for row in contaminated_rows),
    }


def run_forensics(seeds: tuple[int, ...] = (1, 7, 42), length: int = 256) -> dict[str, Any]:
    seed_results = []
    for seed in seeds:
        splits = make_synthetic_episodes(seed, length=length)
        model = P7Model()
        model.fit_shared(splits["train"])
        model.fit_adapters(splits["train"])
        calibration = []
        for episode in splits["calibration"]:
            calibration.extend(trace_episode(model, episode))
        calibrated_model = copy.deepcopy(model)
        by_split = {}
        for split_name in ("novel", "unseen", "retention", "deviation"):
            rows = []
            for episode in splits[split_name]:
                rows.extend(trace_episode(model, episode, learn=split_name == "unseen"))
            by_split[split_name] = rows
        novel = by_split["novel"]
        deviation = by_split["deviation"]
        unseen = [row for row in by_split["unseen"] if not row["skip"]]
        retention = by_split["retention"]
        all_targets = [row for rows in by_split.values() for row in rows]
        seed_results.append({
            "seed": seed,
            "detection": detection_metrics(calibration, novel, deviation),
            "persistence_blend_development_sweep": blend_diagnostics(calibration, by_split),
            "distributions": distribution_summary([*calibration, *all_targets]),
            "groups": grouped_diagnostics([*calibration, *all_targets]),
            "abnormal_learning_probe": abnormal_learning_probe(model, splits["deviation"]),
            "horizon_diagnostics": horizon_diagnostics(
                calibrated_model, splits["novel"], splits["deviation"]
            ),
            "prediction_rmse": {
                name: float(np.sqrt(np.mean([row["error"] ** 2 for row in rows])))
                for name, rows in (("novel", novel), ("unseen", unseen), ("retention", retention))
            },
            "unseen_update_frequency": float(np.mean([
                row["update"] for row in by_split["unseen"] if row["authorized"]
            ])),
        })
    return {
        "schema": "machinepulse.p8-calibration-forensics",
        "version": 1,
        "seeds": list(seeds),
        "length": length,
        "predictor": "immutable P7",
        "thresholds": "normal calibration sequences only; empirical p95",
        "results": seed_results,
        "test_labels_used_for_thresholds": False,
        "abnormal_probe_is_valid_benchmark": False,
    }
