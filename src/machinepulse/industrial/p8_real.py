"""Recording-aware P8 real-data calibration and selective-adaptation controls."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from neurocore import EventPredictiveMemory, ReliableDeviationMonitor

from .experiment_p7_real import (
    RealSequence,
    fit_normal_shared,
    target_episode,
    validate_dataset,
)
from .p7_benchmark import Episode


def identity_audit(
    sequences: list[RealSequence], source_contexts: set[str]
) -> dict[str, Any]:
    source = [s for s in sequences if s.label == "normal" and s.context_id in source_contexts]
    target = [s for s in sequences if s.context_id not in source_contexts]
    source_recordings = {s.name for s in source}
    target_recordings = {s.name for s in target}
    paderborn_identities = all(s.name.startswith("N") for s in [*source, *target])
    source_bearings = {s.name.split("_")[-2] for s in source} if paderborn_identities else set()
    target_bearings = {s.name.split("_")[-2] for s in target} if paderborn_identities else set()
    return {
        "source_normal_recordings": sorted(source_recordings),
        "target_recordings": sorted(target_recordings),
        "source_target_recording_overlap": sorted(source_recordings & target_recordings),
        "source_bearing_identities": sorted(source_bearings),
        "target_bearing_identities": sorted(target_bearings),
        "source_target_bearing_overlap": sorted(source_bearings & target_bearings),
        "independent_bearing_validation": (
            not bool(source_bearings & target_bearings) if paderborn_identities else None
        ),
        "bearing_identity_available": paderborn_identities,
        "target_normal_recordings": sorted(s.name for s in target if s.label == "normal"),
        "target_fault_recordings": sorted(s.name for s in target if s.label == "fault"),
    }


def normalization_audit(
    source: list[RealSequence],
    target: list[RealSequence],
    mean: np.ndarray,
    scale: np.ndarray,
) -> dict[str, Any]:
    source_raw = np.concatenate([
        sequence.features[: max(2, int(len(sequence.features) * 0.6))] for sequence in source
    ])
    normal_target = [sequence for sequence in target if sequence.label == "normal"]
    target_early = np.concatenate([
        sequence.features[: max(2, len(sequence.features) // 2)] for sequence in normal_target
    ])
    target_normalized = (target_early - mean) / scale
    source_normalized = (source_raw - mean) / scale
    return {
        "fit_data": "source training windows only",
        "target_audit_data": "first-half target normal recordings only",
        "source_feature_mean": source_raw.mean(axis=0).tolist(),
        "source_feature_scale": scale.tolist(),
        "target_early_normalized_mean": target_normalized.mean(axis=0).tolist(),
        "target_early_normalized_std": target_normalized.std(axis=0).tolist(),
        "target_early_normalized_rms": np.sqrt(np.mean(target_normalized**2, axis=0)).tolist(),
        "source_normalized_rms": np.sqrt(np.mean(source_normalized**2, axis=0)).tolist(),
        "target_early_raw_mean_shift_in_source_sigmas": (
            (target_early.mean(axis=0) - mean) / scale
        ).tolist(),
    }


def calibration_records(
    core: EventPredictiveMemory,
    episodes: list[Episode],
    physical_weight: float,
) -> list[dict[str, Any]]:
    records = []
    for episode in episodes:
        if np.any(episode.deviation):
            raise ValueError("fault episodes cannot fit normal calibration")
        previous = None
        for index, observed in enumerate(episode.observations):
            report = core.observe(
                episode.entity_id,
                observed,
                action=episode.actions[index],
                context_id=episode.context_id,
                session_id=episode.session_id,
                sensor_health=episode.health[index],
                learn=False,
            )
            persistence = observed.copy() if previous is None else previous.copy()
            if not report.warmup:
                records.append({
                    "entity_id": episode.entity_id,
                    "context_id": episode.context_id,
                    "session_id": episode.session_id,
                    "observed": observed.copy(),
                    "physical_predicted": report.predicted.copy(),
                    "persistence_predicted": persistence,
                    "health": episode.health[index].copy(),
                })
            previous = episode.health[index] * observed + (1 - episode.health[index]) * persistence
    del physical_weight  # The monitor owns the blend; records contain both controls.
    return records


def early_normal_calibration(
    targets: list[Episode], suffix: str
) -> list[Episode]:
    output = []
    for episode in targets:
        if episode.deviation.any():
            continue
        stop = episode.adaptation_steps
        output.append(Episode(
            entity_id=episode.entity_id,
            context_id=episode.context_id,
            session_id=f"{episode.session_id}-{suffix}",
            observations=episode.observations[:stop].copy(),
            actions=episode.actions[:stop].copy(),
            health=episode.health[:stop].copy(),
            deviation=episode.deviation[:stop].copy(),
            split="target-normal-calibration",
        ))
    return output


def score_monitor(
    core: EventPredictiveMemory,
    monitor: ReliableDeviationMonitor,
    episodes: list[Episode],
    *,
    learn_normal: bool,
    exclude_early_normal: bool = True,
) -> dict[str, Any]:
    normal_alarms = normal_count = detected = fault_count = 0
    squared = normal_squared = auxiliary_squared = 0.0
    count = normal_error_count = auxiliary_count = 0
    updates = eligible = authorized_count = 0
    coverage_values = []
    fault_coverage_values = []
    # Normal recordings are adapted first; fault recordings never enable learning.
    ordered = sorted(episodes, key=lambda episode: bool(episode.deviation[0]))
    for episode in ordered:
        for index, observed in enumerate(episode.observations):
            is_normal = not bool(episode.deviation[index])
            requested = bool(learn_normal and is_normal and index < episode.adaptation_steps)
            before = copy.deepcopy(core) if requested else None
            report = core.observe(
                episode.entity_id,
                observed,
                action=episode.actions[index],
                context_id=episode.context_id,
                session_id=episode.session_id,
                sensor_health=episode.health[index],
                learn=False,
            )
            decision = monitor.observe(
                entity_id=episode.entity_id,
                context_id=episode.context_id,
                session_id=episode.session_id,
                observed=observed,
                physical_predicted=report.predicted,
                sensor_health=episode.health[index],
                learning_requested=requested,
            )
            eligible += int(requested)
            authorized_count += int(decision.learning_authorized)
            if decision.learning_authorized:
                assert before is not None
                core = before
                report = core.observe(
                    episode.entity_id,
                    observed,
                    action=episode.actions[index],
                    context_id=episode.context_id,
                    session_id=episode.session_id,
                    sensor_health=episode.health[index],
                    learn=True,
                )
            updates += int(report.update_applied)
            excluded = bool(
                exclude_early_normal and is_normal and index < episode.adaptation_steps
            )
            if report.warmup or decision.abstain or excluded:
                continue
            residual = observed - report.predicted
            auxiliary_residual = decision.residual
            squared += float(residual @ residual)
            count += len(residual)
            auxiliary_squared += float(auxiliary_residual @ auxiliary_residual)
            auxiliary_count += int(episode.health[index].sum())
            healthy = episode.health[index] > 0
            covered = (
                np.abs(auxiliary_residual)[healthy] <= decision.interval_half_width[healthy]
            ).tolist()
            if is_normal:
                coverage_values.extend(covered)
                normal_squared += float(residual @ residual)
                normal_error_count += len(residual)
                normal_count += 1
                normal_alarms += int(decision.alarm)
            else:
                fault_coverage_values.extend(covered)
                fault_count += 1
                detected += int(decision.alarm)
    false_alarm = normal_alarms / max(normal_count, 1)
    missed = 1.0 - detected / max(fault_count, 1)
    coverage = float(np.mean(coverage_values)) if coverage_values else None
    return {
        "normal_transitions": normal_count,
        "fault_transitions": fault_count,
        "rmse_all": float(np.sqrt(squared / max(count, 1))),
        "normal_rmse": float(np.sqrt(normal_squared / max(normal_error_count, 1))),
        "auxiliary_rmse": float(np.sqrt(auxiliary_squared / max(auxiliary_count, 1))),
        "false_alarm_rate": false_alarm,
        "missed_fault_rate": missed,
        "balanced_accuracy": 0.5 * ((1 - false_alarm) + (1 - missed)),
        "normal_auxiliary_interval_95_coverage": coverage,
        "calibration_coverage_error": abs(coverage - 0.95) if coverage is not None else None,
        "fault_auxiliary_interval_95_coverage": (
            float(np.mean(fault_coverage_values)) if fault_coverage_values else None
        ),
        "learning_updates": updates,
        "eligible_learning_observations": eligible,
        "authorized_learning_observations": authorized_count,
        "update_frequency": updates / max(eligible, 1),
        "threshold": monitor.threshold,
    }


def validate_p8_dataset(
    sequences: list[RealSequence], source_contexts: set[str]
) -> dict[str, Any]:
    source = [s for s in sequences if s.label == "normal" and s.context_id in source_contexts]
    target = [s for s in sequences if s.context_id not in source_contexts]
    core, mean, scale, _train, _calibration = fit_normal_shared(source)
    direct_targets = [target_episode(s, mean, scale, "p8-direct") for s in target]
    target_calibration = early_normal_calibration(direct_targets, "normal-calibration")
    calibration_target_core = copy.deepcopy(core)
    records = calibration_records(calibration_target_core, target_calibration, 0.25)
    candidates = {}
    configurations = {
        "context_calibration_only": {"physical_weight": 1.0},
        "aux_conservative_context": {"physical_weight": 0.25},
        "aux_sensitive_context": {
            "physical_weight": 0.25,
            "scale_mode": "robust",
            "entity_conditioned": True,
            "evidence_mode": "signed_timescales",
        },
        "aux_conformal_context": {
            "physical_weight": 0.25, "conformal": True, "adaptive_quantile": False
        },
    }
    for name, configuration in configurations.items():
        monitor = ReliableDeviationMonitor(core.dimensions, **configuration)
        monitor.fit(copy.deepcopy(records))
        candidate_core = copy.deepcopy(core)
        candidate_targets = [target_episode(s, mean, scale, f"p8-{name}") for s in target]
        candidates[name] = score_monitor(
            candidate_core, monitor, candidate_targets, learn_normal=False
        )
    # Weight adaptation is compared on the same held-out second-half normals.
    for name, block in (
        ("normal_weight_adaptation_fair", False),
        ("selective_weight_adaptation", True),
    ):
        monitor = ReliableDeviationMonitor(
            core.dimensions, physical_weight=0.25, block_learning_on_alarm=block
        )
        monitor.fit(copy.deepcopy(records))
        candidate_core = copy.deepcopy(core)
        candidate_targets = [target_episode(s, mean, scale, f"p8-{name}") for s in target]
        candidates[name] = score_monitor(
            candidate_core, monitor, candidate_targets, learn_normal=True
        )
    return {
        "identity_audit": identity_audit(sequences, source_contexts),
        "normalization_audit": normalization_audit(source, target, mean, scale),
        "target_calibration_contract": (
            "First-half target normal recordings fit scales/thresholds or adapt weights. "
            "Second-half target normal recordings and all fault recordings are evaluation-only. "
            "No fault recording enables learning. Hyperparameters are fixed before evaluation."
        ),
        "candidates": candidates,
        "independent_bearing_validation": identity_audit(sequences, source_contexts)["independent_bearing_validation"],
        "passive_data_causal_evidence": False,
    }


def run_real_dataset(
    sequences: list[RealSequence], source_contexts: set[str]
) -> dict[str, Any]:
    """Retain the exact P7 controls and add the fair P8 comparisons."""

    p7 = validate_dataset(sequences, source_contexts)
    p8 = validate_p8_dataset(sequences, source_contexts)
    return {"p7_controls": p7, "p8": p8}
