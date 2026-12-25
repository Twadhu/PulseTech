"""P7 normal-dynamics validation on cached CWRU and Paderborn recordings."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from neurocore import EventPredictiveMemory

from .cwru import load_cwru_windows
from .features import time_features
from .p7_benchmark import Episode, collect_features, fit_ridge
from .paderborn import bearing_code_label, load_paderborn_windows


@dataclass
class RealSequence:
    name: str
    context_id: str
    label: str
    features: np.ndarray


def grouped_sequences(windows: list, dataset: str) -> list[RealSequence]:
    grouped: dict[tuple[str, str, str], list] = {}
    for window in windows:
        if dataset == "cwru":
            name = window.recording
            context = window.rpm
            label = "normal" if window.fault_location == "none" else "fault"
        else:
            name = window.run_name
            context = window.operating_condition
            label = bearing_code_label(window.bearing_code)
            label = "normal" if label == "normal" else "fault"
        grouped.setdefault((name, context, label), []).append(window)
    sequences = []
    for (name, context, label), items in sorted(grouped.items()):
        items = sorted(items, key=lambda item: item.start)
        features = np.asarray([time_features(item.signal) for item in items])
        sequences.append(RealSequence(name, context, label, features))
    return sequences


def source_slice(sequence: RealSequence, mean: np.ndarray, scale: np.ndarray, part: str) -> Episode:
    split = max(2, int(len(sequence.features) * 0.6))
    selected = sequence.features[:split] if part == "train" else sequence.features[split:]
    normalized = (selected - mean) / scale
    length = len(normalized)
    return Episode(
        entity_id="bearing",
        context_id=sequence.context_id,
        session_id=f"{sequence.name}-{part}",
        observations=normalized,
        actions=np.zeros((length, 0)),
        health=np.ones_like(normalized),
        deviation=np.zeros(length, dtype=bool),
        split=part,
    )


def target_episode(
    sequence: RealSequence,
    mean: np.ndarray,
    scale: np.ndarray,
    session_suffix: str,
) -> Episode:
    normalized = (sequence.features - mean) / scale
    length = len(normalized)
    return Episode(
        entity_id="bearing",
        context_id=sequence.context_id,
        session_id=f"{sequence.name}-{session_suffix}",
        observations=normalized,
        actions=np.zeros((length, 0)),
        health=np.ones_like(normalized),
        deviation=np.full(length, sequence.label == "fault", dtype=bool),
        split="target",
        adaptation_steps=max(2, length // 2) if sequence.label == "normal" else 0,
    )


def fit_normal_shared(
    sequences: list[RealSequence],
) -> tuple[EventPredictiveMemory, np.ndarray, np.ndarray, list[Episode], list[Episode]]:
    train_raw = np.concatenate([sequence.features[: max(2, int(len(sequence.features) * 0.6))] for sequence in sequences])
    mean = train_raw.mean(axis=0)
    scale = np.maximum(train_raw.std(axis=0), 1e-6)
    train = [source_slice(sequence, mean, scale, "train") for sequence in sequences]
    calibration = [source_slice(sequence, mean, scale, "calibration") for sequence in sequences]
    core = EventPredictiveMemory(train_raw.shape[1], action_dimensions=0, action_taps=1)
    features, targets, health = collect_features(core, train, "real-shared")
    core.shared_weights, core.shared_variance, _ = fit_ridge(features, targets, health)
    core.shared_updates = 8
    contexts = sorted({sequence.context_id for sequence in sequences})
    for context in contexts:
        episodes = [item for item in train if item.context_id == context]
        features, targets, health = collect_features(core, episodes, "real-adapter")
        residual = targets - features @ core.shared_weights
        weights, variance, _ = fit_ridge(features, residual, health)
        core.open("bearing", context, "real-adapter-fit")
        core.adapters[("bearing", context)].weights = weights
        core.adapters[("bearing", context)].residual_variance = variance
    return core, mean, scale, train, calibration


def score_core(
    core: EventPredictiveMemory,
    episodes: list[Episode],
    *,
    threshold: float | None,
    adapt_normal: bool,
) -> dict:
    squared = 0.0
    count = 0
    surprises: list[float] = []
    labels: list[bool] = []
    normal_alarms = 0
    normal_count = 0
    detected_faults = 0
    fault_count = 0
    updates = 0
    eligible = 0
    normal_squared = 0.0
    normal_error_count = 0
    for episode in episodes:
        for index, observed in enumerate(episode.observations):
            learn = bool(
                adapt_normal
                and not episode.deviation[index]
                and index < episode.adaptation_steps
            )
            report = core.observe(
                episode.entity_id,
                observed,
                action=episode.actions[index],
                context_id=episode.context_id,
                session_id=episode.session_id,
                sensor_health=episode.health[index],
                learn=learn,
            )
            updates += int(report.update_applied)
            eligible += int(learn)
            if report.warmup or learn:
                continue
            if adapt_normal and not episode.deviation[index] and index < episode.adaptation_steps:
                continue
            residual = observed - report.predicted
            squared += float(residual @ residual)
            count += len(residual)
            surprises.append(report.surprise)
            labels.append(bool(episode.deviation[index]))
            if episode.deviation[index]:
                fault_count += 1
                detected_faults += int(threshold is not None and report.surprise > threshold)
            else:
                normal_squared += float(residual @ residual)
                normal_error_count += len(residual)
                normal_count += 1
                normal_alarms += int(threshold is not None and report.surprise > threshold)
    false_alarm = normal_alarms / max(normal_count, 1)
    missed = 1.0 - detected_faults / max(fault_count, 1)
    return {
        "transitions": len(surprises),
        "normal_transitions": normal_count,
        "fault_transitions": fault_count,
        "rmse_all": float(np.sqrt(squared / max(count, 1))),
        "normal_rmse": float(np.sqrt(normal_squared / max(normal_error_count, 1))),
        "false_alarm_rate": false_alarm,
        "missed_fault_rate": missed,
        "balanced_accuracy": 0.5 * ((1.0 - false_alarm) + (1.0 - missed)),
        "surprise_mean": float(np.mean(surprises)) if surprises else 0.0,
        "learning_updates": updates,
        "eligible_learning_observations": eligible,
        "update_frequency": updates / max(eligible, 1),
    }


def score_persistence(
    calibration: list[Episode],
    targets: list[Episode],
) -> dict:
    def scores(episodes: list[Episode]) -> tuple[list[float], list[np.ndarray], list[bool]]:
        surprises: list[float] = []
        residuals: list[np.ndarray] = []
        labels: list[bool] = []
        for episode in episodes:
            previous = None
            for index, observed in enumerate(episode.observations):
                if previous is not None:
                    residual = observed - previous
                    residuals.append(residual)
                    surprises.append(float(np.sqrt(np.mean(residual**2))))
                    labels.append(bool(episode.deviation[index]))
                previous = observed
        return surprises, residuals, labels

    _calibration_surprise, calibration_residuals, _ = scores(calibration)
    scale = np.maximum(np.sqrt(np.mean(np.asarray(calibration_residuals) ** 2, axis=0)), 1e-6)
    calibration_standardized = [
        float(np.sqrt(np.mean((residual / scale) ** 2)))
        for residual in calibration_residuals
    ]
    threshold = float(np.quantile(calibration_standardized, 0.95))
    _, target_residuals, labels = scores(targets)
    surprises = [float(np.sqrt(np.mean((residual / scale) ** 2))) for residual in target_residuals]
    normal = [not label for label in labels]
    false_alarm = float(np.mean([score > threshold for score, is_normal in zip(surprises, normal) if is_normal]))
    fault_scores = [score for score, label in zip(surprises, labels) if label]
    missed = float(np.mean([score <= threshold for score in fault_scores])) if fault_scores else 1.0
    return {
        "threshold_normal_surprise_p95": threshold,
        "false_alarm_rate": false_alarm,
        "missed_fault_rate": missed,
        "balanced_accuracy": 0.5 * ((1.0 - false_alarm) + (1.0 - missed)),
        "normal_rmse": float(np.sqrt(np.mean([
            residual @ residual / len(residual)
            for residual, is_normal in zip(target_residuals, normal)
            if is_normal
        ]))),
    }


def validate_dataset(sequences: list[RealSequence], source_contexts: set[str]) -> dict:
    source = [
        sequence
        for sequence in sequences
        if sequence.label == "normal" and sequence.context_id in source_contexts
    ]
    target = [sequence for sequence in sequences if sequence.context_id not in source_contexts]
    if not source or not target:
        raise ValueError("Real-data split has no source or target sequences")
    core, mean, scale, _train, calibration = fit_normal_shared(source)
    calibration_scores = score_core(core, calibration, threshold=None, adapt_normal=False)
    calibration_surprises: list[float] = []
    for episode in calibration:
        for index, observed in enumerate(episode.observations):
            report = core.observe(
                episode.entity_id,
                observed,
                action=episode.actions[index],
                context_id=episode.context_id,
                session_id=f"{episode.session_id}-threshold",
                sensor_health=episode.health[index],
            )
            if not report.warmup:
                calibration_surprises.append(report.surprise)
    threshold = float(np.quantile(calibration_surprises, 0.95))
    direct_targets = [
        target_episode(sequence, mean, scale, "direct") for sequence in target
    ]
    adapted_targets = [
        target_episode(sequence, mean, scale, "adapted") for sequence in target
    ]
    direct = score_core(core, direct_targets, threshold=threshold, adapt_normal=False)
    adapted_core = copy.deepcopy(core)
    # Normal recordings are processed first; no fault sequence ever enables learning.
    adapted_targets = sorted(adapted_targets, key=lambda item: bool(item.deviation[0]))
    adapted = score_core(adapted_core, adapted_targets, threshold=threshold, adapt_normal=True)
    persistence = score_persistence(calibration, direct_targets)
    return {
        "source_contexts": sorted(source_contexts),
        "source_normal_recordings": len(source),
        "target_recordings": len(target),
        "target_normal_recordings": sum(sequence.label == "normal" for sequence in target),
        "target_fault_recordings": sum(sequence.label == "fault" for sequence in target),
        "feature_dimensions": int(core.dimensions),
        "normalization": "source training windows only",
        "calibration": calibration_scores,
        "threshold_normal_surprise_p95": threshold,
        "p7_direct_shared_transfer": direct,
        "p7_normal_only_adaptation": adapted,
        "persistence": persistence,
        "transfer_contract": (
            "Shared readout and source residual variance transfer to a zero residual adapter; "
            "target sessions reset transient state. Adaptation uses first-half normal target "
            "recordings only and never uses fault labels or fault sequences for learning."
        ),
        "action_effect_prediction": "not_evaluated_passive_recordings",
    }


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwru-root", required=True)
    parser.add_argument("--paderborn-root", required=True)
    parser.add_argument("--output", default="reports/p7/real.json")
    parser.add_argument("--dataset", choices=["cwru", "paderborn", "both"], default="both")
    args = parser.parse_args()
    report = {
        "schema": "machinepulse.p7-real-validation",
        "version": 1,
        "fault_labels_used_for_normal_training": False,
        "passive_data_causal_evidence": False,
        "datasets": {},
    }
    if args.dataset in ("cwru", "both"):
        windows = load_cwru_windows(
            args.cwru_root,
            channel="DE",
            fault_sizes=(7, 14, 21),
            window_samples=4096,
            stride_samples=4096,
        )
        sequences = grouped_sequences(windows, "cwru")
        report["datasets"]["cwru"] = validate_dataset(sequences, {"1772", "1797"})
        report["datasets"]["cwru"]["recording_identity_note"] = (
            "Target RPM recordings are disjoint from source normal recordings."
        )
    if args.dataset in ("paderborn", "both"):
        windows = load_paderborn_windows(
            args.paderborn_root,
            channel="vibration",
            window_samples=4096,
            stride_samples=4096,
        )
        sequences = grouped_sequences(windows, "paderborn")
        report["datasets"]["paderborn"] = validate_dataset(
            sequences,
            {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04"},
        )
        report["datasets"]["paderborn"]["recording_identity_note"] = (
            "K001 occurs in source and target conditions: this is condition transfer, "
            "not independent-bearing validation."
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output.resolve()}")
    return report


if __name__ == "__main__":
    main()
