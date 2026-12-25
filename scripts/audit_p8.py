"""Independent P8 artifact, state, leakage, resource, and numerical audit."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
from neurocore import EventPredictiveMemory, Q16P8Reference, ReliableDeviationMonitor

from machinepulse.industrial.p7_benchmark import make_synthetic_episodes, rollout
from machinepulse.industrial.p8_candidates import build_p8_models

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "p8"
TARGETS = {
    "false_alarm_rate": ("lt", 0.05),
    "missed_deviation_rate": ("lt", 0.40),
    "calibration_coverage_error": ("lt", 0.10),
    "h8_rmse": ("le", 0.11714182897),
    "update_frequency": ("le", 0.40),
    "unseen_rmse": ("le", 0.0615401838),
    "retention_rmse": ("le", 0.0390750465),
}


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def close(left: float, right: float, tolerance: float = 1e-12) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=tolerance)


def independent_aggregates(final: dict) -> dict:
    expected_seeds = [1009, 20011, 30017, 40009, 50021]
    assert final["configuration"]["seeds"] == expected_seeds
    assert final["configuration"]["length"] == 512
    assert final["configuration"]["test_labels_used_for_training_calibration_or_thresholds"] is False
    output = {}
    for name, reported in final["aggregates"].items():
        rows = [row for row in final["results"] if row["model"] == name]
        assert [row["seed"] for row in rows] == expected_seeds
        recomputed = {}
        for metric, (operator, target) in TARGETS.items():
            value = float(np.mean([row["summary"][metric] for row in rows]))
            assert close(value, reported[metric])
            passed = value < target if operator == "lt" else value <= target
            assert passed == reported["acceptance_checks"][metric]["pass"]
            recomputed[metric] = {"value": value, "target": target, "pass": passed}
        normal_count = sum(row["summary"]["normal_count"] for row in rows)
        deviation_count = sum(row["summary"]["deviation_count"] for row in rows)
        pooled_fa = sum(
            row["summary"]["false_alarm_rate"] * row["summary"]["normal_count"] for row in rows
        ) / normal_count
        pooled_missed = sum(
            row["summary"]["missed_deviation_rate"] * row["summary"]["deviation_count"] for row in rows
        ) / deviation_count
        assert close(pooled_fa, reported["pooled_false_alarm_rate"])
        assert close(pooled_missed, reported["pooled_missed_deviation_rate"])
        resources = [row["reference_resources_before_expanded"] for row in rows]
        resource_pass = all(
            row["combined_array_payload_bytes"] <= 16 * 1024
            and row["prediction_multiply_adds"] <= 90
            for row in resources
        )
        assert resource_pass == reported["resource_budget_pass"]
        assert reported["all_primary_targets_pass"] == all(
            item["pass"] for item in recomputed.values()
        )
        recomputed["all_primary_targets_pass"] = reported["all_primary_targets_pass"]
        recomputed["resource_budget_pass"] = resource_pass
        recomputed["max_reference_combined_bytes"] = max(
            row["combined_array_payload_bytes"] for row in resources
        )
        recomputed["max_expanded_combined_bytes"] = max(
            row["resources"]["combined_array_payload_bytes"] for row in rows
        )
        recomputed["max_prediction_macs"] = max(row["prediction_multiply_adds"] for row in resources)
        output[name] = recomputed
    assert not any(row["all_primary_targets_pass"] for row in output.values())
    return output


def fitted_model(name: str = "p8_aux_conformal", length: int = 48):
    splits = make_synthetic_episodes(1, length=length)
    model = build_p8_models()[name]
    model.fit_shared(splits["train"])
    model.fit_adapters(splits["train"])
    model.calibrate(splits["calibration"])
    return splits, model


def state_and_leakage_audit() -> dict:
    splits, model = fitted_model()
    episode = splits["novel"][0]
    for index in range(8):
        model.observe(episode, index)
    expected_model = copy.deepcopy(model)
    expected = expected_model.observe(episode, 8).predicted
    squared, _ = rollout(model, episode, 8, horizon=2)
    residual = (episode.observations[8] - expected) * episode.health[8]
    rollout_error = abs(float(squared[0]) - float(residual @ residual))
    assert rollout_error <= 1e-12

    calibration_rejected = False
    contaminated = copy.deepcopy(splits["calibration"][0])
    contaminated.deviation[0] = True
    try:
        model.calibrate([contaminated])
    except ValueError:
        calibration_rejected = True
    assert calibration_rejected

    episode = copy.deepcopy(splits["deviation"][0])
    episode.adaptation_steps = len(episode.observations)
    onset = int(len(episode.observations) * 0.55)
    for index in range(onset):
        model.observe(episode, index, learn=False)
    before_shared = model.physical.circuit.shared_weights.copy()
    before_weights = {
        key: adapter.weights.copy() for key, adapter in model.physical.circuit.adapters.items()
    }
    before_variance = {
        key: adapter.residual_variance.copy() for key, adapter in model.physical.circuit.adapters.items()
    }
    before_quantile = model.monitor.interval_quantile.copy()
    before_scale = model.monitor.global_scale.copy()
    before_threshold = model.monitor.threshold
    authorizations = []
    for index in range(onset, len(episode.observations)):
        model.observe(episode, index, learn=True)
        assert model.last_decision is not None
        authorizations.append(model.last_decision.learning_authorized)
    assert not any(authorizations)
    np.testing.assert_array_equal(model.physical.circuit.shared_weights, before_shared)
    np.testing.assert_array_equal(model.monitor.interval_quantile, before_quantile)
    np.testing.assert_array_equal(model.monitor.global_scale, before_scale)
    assert model.monitor.threshold == before_threshold
    for key, weights in before_weights.items():
        np.testing.assert_array_equal(model.physical.circuit.adapters[key].weights, weights)
        np.testing.assert_array_equal(
            model.physical.circuit.adapters[key].residual_variance, before_variance[key]
        )

    novel = splits["novel"][0]
    monitor = model.monitor
    for index in range(2):
        physical = model.observe(novel, index).predicted
        monitor_decision = model.last_decision
        assert monitor_decision is not None
    checkpoint = json.loads(json.dumps(monitor.checkpoint(), sort_keys=True))
    restored = ReliableDeviationMonitor(2)
    restored.restore(checkpoint)
    # Supply an external physical prediction so this monitor-only comparison does
    # not advance the application monitor before the original/restored probes.
    physical = 0.5 * novel.observations[2]
    arguments = {
        "entity_id": novel.entity_id,
        "context_id": novel.context_id,
        "session_id": novel.session_id,
        "observed": novel.observations[2],
        "physical_predicted": physical,
        "sensor_health": novel.health[2],
        "learning_requested": False,
    }
    original_decision = monitor.observe(**arguments)
    restored_decision = restored.observe(**arguments)
    np.testing.assert_array_equal(original_decision.auxiliary_predicted, restored_decision.auxiliary_predicted)
    np.testing.assert_array_equal(original_decision.interval_half_width, restored_decision.interval_half_width)
    assert original_decision.evidence == restored_decision.evidence
    assert original_decision.alarm == restored_decision.alarm
    assert original_decision.abstain == restored_decision.abstain

    return {
        "rollout_initialization_max_abs_squared_error_difference": rollout_error,
        "fault_episode_calibration_rejected": calibration_rejected,
        "fault_segment_learning_requests": len(authorizations),
        "fault_segment_learning_authorizations": sum(authorizations),
        "fault_segment_shared_weights_unchanged": True,
        "fault_segment_adapter_weights_and_variance_unchanged": True,
        "fault_segment_monitor_calibration_unchanged": True,
        "json_checkpoint_next_step_exact_match": True,
        "transient_session_state_may_change_during_faults": True,
    }


def random_model_q16_stress() -> dict:
    rng = np.random.default_rng(81)
    core = EventPredictiveMemory(2, action_dimensions=2, action_taps=3)
    core.shared_weights = rng.normal(0, 0.04, (15, 2))
    core.shared_variance = np.array([0.01, 0.02])
    core.open("entity", "context", "session")
    adapter = core.adapters[("entity", "context")]
    adapter.weights = rng.normal(0, 0.01, (15, 2))
    adapter.residual_variance = np.array([0.01, 0.02])
    records = []
    previous = np.zeros(2)
    for index in range(80):
        observed = rng.normal(0, 0.1, 2)
        records.append({
            "entity_id": "entity", "context_id": "context", "session_id": "calibration",
            "observed": observed, "physical_predicted": np.zeros(2),
            "persistence_predicted": previous, "health": np.ones(2), "index": index,
        })
        previous = observed
    monitor = ReliableDeviationMonitor(2, physical_weight=0.25)
    monitor.fit(records)
    from neurocore import PortableP8Reference

    reference = PortableP8Reference.from_event_memory(core, "entity", "context", "session", monitor)
    fixed = Q16P8Reference(
        core.shared_weights + adapter.weights,
        adapter.residual_variance,
        monitor.global_scale,
        monitor.interval_quantile,
        monitor.threshold,
        shared_weights=core.shared_weights,
    )
    rng = np.random.default_rng(83)
    maximum = 0.0
    first_update_mismatch = None
    for index in range(2000):
        observed = np.clip(rng.normal(0, 0.25, 2), -3, 3)
        action = rng.uniform(-1, 1, 2)
        health = np.ones(2)
        if index % 97 in (10, 11, 12):
            health[index % 2] = 0
        expected = reference.observe(observed, action, health, learn=True)
        actual = fixed.observe(observed, action, health, learn=True)
        maximum = max(maximum, float(np.max(np.abs(expected.physical_predicted - actual.physical_predicted))))
        if first_update_mismatch is None and expected.update_applied != actual.update_applied:
            first_update_mismatch = index
    return {
        "steps": 2000,
        "max_abs_prediction_error": maximum,
        "target": 0.005,
        "target_pass": maximum <= 0.005,
        "first_update_decision_mismatch_zero_based_step": first_update_mismatch,
        "saturations": fixed.saturations,
        "int64_overflows": fixed.int64_overflows,
        "finite_state": bool(np.all(np.isfinite(fixed.weights))),
        "interpretation": "Deliberate adverse random-model probe; failure is retained and not generalized to the trained conservative probe.",
    }


def real_and_numerical_audit(real: dict, numerics: dict) -> dict:
    cwru = real["datasets"]["cwru"]
    paderborn = real["datasets"]["paderborn"]
    assert cwru["p8"]["identity_audit"]["source_target_recording_overlap"] == []
    assert paderborn["p8"]["identity_audit"]["source_target_recording_overlap"] == []
    assert cwru["p8"]["identity_audit"]["bearing_identity_available"] is False
    assert cwru["p8"]["independent_bearing_validation"] is None
    assert paderborn["p8"]["identity_audit"]["source_target_bearing_overlap"] == ["K001"]
    assert paderborn["p8"]["independent_bearing_validation"] is False
    assert close(
        cwru["p8"]["candidates"]["context_calibration_only"]["balanced_accuracy"],
        0.9915254237288136,
    )
    assert close(
        paderborn["p8"]["candidates"]["context_calibration_only"]["balanced_accuracy"],
        0.9771344012674383,
    )
    assert numerics["host_c"]["float64_max_abs_prediction_error_vs_scalar_python"] <= 1e-12
    assert numerics["python"]["q16_max_abs_prediction_error"] <= 0.005
    assert numerics["python"]["q16_saturations"] == 0
    assert numerics["python"]["q16_int64_overflows"] == 0
    assert numerics["python"]["q16_update_decision_mismatches"] == 0
    assert numerics["configuration"]["cross_compiled_firmware"] is False
    assert numerics["configuration"]["physical_hardware_execution"] is False
    assert numerics["configuration"]["energy"] == "not_measured"
    return {
        "recording_disjoint_source_target": True,
        "cwru_independent_bearing_validation": None,
        "paderborn_independent_bearing_validation": False,
        "cached_real_health_masks": "target_episode constructs all-ones masks; corrected missing-health filter does not alter cached values",
        "context_only_reproduction_confirmed": True,
        "passive_data_causal_evidence": False,
        "trained_float64_host_contract_pass": True,
        "trained_q16_contract_pass": True,
        "cross_compiled_firmware": False,
        "physical_hardware_execution": False,
        "energy": "not_measured",
    }


def main() -> dict:
    final = load("synthetic_final.json")
    aggregates = independent_aggregates(final)
    conservative = [row for row in final["results"] if row["model"] == "p8_aux_conservative"]
    scenarios = list(conservative[0]["expanded"])
    expanded = {}
    for scenario in scenarios:
        expanded[scenario] = {}
        for metric in ("false_alarm_rate", "missed_deviation_rate", "calibration_coverage_error"):
            values = [row["expanded"][scenario][metric] for row in conservative]
            expanded[scenario][metric] = (
                float(np.mean(values)) if values[0] is not None else None
            )
    matched_false_alarm = {}
    for name in final["aggregates"]:
        rows = [row for row in final["results"] if row["model"] == name]
        matched_false_alarm[name] = []
        for target in (0.01, 0.025, 0.05, 0.10):
            points = [
                next(point for point in row["summary"]["matched_false_alarm_posthoc"]
                     if point["requested_false_alarm"] == target)
                for row in rows
            ]
            matched_false_alarm[name].append({
                "requested_false_alarm": target,
                "mean_observed_false_alarm": float(np.mean([
                    point["observed_false_alarm"] for point in points
                ])),
                "mean_missed_deviation_rate": float(np.mean([
                    point["missed_deviation_rate"] for point in points
                ])),
                "note": "Post-hoc descriptive operating point, not threshold tuning or candidate selection.",
            })
    report = {
        "schema": "machinepulse.p8-independent-audit",
        "version": 1,
        "decision": "Redesign",
        "decision_basis": "No candidate passed every frozen primary criterion; no unstable/leaking candidate was advanced.",
        "final_aggregates_recomputed": aggregates,
        "conservative_expanded_means": expanded,
        "matched_false_alarm_means": matched_false_alarm,
        "state_and_leakage": state_and_leakage_audit(),
        "real_and_numerical": real_and_numerical_audit(load("real.json"), load("numerics.json")),
        "random_model_q16_stress": random_model_q16_stress(),
        "corrected_findings": [
            {
                "finding": "Real-data interval coverage included missing channels and all-missing samples could enter counts.",
                "impact_on_cached_results": "None: cached real target episodes use all-ones health masks.",
                "correction": "Filter coverage to healthy channels and abstain all-missing samples; regression added and real artifacts regenerated.",
            }
        ],
        "unsupported_claims_explicitly_rejected": [
            "independent-bearing validation",
            "causal action effects from passive recordings",
            "cross-compiled firmware",
            "physical MCU/FPGA execution",
            "physical-device latency or energy",
            "medical or physical safety",
        ],
    }
    output = REPORTS / "independent_audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": report["decision"],
        "candidates_recomputed": len(aggregates),
        "state_and_leakage": report["state_and_leakage"],
        "random_model_q16_stress": report["random_model_q16_stress"],
        "output": str(output),
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
