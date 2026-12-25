from __future__ import annotations

import numpy as np
from neurocore import EventPredictiveMemory, ReliableDeviationMonitor

from machinepulse.industrial.experiment_p7_real import RealSequence
from machinepulse.industrial.p7_benchmark import Episode
from machinepulse.industrial.p8_real import run_real_dataset, score_monitor, validate_p8_dataset


def synthetic_sequences() -> list[RealSequence]:
    rng = np.random.default_rng(812)
    output = []
    for condition in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"):
        for bearing, label in (("K001", "normal"), ("KI01", "fault")):
            for run in range(2):
                base = np.cumsum(rng.normal(0, 0.02, (36, 6)), axis=0)
                if label == "fault":
                    base += np.linspace(0.5, 1.0, 36)[:, None]
                output.append(RealSequence(
                    name=f"{condition}_{bearing}_{run}",
                    context_id=condition,
                    label=label,
                    features=base,
                ))
    return output


def test_real_identity_and_adaptation_contract() -> None:
    report = validate_p8_dataset(
        synthetic_sequences(), {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04"}
    )
    identity = report["identity_audit"]
    assert identity["source_target_recording_overlap"] == []
    assert identity["source_target_bearing_overlap"] == ["K001"]
    assert not identity["independent_bearing_validation"]
    assert not report["passive_data_causal_evidence"]
    assert set(report["candidates"]) == {
        "context_calibration_only", "aux_conservative_context", "aux_sensitive_context",
        "aux_conformal_context", "normal_weight_adaptation_fair", "selective_weight_adaptation",
    }
    for result in report["candidates"].values():
        assert result["normal_transitions"] > 0
        assert result["fault_transitions"] > 0
        assert 0 <= result["false_alarm_rate"] <= 1
        assert 0 <= result["missed_fault_rate"] <= 1


def test_original_p7_controls_remain_in_real_report() -> None:
    report = run_real_dataset(
        synthetic_sequences(), {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04"}
    )
    assert "p7_direct_shared_transfer" in report["p7_controls"]
    assert "persistence" in report["p7_controls"]
    assert "candidates" in report["p8"]


def test_real_coverage_excludes_missing_channels_and_all_missing_samples() -> None:
    core = EventPredictiveMemory(2, action_dimensions=0, action_taps=1)
    monitor = ReliableDeviationMonitor(2)
    monitor.fit([
        {
            "entity_id": "bearing", "context_id": "context", "session_id": "calibration",
            "observed": np.zeros(2), "physical_predicted": np.zeros(2),
            "persistence_predicted": np.zeros(2), "health": np.ones(2),
        }
        for _ in range(4)
    ])
    episode = Episode(
        entity_id="bearing", context_id="context", session_id="missing-regression",
        observations=np.asarray([[0.0, 0.0], [1e6, 1.0], [1e6, 1e6]]),
        actions=np.zeros((3, 0)),
        health=np.asarray([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]),
        deviation=np.zeros(3, dtype=bool), split="target",
    )
    result = score_monitor(core, monitor, [episode], learn_normal=False)
    assert result["normal_transitions"] == 1
    assert result["normal_auxiliary_interval_95_coverage"] == 0.0
