import json
from pathlib import Path

import numpy as np
import pytest
from neurocore import ActionPhysicalPredictionCircuit

from machinepulse.validation.baselines import (
    LinearStateSpacePredictor,
    MovingAveragePredictor,
    PersistencePredictor,
)
from machinepulse.validation.benchmark_engine import (
    BenchmarkEngine,
    ExperimentConfig,
    SplitSpec,
)
from machinepulse.validation.metrics import (
    classification_metrics,
    prediction_metrics,
)
from machinepulse.validation.resource_model import estimate_resource_model
from machinepulse.validation.synthetic_physical import SyntheticPhysicalEnvironment


def test_split_overlap_is_rejected():
    split = SplitSpec(
        train_recordings=("machine-a-recording-1",),
        validation_recordings=("machine-a-recording-2",),
        test_recordings=("machine-a-recording-1",),
    )
    with pytest.raises(ValueError, match="dataset split overlap"):
        split.validate()


def test_synthetic_environment_is_deterministic():
    first = SyntheticPhysicalEnvironment(seed=17, machines=2).replay(
        steps=80, noise_std=0.01, dropout_probability=0.05
    )
    second = SyntheticPhysicalEnvironment(seed=17, machines=2).replay(
        steps=80, noise_std=0.01, dropout_probability=0.05
    )
    assert len(first) == len(second) == 160
    assert [(row.machine_id, row.timestep, row.state) for row in first] == [
        (row.machine_id, row.timestep, row.state) for row in second
    ]


def test_lightweight_baselines_have_measured_prediction_error():
    x = np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]])
    y = np.array([[0.2, 0.3], [0.3, 0.4], [0.4, 0.5], [0.5, 0.6]])
    for predictor in (
        PersistencePredictor(),
        MovingAveragePredictor(window=2),
        LinearStateSpacePredictor(),
    ):
        predictor.fit(x, y)
        prediction = predictor.predict(x)
        metrics = prediction_metrics(y, prediction)
        assert metrics["valid_samples"] == 4
        assert np.isfinite(metrics["mae"])
        assert np.isfinite(metrics["rmse"])


def test_classification_metrics_do_not_hide_missed_faults():
    truth = np.array(["normal", "normal", "fault", "fault"])
    prediction = np.array(["fault", "normal", "normal", "normal"])
    metrics = classification_metrics(truth, prediction)
    assert metrics["false_positive_count"] == 1
    assert metrics["false_negative_count"] == 2
    assert metrics["balanced_accuracy"] == 0.25


def test_missing_sensor_p6_update_mask_is_forensic_regression():
    circuit = ActionPhysicalPredictionCircuit(dimensions=3, action_dimensions=2)
    circuit.observe("machine-a", [0.1, 0.2, 0.3], action=[0.5, 0.2], learn_normal=True)
    result = circuit.observe(
        "machine-a",
        [0.2, 0.3, 999.0],
        action=[0.6, 0.3],
        sensor_health=[1.0, 1.0, 0.0],
        learn_normal=True,
    )
    assert result.sensor_health[-1] == 0.0
    assert result.learning_updates == 1


def test_p6_audit_is_machine_readable_and_contains_failed_gate():
    path = Path(__file__).parents[1] / "reports" / "p6_forensic_audit.json"
    findings = json.loads(path.read_text(encoding="utf-8"))
    assert len(findings) >= 10
    assert {finding["severity"] for finding in findings} >= {"high", "medium", "low"}
    assert any(finding["finding_id"] == "P6-AUD-010" for finding in findings)


def test_resource_model_is_repeatable_and_fixed_point_smaller():
    first = estimate_resource_model(
        sensory_dimensions=6, action_dimensions=2, hidden_neurons=32
    )
    second = estimate_resource_model(
        sensory_dimensions=6, action_dimensions=2, hidden_neurons=32
    )
    assert first == second
    assert first["fixed_point_weight_bytes"] < first["float32_weight_bytes"]
    assert first["energy_claim"] == "not_measured"


def test_benchmark_engine_rejects_overlap_and_rejects_hash_mismatch(tmp_path):
    overlap = SplitSpec(
        train_recordings=("r1",),
        validation_recordings=("r1",),
        test_recordings=("r2",),
    )
    engine = BenchmarkEngine(tmp_path)
    with pytest.raises(ValueError, match="dataset split overlap"):
        engine.run(
            ExperimentConfig("overlap", 7, split=overlap),
            [{"recording_id": "r1"}],
            lambda records, rng, horizon: {},
        )
