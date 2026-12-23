from machinepulse.experiments import run_experiment, run_suite


def test_normal_experiment_has_no_fault_diagnostic_accuracy():
    result = run_experiment("normal", 1)
    assert result["samples"] == 60
    assert result["diagnostic_accuracy"] is None
    assert result["missed_fault_rate"] is None


def test_fault_experiment_measures_neural_accuracy_and_coverage():
    result = run_experiment("sensor_dropout", 1)
    assert 0.0 <= result["diagnostic_accuracy"] <= 1.0
    assert 0.0 <= result["neural_decision_coverage"] <= 1.0


def test_small_suite_preserves_seed_and_scenario_metadata():
    report = run_suite(seeds=(1, 2), scenarios=("normal", "sensor_dropout"))
    assert report["seeds"] == [1, 2]
    assert report["scenarios"] == ["normal", "sensor_dropout"]
    assert len(report["runs"]) == 4
    assert report["training"] == "none"
