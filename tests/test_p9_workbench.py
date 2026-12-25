import json

from machinepulse.cli import main
from machinepulse.workbench import (
    ExperimentConfig,
    ExperimentStore,
    LifecycleRecord,
    LifecycleStatus,
    OperatingContext,
    OperatingContextEngine,
    P9Simulation,
    reproducible_baseline,
)
from machinepulse.workbench.diagnostic_explanation import DiagnosticExplanation


def test_operating_context_is_explicit_and_transitional():
    engine = OperatingContextEngine()
    startup = engine.transition(
        "motor-a", 1_000_000_000, speed=5.0, load=0.2
    )
    normal = engine.transition(
        "motor-a", 2_000_000_000, speed=1800.0, load=0.5
    )
    assert startup.current == OperatingContext.STARTUP
    assert normal.previous == OperatingContext.STARTUP
    assert normal.current == OperatingContext.NORMAL


def test_lifecycle_record_is_explicit():
    record = LifecycleRecord(
        "motor-a",
        1_000_000_000,
        LifecycleStatus.ACTIVE,
        "commissioned",
        True,
    )
    assert record.status == LifecycleStatus.ACTIVE
    assert record.verified


def test_p9_simulation_is_deterministic_and_labeled():
    first = P9Simulation(seed=17).replay(
        scenario="sudden_fault", steps=300
    )
    second = P9Simulation(seed=17).replay(
        scenario="sudden_fault", steps=300
    )
    assert [(row.speed_rpm, row.ground_truth) for row in first] == [
        (row.speed_rpm, row.ground_truth) for row in second
    ]
    assert any(row.ground_truth == "fault" for row in first)


def test_experiment_store_persists_created_and_completed(tmp_path):
    store = ExperimentStore(tmp_path / "experiments.db")
    config = ExperimentConfig(
        "exp-1", "synthetic", "motor-a", 17, "moving_average",
        "1.0", {"window": 5}, {"feature": "vibration"},
        {"train": "first_half", "test": "second_half", "overlap": False},
    )
    store.create(config)
    store.complete("exp-1", {"mae": 0.1})
    row = store.connection.execute(
        "SELECT status FROM experiments WHERE experiment_id='exp-1'"
    ).fetchone()
    assert row["status"] == "completed"
    store.close()


def test_reproducible_baseline_runs_on_p9_frames():
    frames = P9Simulation(seed=17).replay(scenario="healthy", steps=300)
    result = reproducible_baseline(frames, seed=17)
    assert result["split"]["train"] == 150
    assert result["persistence_mae"] >= 0
    assert result["moving_average_mae"] >= 0


def test_diagnostic_explanation_separates_hypothesis_from_fault():
    explanation = DiagnosticExplanation(
        equipment_id="motor-a",
        timestamp_ns=1,
        model_name="baseline",
        model_version="1",
        state="suspicious",
        confidence=0.4,
        uncertainty="high",
        evidence=("high_crest",),
        sensor_health={"vibration": 1.0},
        limitations=("synthetic evidence",),
        recommended_action="human_review",
        neural_shadow=True,
    )
    assert explanation.recommended_action == "human_review"
    assert explanation.neural_shadow


def test_p9_cli_demo_exports_report(tmp_path):
    output = tmp_path / "p9"
    main([
        "p9-demo",
        "--equipment-id", "motor-p9-test",
        "--scenario", "sudden_fault",
        "--seed", "17",
        "--steps", "300",
        "--sqlite", str(tmp_path / "p9.db"),
        "--output", str(output),
    ])
    assert (output / "p9-experiment.json").exists()
    assert (output / "p9-experiment.md").exists()
    payload = json.loads((output / "p9-experiment.json").read_text(encoding="utf-8"))
    assert payload["source"] == "deterministic_simulation"
