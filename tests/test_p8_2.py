from __future__ import annotations

import numpy as np

from machinepulse.industrial.p8_2_information import (
    evaluate,
    fit_identified,
    fit_scales,
    make_splits,
)
from machinepulse.industrial.p8_2_observability import matrix_report


def test_information_jacobians_expose_nullspace_and_additional_information() -> None:
    state = np.linspace(0.2, 0.9, 32)
    residual = np.column_stack([0.3 * state, 0.6 * state, np.full(32, 0.2)])
    load = np.tile([1.0, 0.0, 0.0], (32, 1))
    reference = np.tile([0.0, 0.0, 1.0], (32, 1))
    observation = matrix_report(residual)
    with_load = matrix_report(np.vstack([residual, load]))
    reference_only = matrix_report(np.vstack([residual, reference]))
    complete = matrix_report(np.vstack([residual, load, reference]))
    assert observation["numerical_rank"] == 2
    assert reference_only["numerical_rank"] == 2
    assert with_load["numerical_rank"] == 3
    assert complete["numerical_rank"] == 3
    assert complete["condition_number"] < with_load["condition_number"]


def test_abstained_fault_is_counted_as_missed() -> None:
    calibration = [{
        "entity": "entity", "session": "calibration", "index": 3,
        "deviation": False, "physical": np.ones(2), "sensor": None,
    }]
    scales = fit_scales(calibration)
    fault = [{
        "entity": "entity", "session": "fault", "index": 3,
        "deviation": True, "physical": None, "sensor": None,
    }]
    _threshold, result = evaluate((calibration, scales), {"fault": fault}, 1.0)
    assert result["fault"]["missed"] == 1.0
    assert result["fault"]["fault_abstention"] == 1.0


def test_additional_measurements_are_noisy_incomplete_and_hide_truth() -> None:
    splits = make_splits(3, 48)
    episode = splits["train"][0]
    assert not hasattr(episode, "true_state")
    assert not hasattr(episode, "true_load")
    assert np.std(episode.load) > 0
    all_episodes = [item for episodes in splits.values() for item in episodes]
    assert any(np.any(item.load_health == 0) for item in all_episodes)
    assert any(np.any(item.reference_health == 0) for item in all_episodes)


def test_physical_identification_is_full_rank_but_conditioned_by_finite_data() -> None:
    splits = make_splits(4, 48)
    models, diagnostics = fit_identified([*splits["train"], *splits["unseen"]])
    assert set(models) == {"entity-a", "entity-b", "entity-c"}
    for model in models.values():
        assert model.delay in (1, 2)
    for diagnostic in diagnostics.values():
        assert diagnostic["jacobian_rank"] == 4
        assert np.isfinite(diagnostic["jacobian_condition_number"])
        assert diagnostic["normal_fit_rmse"] > 0
