from __future__ import annotations

import copy

import numpy as np
import pytest

from machinepulse.industrial.p7_benchmark import (
    PersistenceModel,
    build_models,
    make_synthetic_episodes,
    rollout,
    run_model_seed,
)


def test_synthetic_splits_are_deterministic_and_separated() -> None:
    first = make_synthetic_episodes(7, length=48)
    second = make_synthetic_episodes(7, length=48)
    for split in first:
        assert [item.session_id for item in first[split]] == [
            item.session_id for item in second[split]
        ]
        for left, right in zip(first[split], second[split], strict=True):
            np.testing.assert_array_equal(left.observations, right.observations)
            np.testing.assert_array_equal(left.health, right.health)
    train_sessions = {item.session_id for item in first["train"]}
    for split in ("calibration", "unseen", "novel", "retention", "deviation"):
        assert train_sessions.isdisjoint(item.session_id for item in first[split])
    assert any(item.health.min() != 1 for item in first["train"])
    assert any(item.deviation.any() for item in first["deviation"])
    assert not any(item.deviation.any() for item in first["train"])


def test_persistence_rollout_does_not_consume_future_truth() -> None:
    episode = make_synthetic_episodes(1, length=48)["novel"][0]
    model = PersistenceModel()
    for index in range(8):
        model.observe(episode, index)
    squared, _ = rollout(model, episode, 8, horizon=4)
    errors = np.sqrt(squared)
    # Open-loop persistence stays at the first predicted value; errors must not
    # collapse to zero by ingesting the actual future observations.
    assert errors[1] > 0
    assert errors[2] > 0


def test_rollout_begins_at_supplied_chronological_state() -> None:
    episode = make_synthetic_episodes(1, length=48)["novel"][0]
    model = build_models(ablations=False)["p7"]
    model.fit_shared(make_synthetic_episodes(1, length=48)["train"])
    for index in range(8):
        model.observe(episode, index)
    expected_model = copy.deepcopy(model)
    expected = expected_model.observe(episode, 8).predicted
    squared, _ = rollout(model, episode, 8, horizon=2)
    expected_error = (episode.observations[8] - expected) * episode.health[8]
    assert squared[0] == pytest.approx(float(expected_error @ expected_error))


@pytest.mark.parametrize("name", ["persistence", "p6", "nlms", "rls", "mlp", "spiking", "p7"])
def test_all_model_families_complete_small_benchmark(name: str) -> None:
    model = build_models(ablations=False)[name]
    report = run_model_seed(model, 1, length=48)
    assert np.isfinite(report["splits"]["unseen"]["rmse"])
    assert np.isfinite(report["splits"]["novel"]["rmse"])
    assert len(report["multi_step_rmse_by_horizon"]) == 8
    assert np.all(np.isfinite(report["multi_step_rmse_by_horizon"]))
    assert report["resources"]["persistent_state_bytes"] >= 0
    assert report["energy"] == "not_measured"
