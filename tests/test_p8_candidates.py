from __future__ import annotations

import copy

import numpy as np
import pytest

from machinepulse.industrial.p7_benchmark import P7Model, make_synthetic_episodes, rollout
from machinepulse.industrial.p8_benchmark import run_candidate_seed
from machinepulse.industrial.p8_candidates import build_p8_models
from machinepulse.industrial.p8_expanded import make_expanded_episodes


def fitted_pair(seed: int = 1, length: int = 48):
    splits = make_synthetic_episodes(seed, length)
    p7 = P7Model()
    p7.fit_shared(splits["train"])
    p7.fit_adapters(splits["train"])
    p8 = build_p8_models()["p8_aux_conservative"]
    p8.fit_shared(splits["train"])
    p8.fit_adapters(splits["train"])
    p8.calibrate(splits["calibration"])
    return splits, p7, p8


def test_auxiliary_monitor_does_not_change_p7_physical_prediction_without_learning() -> None:
    splits, p7, p8 = fitted_pair()
    episode = splits["novel"][0]
    for index in range(12):
        expected = p7.observe(episode, index)
        actual = p8.observe(episode, index)
        np.testing.assert_array_equal(actual.predicted, expected.predicted)
        assert p8.last_decision is not None
        assert not np.shares_memory(actual.predicted, p8.last_decision.auxiliary_predicted)


def test_p8_rollout_starts_from_supplied_chronological_state() -> None:
    splits, _p7, model = fitted_pair()
    episode = splits["novel"][0]
    for index in range(8):
        model.observe(episode, index)
    expected_model = copy.deepcopy(model)
    expected = expected_model.observe(episode, 8).predicted
    squared, _ = rollout(model, episode, 8, horizon=2)
    residual = (episode.observations[8] - expected) * episode.health[8]
    assert squared[0] == pytest.approx(float(residual @ residual))


def test_expanded_scenarios_have_explicit_timing_and_missing_data() -> None:
    scenarios = make_expanded_episodes(1, 48)
    assert not scenarios["extended_normal"][0].deviation.any()
    assert not scenarios["legitimate_transition"][0].deviation.any()
    assert scenarios["sensor_bias"][0].deviation.sum() < 48
    assert scenarios["sensor_drift"][0].deviation.sum() < 48
    assert scenarios["gradual_deviation"][0].deviation.any()
    assert scenarios["combined_disturbance"][0].health.min() == 0
    first = scenarios["sensor_bias"][0]
    second = make_expanded_episodes(1, 48)["sensor_bias"][0]
    np.testing.assert_array_equal(first.observations, second.observations)


@pytest.mark.parametrize("name", list(build_p8_models()))
def test_all_p8_candidates_complete_small_benchmark(name: str) -> None:
    model = build_p8_models()[name]
    report = run_candidate_seed(model, 1, length=48, expanded=True)
    summary = report["summary"]
    assert np.isfinite(summary["unseen_rmse"])
    assert np.isfinite(summary["h8_rmse"])
    assert 0 <= summary["false_alarm_rate"] <= 1
    assert 0 <= summary["missed_deviation_rate"] <= 1
    assert 0 <= summary["auxiliary_interval_95_coverage"] <= 1
    assert report["reference_resources_before_expanded"]["prediction_multiply_adds"] <= 90
    assert len(report["expanded"]) == 9


def test_fault_observation_cannot_update_calibration_quantile_or_weights() -> None:
    splits, _p7, model = fitted_pair()
    model = build_p8_models()["p8_aux_conformal"]
    model.fit_shared(splits["train"])
    model.fit_adapters(splits["train"])
    model.calibrate(splits["calibration"])
    episode = copy.deepcopy(splits["deviation"][0])
    episode.adaptation_steps = len(episode.observations)
    onset = int(len(episode.observations) * 0.55)
    for index in range(onset):
        model.observe(episode, index, learn=False)
    before_weights = {
        key: adapter.weights.copy() for key, adapter in model.physical.circuit.adapters.items()
    }
    before_quantile = model.monitor.interval_quantile.copy()
    authorizations = []
    for index in range(onset, len(episode.observations)):
        model.observe(episode, index, learn=True)
        assert model.last_decision is not None
        authorizations.append(model.last_decision.learning_authorized)
    assert not any(authorizations)
    np.testing.assert_array_equal(model.monitor.interval_quantile, before_quantile)
    for key, weights in before_weights.items():
        np.testing.assert_array_equal(model.physical.circuit.adapters[key].weights, weights)
