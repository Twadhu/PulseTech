import numpy as np

from machinepulse.industrial.predictive_memory import PredictiveMultiTimescaleMemory


def test_predictive_memory_fits_normal_transitions_and_detects_surprise():
    rng = np.random.default_rng(7)
    normal_now = rng.normal(size=(100, 4))
    normal_next = normal_now + rng.normal(scale=0.01, size=(100, 4))
    memory = PredictiveMultiTimescaleMemory(alpha=0.2)
    memory.fit_normal_transitions(normal_now, normal_next)

    expected_surprise = memory.surprise(normal_now, normal_next)
    changed_next = normal_next + 2.0
    changed_surprise = memory.surprise(normal_now, changed_next)
    assert np.mean(changed_surprise) > np.mean(expected_surprise)


def test_event_triggered_update_accepts_only_low_surprise():
    rng = np.random.default_rng(11)
    now = rng.normal(size=(50, 3))
    next_values = now + rng.normal(scale=0.01, size=(50, 3))
    memory = PredictiveMultiTimescaleMemory()
    memory.fit_normal_transitions(now, next_values)
    accepted = memory.event_triggered_update(now, next_values)
    assert 0 < accepted <= len(now)
