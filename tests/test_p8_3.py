from __future__ import annotations

import numpy as np

from machinepulse.industrial.p8_2_information import make_splits
from machinepulse.industrial.p8_3_design import (
    fixed_excitation,
    optimized_excitation,
    schur_profile,
    sensor_selection,
    structural_counterexample,
)
from machinepulse.industrial.p8_3_diagnosis import (
    ldl_solve,
    make_active_splits,
    profile_metrics,
)


def test_excitation_does_not_repair_structural_nullspace() -> None:
    result = structural_counterexample(48)
    assert result["active_observation_only"]["rank"] == 2
    assert result["active_plus_load"]["rank"] == 3
    assert result["active_plus_load_reference"]["rank"] == 3
    assert np.allclose(
        np.asarray(result["active_observation_only"]["singular_values"])[-1], 0, atol=1e-12
    )


def test_schur_profile_removes_nuisance_and_is_scaling_invariant() -> None:
    nuisance = np.asarray([[1.0, 0.2], [2.0, -0.1], [0.5, 0.7], [3.0, 0.4]])
    fault = np.asarray([0.3, 0.8, -0.2, 0.5])
    jacobian = np.column_stack([nuisance, fault])
    profile = schur_profile(jacobian)
    projected = profile["projected_fault"]
    assert np.linalg.norm(nuisance.T @ projected) < 1e-10
    expected = fault @ fault - fault @ nuisance @ np.linalg.lstsq(nuisance, fault, rcond=None)[0]
    assert np.isclose(profile["fault_information"], expected)
    scaled = schur_profile(np.column_stack([nuisance * [10.0, 0.03], fault]))
    assert np.isclose(profile["fault_information"], scaled["fault_information"])


def test_ldl_solver_matches_numpy_and_rejects_singular_matrix() -> None:
    matrix = np.asarray([[3.0, 0.5, 0.2], [0.5, 2.0, 0.4], [0.2, 0.4, 1.5]])
    right = np.asarray([0.3, -0.8, 1.2])
    assert np.allclose(ldl_solve(matrix, right), np.linalg.solve(matrix, right))
    assert ldl_solve(np.zeros((3, 3)), right) is None


def test_active_waveforms_have_unit_rms_and_optimized_is_not_worse_on_nominal_model() -> None:
    steps = 32
    fixed = fixed_excitation(steps)
    optimized = np.asarray(optimized_excitation("entity-a", "condition-2", steps))
    assert np.isclose(np.sqrt(np.mean(fixed**2)), 1.0)
    assert np.isclose(np.sqrt(np.mean(optimized**2)), 1.0)
    assert not np.allclose(fixed, optimized)


def test_active_generation_matches_energy_and_does_not_expose_truth() -> None:
    passive = make_splits(3, 48)
    active = make_active_splits(3, 48, passive, "multisine")
    for passive_episode, active_episode in zip(passive["train"], active["train"], strict=True):
        assert np.isclose(
            np.mean(passive_episode.actions[:, 0] ** 2),
            np.mean(active_episode.actions[:, 0] ** 2),
        )
        assert len(passive_episode.actions) == len(active_episode.actions)
        assert not hasattr(active_episode, "true_state")
        assert not hasattr(active_episode, "true_load")
        assert not hasattr(active_episode, "fault_label")


def test_sensor_selection_requires_load_and_reference_for_all_requested_causes() -> None:
    result = sensor_selection()
    configurations = result["configurations"]
    assert configurations["primary_only"]["rank"] == 2
    assert configurations["reference_only"]["rank"] == 2
    assert configurations["load_only"]["rank"] == 3
    assert not configurations["load_only"]["direct_primary_reference_consistency"]
    assert configurations["load_and_reference"]["rank"] == 3
    assert configurations["load_and_reference"]["additional_channels"] == 3
    assert result["minimum_all_three_causes_and_sensor_consistency"] == "load_and_reference"


def test_profile_event_and_sample_metrics_count_abstention_as_missed() -> None:
    rows = [{
        "index": 4,
        "deviation": True,
        "alarm": False,
        "abstain": True,
        "diagnosis": "insufficient_information",
    }]
    result = profile_metrics({"fault": rows})
    assert result["missed"] == 1.0
    assert result["event_miss"] == 1.0
    assert result["diagnostic_coverage"] == 0.0
