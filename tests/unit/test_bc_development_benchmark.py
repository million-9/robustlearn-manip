"""Regression tests for matched development evaluation metrics."""

import pytest

from robustlearn.bc_development_benchmark import (
    aggregate_development_results,
    summarize_outcomes,
    validate_rollout,
)


def make_result(outcome="success", training_seed=42):
    success = outcome == "success"

    return {
        "representation": "P6",
        "runtime": "R0_raw",
        "condition": "shifted",
        "training_seed": training_seed,
        "outcome": outcome,
        "success": success,
        "completion_time_s": 6.0 if success else None,
        "elapsed_simulation_time_s": 6.0 if success else 8.16,
        "max_sampled_force_n": 0.6,
        "final_insertion_depth_m": 0.010 if success else 0.005,
        "final_lateral_error_m": 0.0005,
        "mean_physics_command_change_rad": 0.0001,
        "modified_applied_target_count": 0,
        "policy_updates_executed": 40,
        "policy_updates_attempted": 40,
        "original_prediction_limit_violation_count": 0,
        "physics_steps_executed": 3000,
        "force_check_count": 3040,
        "checkpoint_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
    }


def test_failures_remain_in_success_denominator():
    rows = [
        make_result("success"),
        make_result("timeout"),
        make_result("task_failure"),
    ]

    summary = summarize_outcomes(rows)

    assert summary["success_count"] == 1
    assert summary["success_rate"] == pytest.approx(1 / 3)
    assert summary["timeout_count"] == 1
    assert summary["geometric_failure_count"] == 1
    assert summary["mean_successful_completion_time_s"] == 6.0


def test_no_successful_duration_is_none():
    summary = summarize_outcomes([
        make_result("timeout"),
    ])

    assert summary["mean_successful_completion_time_s"] is None


def test_empty_summary_rejected():
    with pytest.raises(ValueError, match="empty"):
        summarize_outcomes([])


def test_seed_results_remain_distinct():
    rows = [
        make_result("success", 42),
        make_result("timeout", 43),
        make_result("success", 44),
    ]

    result = aggregate_development_results(rows)[0]

    assert result["training_seed_count"] == 3
    assert result["mean_seed_success_rate"] == pytest.approx(2 / 3)

    assert result["per_training_seed"]["42"]["success_rate"] == 1.0
    assert result["per_training_seed"]["43"]["success_rate"] == 0.0
    assert result["per_training_seed"]["44"]["success_rate"] == 1.0


def test_runtime_groups_remain_separate():
    raw = make_result()
    constrained = make_result()

    constrained["runtime"] = "R1_displacement_constrained"

    groups = aggregate_development_results([
        raw,
        constrained,
    ])

    assert len(groups) == 2


def test_valid_successful_rollout():
    validate_rollout(
        make_result(),
        "a" * 64,
        "b" * 64,
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("checkpoint_sha256", "c" * 64),
        ("dataset_sha256", "c" * 64),
        ("physics_steps_executed", 4081),
        ("elapsed_simulation_time_s", 8.17),
        ("force_check_count", 1),
        ("final_insertion_depth_m", 0.009),
        ("final_lateral_error_m", 0.002),
        ("max_sampled_force_n", 51.0),
        ("success", False),
    ],
)
def test_invalid_rollout_rejected(key, value):
    result = make_result()

    result[key] = value

    with pytest.raises(AssertionError):
        validate_rollout(
            result,
            "a" * 64,
            "b" * 64,
        )
