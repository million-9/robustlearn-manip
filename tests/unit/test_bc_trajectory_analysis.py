"""Tests for trajectory-based diagnostic measurements."""

import pytest

from robustlearn.bc_trajectory_analysis import (
    direction_reversals,
    normalized_feature_metrics,
    trajectory_metrics,
)


def test_monotonic_motion_has_no_reversals():
    assert direction_reversals(
        [0.0, 0.001, 0.002, 0.003]
    ) == 0


def test_repeated_reversals_detected():
    assert direction_reversals(
        [0.0, 0.001, 0.0, 0.001, 0.0]
    ) == 3


def test_sub_deadband_changes_ignored():
    assert direction_reversals(
        [0.0, 0.000001, 0.0, 0.000001]
    ) == 0


def test_missing_prediction_is_not_zero_shift():
    result = normalized_feature_metrics([
        {"prediction": None},
    ])

    assert result["normalized_sample_count"] == 0
    assert result["peak_abs_z"] is None


def test_normalized_feature_summary():
    result = normalized_feature_metrics([
        {
            "time_s": 0.0,
            "prediction": {
                "variant_normalized_observation": [1.0] * 10,
            },
        },
        {
            "time_s": 0.16,
            "prediction": {
                "variant_normalized_observation": [-4.0] * 10,
            },
        },
    ])

    assert result["initial_max_abs_z"] == 1.0
    assert result["final_max_abs_z"] == 4.0
    assert result["peak_abs_z"] == 4.0
    assert result["peak_abs_z_time_s"] == 0.16
    assert result["mean_feature_fraction_above_3"] == 0.5


@pytest.mark.parametrize(
    "start,final,expected",
    [
        (0.001, 0.001, "stalled_proxy"),
        (0.001, 0.002, "positive_axial_progress"),
        (0.002, 0.001, "axial_regression"),
    ],
)
def test_timeout_patterns(start, final, expected):
    result = {
        "outcome": "timeout",
        "success": False,
        "initial_insertion_depth_m": start,
        "final_insertion_depth_m": final,
        "final_lateral_error_m": 0.0005,
        "max_sampled_force_n": 0.6,
        "attempts": [],
        "physics_trace": [
            {
                "time_s": 0.5,
                "insertion_depth_m": (start + final) / 2,
                "lateral_error_m": 0.0005,
            },
            {
                "time_s": 1.0,
                "insertion_depth_m": final,
                "lateral_error_m": 0.0005,
            },
        ],
    }

    metrics = trajectory_metrics(result, 0.0005)

    assert metrics["timeout_pattern"] == expected

    assert metrics["remaining_depth_error_m"] == pytest.approx(
        0.010 - final
    )


def test_success_does_not_get_timeout_label():
    result = {
        "outcome": "success",
        "success": True,
        "initial_insertion_depth_m": 0.009,
        "final_insertion_depth_m": 0.010,
        "final_lateral_error_m": 0.0005,
        "max_sampled_force_n": 0.6,
        "attempts": [],
        "physics_trace": [{
            "time_s": 1.0,
            "insertion_depth_m": 0.010,
            "lateral_error_m": 0.0005,
        }],
    }

    metrics = trajectory_metrics(result, 0.0005)

    assert metrics["timeout_pattern"] is None
    assert metrics["remaining_depth_error_m"] == 0.0
