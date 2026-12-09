"""Regression tests for supplementary horizon evaluation."""

import pytest

from robustlearn.bc_horizon_sensitivity import (
    outcome_at_horizon,
    summarize_horizons,
)


@pytest.mark.parametrize(
    "horizon,expected",
    [
        (8160, "timeout"),
        (12800, "timeout"),
        (16320, "success"),
        (24000, "success"),
    ],
)
def test_delayed_success(horizon, expected):
    result = {
        "elapsed_simulation_time_s": 14.0,
        "outcome": "success",
    }

    assert outcome_at_horizon(result, horizon) == expected


def test_new_safety_failure():
    result = {
        "elapsed_simulation_time_s": 10.0,
        "outcome": "excessive_force",
    }

    assert outcome_at_horizon(result, 8160) == "timeout"
    assert outcome_at_horizon(result, 12800) == "excessive_force"


def test_pre_action_failure_at_cutoff():
    result = {
        "elapsed_simulation_time_s": 8.16,
        "outcome": "unsafe_action",
        "attempts": [{
            "time_s": 8.16,
            "physics_steps_executed": 0,
        }],
    }

    assert outcome_at_horizon(result, 8160) == "timeout"


def test_success_at_exact_cutoff():
    result = {
        "elapsed_simulation_time_s": 12.8,
        "outcome": "success",
    }

    assert outcome_at_horizon(result, 12800) == "success"


def test_original_terminal_outcomes_preserved():
    primary = []
    recovery = []

    for seed in (42, 43, 44):
        for outcome in ("success", "timeout", "task_failure"):
            identifier = f"{seed}-{outcome}"

            primary.append({
                "evaluation_id": identifier,
                "condition": "xy_100",
                "training_seed": seed,
                "outcome": outcome,
                "success": outcome == "success",
            })

            if outcome == "timeout":
                recovery.append({
                    "evaluation_id": identifier,
                    "completion_time_s": 14.0,
                    "outcomes_by_horizon": {
                        "8160": "timeout",
                        "12800": "timeout",
                        "16320": "success",
                        "24000": "success",
                    },
                })

    summaries = summarize_horizons(primary, recovery)

    pooled = [
        row for row in summaries
        if row["training_seed"] is None
    ]

    assert [row["success_count"] for row in pooled] == [
        3, 3, 6, 6
    ]

    assert all(
        row["evaluation_count"] == 9
        for row in pooled
    )

    assert all(
        row["outcome_counts"]["task_failure"] == 3
        for row in pooled
    )
