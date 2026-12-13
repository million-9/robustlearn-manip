"""Regression tests for physical evidence extraction and reporting."""

from dataclasses import asdict, replace
from typing import Any

import pytest

from robustlearn.prospective_recovery_metrics import (
    describe,
    extract_physical_metrics,
    summarize_physical_group,
    summarize_physical_groups,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    EpisodeRecord,
    Outcome,
    Scenario,
)


def payload() -> dict[str, Any]:
    scenario = Scenario(
        scenario_id="metric-regression",
        cohort=Cohort.INITIAL,
        condition="synthetic",
        environment_seed=140001,
        x_m=0.0,
        y_m=0.0,
        yaw_rad=0.0,
    )

    record = EpisodeRecord(scenario)
    record.finish(Outcome.EXECUTION_ERROR, "synthetic")

    return asdict(record)


def measurement() -> dict[str, Any]:
    return {
        "physics_step": 0,
        "depth_m": -0.003,
        "lateral_error_m": 0.0002,
        "orientation_error_rad": 0.02,
        "linear_speed_m_s": 0.001,
        "angular_speed_rad_s": 0.002,
        "tracking_error_rad": 0.005,
        "wrist_force_n": 2.0,
        "peg_normal_load_n": 1.0,
        "loaded_peg_contact": True,
        "unintended_loaded_contact": False,
        "unintended_normal_load_n": 0.0,
    }


def with_handoff() -> dict[str, Any]:
    data = payload()

    data["handoff"] = {
        "measurement": measurement(),
        "remaining_episode_steps": 12000,
    }

    data["screening_eligible"] = True

    return data


def with_recovery() -> dict[str, Any]:
    data = with_handoff()

    data["outcome"] = Outcome.TIMEOUT.value

    data["recovery_accounting"] = {
        **data["generation_accounting"],
        "results": 1,
        "attempted_steps": 80,
        "observed_completed_steps": 80,
        "captured_steps": 80,
    }

    data["recovery_peaks"].update(
        {
            "samples": 81,
            "peak_wrist_force_n": 5.0,
            "peak_peg_normal_load_n": 4.0,
            "peak_unintended_normal_load_n": 0.0,
            "peak_tracking_error_rad": 0.008,
            "peak_linear_speed_m_s": 0.004,
            "peak_angular_speed_rad_s": 0.01,
            "minimum_depth_m": -0.005,
            "maximum_depth_m": 0.02,
        }
    )

    return data


def test_empty_distribution() -> None:
    result = describe([])

    assert result.count == 0
    assert result.missing == 0
    assert result.mean is None


def test_all_missing_distribution() -> None:
    result = describe([None, None])

    assert result.count == 0
    assert result.missing == 2
    assert result.maximum is None


def test_missing_values_not_interpreted_as_zero() -> None:
    result = describe([2.0, None, 4.0])

    assert result.count == 2
    assert result.missing == 1
    assert result.mean == 3.0
    assert result.median == 3.0


def test_distribution_preserves_zero() -> None:
    result = describe([0.0, 4.0, None])

    assert result.minimum == 0.0
    assert result.mean == 2.0


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -float("inf")],
)
def test_nonfinite_distribution_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="Nonfinite"):
        describe([value])


def test_no_handoff_metrics_are_missing() -> None:
    row = extract_physical_metrics("regression", payload())

    assert not row.has_handoff
    assert row.handoff_depth_m is None
    assert row.wrist_force_increase_n is None


def test_exclusion_has_no_recovery_amplification() -> None:
    data = with_handoff()
    data["screening_eligible"] = False
    data["outcome"] = Outcome.SCREENING_EXCLUDED.value

    data["recovery_peaks"]["peak_wrist_force_n"] = 2.0

    row = extract_physical_metrics("regression", data)

    assert row.has_handoff
    assert not row.recovery_observed
    assert row.recovery_peak_wrist_force_n is None
    assert row.wrist_force_increase_n is None
    assert row.wrist_force_amplification_ratio is None


def test_handoff_only_abstention_not_zero_amplification() -> None:
    data = with_handoff()

    data["outcome"] = Outcome.INITIAL_EXPERT_ABSTENTION.value

    row = extract_physical_metrics("regression", data)

    assert row.handoff_wrist_force_n == 2.0
    assert row.wrist_force_increase_n is None


def test_recovery_load_amplification() -> None:
    row = extract_physical_metrics(
        "regression",
        with_recovery(),
    )

    assert row.recovery_observed
    assert row.recovery_trace_complete
    assert row.wrist_force_increase_n == 3.0
    assert row.wrist_force_amplification_ratio == 2.5
    assert row.peg_normal_load_increase_n == 3.0
    assert row.peg_normal_load_amplification_ratio == 4.0


def test_low_handoff_load_ratio_undefined() -> None:
    data = with_recovery()

    data["handoff"]["measurement"]["peg_normal_load_n"] = 0.005

    row = extract_physical_metrics("regression", data)

    assert row.peg_normal_load_amplification_ratio is None
    assert row.peg_normal_load_increase_n == pytest.approx(3.995)


def test_ratio_threshold_is_inclusive() -> None:
    data = with_recovery()

    data["handoff"]["measurement"]["peg_normal_load_n"] = 0.01

    row = extract_physical_metrics("regression", data)

    assert row.peg_normal_load_amplification_ratio == 400.0


def test_peak_below_handoff_rejected() -> None:
    data = with_recovery()

    data["recovery_peaks"]["peak_wrist_force_n"] = 1.0

    with pytest.raises(ValueError, match="excludes handoff"):
        extract_physical_metrics("regression", data)


def test_sample_count_mismatch_rejected() -> None:
    data = with_recovery()

    data["recovery_peaks"]["samples"] = 80

    with pytest.raises(ValueError, match="sample count"):
        extract_physical_metrics("regression", data)


def test_recovery_without_handoff_rejected() -> None:
    data = with_recovery()
    data["handoff"] = None

    with pytest.raises(ValueError, match="without handoff"):
        extract_physical_metrics("regression", data)


def test_excluded_physics_rejected() -> None:
    data = with_recovery()

    data["screening_eligible"] = False

    with pytest.raises(ValueError, match="Excluded"):
        extract_physical_metrics("regression", data)


def test_original_horizon_enforced() -> None:
    data = with_recovery()

    data["handoff"]["remaining_episode_steps"] = 12001

    with pytest.raises(ValueError, match="horizon mismatch"):
        extract_physical_metrics("regression", data)


def test_handoff_generation_identity_enforced() -> None:
    data = with_recovery()

    data["handoff"]["measurement"]["physics_step"] = 80

    with pytest.raises(ValueError, match="step mismatch"):
        extract_physical_metrics("regression", data)


def test_signed_depth_preserved() -> None:
    row = extract_physical_metrics(
        "regression",
        with_recovery(),
    )

    assert row.handoff_depth_m == -0.003
    assert row.recovery_minimum_depth_m == -0.005


def test_partial_recovery_marked_incomplete() -> None:
    data = with_recovery()

    data["outcome"] = Outcome.INTERRUPTED.value
    data["pending_interval_start_step"] = 80

    row = extract_physical_metrics("regression", data)

    assert row.recovery_observed
    assert not row.recovery_trace_complete
    assert row.recovery_peak_wrist_force_n == 5.0


def test_exclusion_missing_in_distribution() -> None:
    recovery = extract_physical_metrics(
        "recovery",
        with_recovery(),
    )

    excluded = extract_physical_metrics(
        "excluded",
        with_handoff(),
    )

    result = summarize_physical_group(
        [
            recovery,
            excluded,
        ]
    )

    distribution = result.distributions["wrist_force_amplification_ratio"]

    assert result.finalized_executions == 2
    assert result.observed_recoveries == 1
    assert distribution.count == 1
    assert distribution.missing == 1
    assert distribution.mean == 2.5


def test_duplicate_metrics_rejected() -> None:
    row = extract_physical_metrics(
        "duplicate",
        with_recovery(),
    )

    with pytest.raises(ValueError, match="Duplicate"):
        summarize_physical_group([row, row])


def test_cohort_reporting_separate() -> None:
    first = extract_physical_metrics(
        "controlled",
        with_recovery(),
    )

    second = replace(
        first,
        execution_id="historical",
        cohort="C",
        checkpoint_training_seed=42,
    )

    groups = summarize_physical_groups(
        [
            first,
            second,
        ]
    )

    assert groups["cohort/A"].finalized_executions == 1
    assert groups["cohort/C"].finalized_executions == 1

    assert groups["cohort/C/checkpoint/42"].finalized_executions == 1


def test_negative_force_rejected() -> None:
    data = with_recovery()

    data["handoff"]["measurement"]["wrist_force_n"] = -1.0

    with pytest.raises(ValueError, match="Negative"):
        extract_physical_metrics("regression", data)
