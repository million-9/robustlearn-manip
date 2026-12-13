"""Regression tests for prospective recovery measurement semantics."""

import math
from dataclasses import replace

import pytest

from robustlearn.prospective_recovery import (
    ExecutionAccounting,
    HandoffRegime,
    LoadPeaks,
    PhysicalMeasurement,
    load_amplification,
    matches_handoff_regime,
    safe_rate,
)
from robustlearn.v2_action import V2ActionMode
from robustlearn.v2_execution import ExecutionResult
from robustlearn.v2_termination import (
    EpisodePhase,
    TerminationDecision,
)


def measurement(
    depth: float = 0.0,
    *,
    loaded: bool = True,
) -> PhysicalMeasurement:
    return PhysicalMeasurement(
        physics_step=80,
        depth_m=depth,
        lateral_error_m=0.0005,
        orientation_error_rad=0.05,
        linear_speed_m_s=0.002,
        angular_speed_rad_s=0.01,
        tracking_error_rad=0.005,
        wrist_force_n=2.0,
        peg_normal_load_n=1.0 if loaded else 0.0,
        unintended_normal_load_n=0.0,
        loaded_peg_contact=loaded,
        unintended_loaded_contact=False,
    )


@pytest.mark.parametrize(
    ("depth", "loaded", "regime", "expected"),
    [
        (-0.008, False, HandoffRegime.UNLOADED_APPROACH, True),
        (-0.008001, False, HandoffRegime.UNLOADED_APPROACH, False),
        (-0.000001, False, HandoffRegime.UNLOADED_APPROACH, True),
        (0.0, False, HandoffRegime.UNLOADED_APPROACH, False),
        (-0.004, True, HandoffRegime.UNLOADED_APPROACH, False),
        (0.0, True, HandoffRegime.LOADED_SHALLOW, True),
        (-0.000001, True, HandoffRegime.LOADED_SHALLOW, False),
        (0.004999, True, HandoffRegime.LOADED_SHALLOW, True),
        (0.005, True, HandoffRegime.LOADED_SHALLOW, False),
        (0.005, True, HandoffRegime.LOADED_INTERMEDIATE, True),
        (0.015, True, HandoffRegime.LOADED_INTERMEDIATE, True),
        (0.015001, True, HandoffRegime.LOADED_INTERMEDIATE, False),
        (0.015, True, HandoffRegime.LOADED_DEEP, False),
        (0.015001, True, HandoffRegime.LOADED_DEEP, True),
        (0.029999, True, HandoffRegime.LOADED_DEEP, True),
        (0.030, True, HandoffRegime.LOADED_DEEP, False),
        (0.030, True, HandoffRegime.LOADED_VERY_DEEP, True),
        (0.044999, True, HandoffRegime.LOADED_VERY_DEEP, True),
        (0.045, True, HandoffRegime.LOADED_VERY_DEEP, False),
        (0.010, False, HandoffRegime.LOADED_INTERMEDIATE, False),
    ],
)
def test_frozen_handoff_boundaries(
    depth: float,
    loaded: bool,
    regime: HandoffRegime,
    expected: bool,
) -> None:
    assert (
        matches_handoff_regime(
            measurement(depth, loaded=loaded),
            regime,
            policy_queryable=True,
        )
        is expected
    )


def test_nonqueryable_state_not_selected() -> None:
    assert not matches_handoff_regime(
        measurement(0.010),
        HandoffRegime.LOADED_INTERMEDIATE,
        policy_queryable=False,
    )


def test_unintended_loaded_contact_not_selected() -> None:
    state = replace(
        measurement(0.010),
        unintended_loaded_contact=True,
    )

    assert not matches_handoff_regime(
        state,
        HandoffRegime.LOADED_INTERMEDIATE,
        policy_queryable=True,
    )


def test_handoff_selection_independent_of_screening() -> None:
    state = replace(
        measurement(0.020),
        lateral_error_m=0.0017,
        peg_normal_load_n=30.0,
    )

    assert matches_handoff_regime(
        state,
        HandoffRegime.LOADED_DEEP,
        policy_queryable=True,
    )


def test_remaining_episode_budget() -> None:
    assert measurement().remaining_episode_steps == 11920


@pytest.mark.parametrize(
    "step",
    [-1, 12001],
)
def test_invalid_physics_step(step: int) -> None:
    with pytest.raises(ValueError):
        replace(measurement(), physics_step=step)


def test_nonfinite_depth_rejected() -> None:
    with pytest.raises(ValueError):
        replace(measurement(), depth_m=math.nan)


def test_nonfinite_load_rejected() -> None:
    with pytest.raises(ValueError):
        replace(
            measurement(),
            peg_normal_load_n=math.inf,
        )


def test_negative_load_rejected() -> None:
    with pytest.raises(ValueError):
        replace(
            measurement(),
            wrist_force_n=-1.0,
        )


def test_empty_peaks_remain_unavailable() -> None:
    peaks = LoadPeaks()

    assert peaks.samples == 0
    assert peaks.peak_wrist_force_n is None
    assert peaks.peak_peg_normal_load_n is None
    assert peaks.minimum_depth_m is None
    assert peaks.maximum_depth_m is None


def test_peak_accumulation() -> None:
    peaks = LoadPeaks()

    peaks.update(measurement(0.010))

    peaks.update(
        replace(
            measurement(0.015),
            wrist_force_n=8.0,
            peg_normal_load_n=10.0,
            tracking_error_rad=0.02,
        )
    )

    peaks.update(measurement(-0.005, loaded=False))

    assert peaks.samples == 3
    assert peaks.peak_wrist_force_n == 8.0
    assert peaks.peak_peg_normal_load_n == 10.0
    assert peaks.peak_tracking_error_rad == 0.02
    assert peaks.maximum_depth_m == 0.015
    assert peaks.minimum_depth_m == -0.005
    assert peaks.loaded_peg_samples == 2


def test_unintended_load_counted_separately() -> None:
    peaks = LoadPeaks()

    peaks.update(
        replace(
            measurement(),
            unintended_normal_load_n=3.0,
            unintended_loaded_contact=True,
        )
    )

    assert peaks.peak_unintended_normal_load_n == 3.0
    assert peaks.unintended_loaded_samples == 1


def test_amplification() -> None:
    result = load_amplification(2.0, 6.0)

    assert result is not None
    assert result.absolute_increase_n == 4.0
    assert result.ratio == 3.0


def test_amplification_minimum_denominator() -> None:
    result = load_amplification(0.01, 0.02)

    assert result is not None
    assert result.ratio == 2.0


def test_amplification_small_denominator() -> None:
    result = load_amplification(0.009, 1.0)

    assert result is not None
    assert result.ratio is None


def test_amplification_zero_denominator() -> None:
    result = load_amplification(0.0, 2.0)

    assert result is not None
    assert result.absolute_increase_n == 2.0
    assert result.ratio is None


def test_missing_recovery_peak() -> None:
    assert load_amplification(2.0, None) is None


def test_peak_must_include_handoff() -> None:
    with pytest.raises(ValueError):
        load_amplification(5.0, 4.0)


def test_invalid_handoff_load() -> None:
    with pytest.raises(ValueError):
        load_amplification(-1.0, None)


@pytest.mark.parametrize(
    ("numerator", "denominator", "expected"),
    [
        (0, 0, None),
        (0, 10, 0.0),
        (9, 10, 0.9),
        (20, 20, 1.0),
    ],
)
def test_safe_rate(
    numerator: int,
    denominator: int,
    expected: float | None,
) -> None:
    assert safe_rate(numerator, denominator) == expected


@pytest.mark.parametrize(
    ("numerator", "denominator"),
    [
        (-1, 10),
        (1, 0),
        (11, 10),
        (0, -1),
    ],
)
def test_invalid_rate(
    numerator: int,
    denominator: int,
) -> None:
    with pytest.raises(ValueError):
        safe_rate(numerator, denominator)


def empty_result(
    *,
    start_step: int = 0,
    attempted: int = 0,
    observed: int = 0,
    uncertain: int = 0,
    error: str | None = None,
) -> ExecutionResult:
    decision = TerminationDecision(
        physics_step=start_step,
        phase=EpisodePhase.APPROACH,
        terminated=False,
        truncated=False,
        reason=None,
        qualified_arrival=False,
        velocity_qualified=False,
        arrival_step=None,
        dwell_elapsed_steps=0,
        hold_elapsed_steps=0,
    )

    return ExecutionResult(
        start_step=start_step,
        requested_action_rad=None,
        requested_absolute_target_rad=None,
        requested_action_mode=V2ActionMode.ABSOLUTE,
        planned_steps=80,
        attempted_steps=attempted,
        observed_completed_physics_steps=observed,
        accounting_uncertain_attempts=uncertain,
        transitions=(),
        decision=decision,
        error=error,
    )


def test_empty_accounting() -> None:
    accounting = ExecutionAccounting()

    assert accounting.results == 0
    assert accounting.integrity_passed
    assert accounting.expected_next_step == 0


def test_error_retained_without_physics() -> None:
    accounting = ExecutionAccounting()

    accounting.record(
        empty_result(error="rejected action"),
        LoadPeaks(),
    )

    assert accounting.results == 1
    assert accounting.errors == ["rejected action"]
    assert accounting.captured_steps == 0
    assert not accounting.integrity_passed


def test_uncaptured_physics_retained() -> None:
    accounting = ExecutionAccounting()

    accounting.record(
        empty_result(
            attempted=1,
            observed=1,
            error="capture failed",
        ),
        LoadPeaks(),
    )

    assert accounting.attempted_steps == 1
    assert accounting.observed_completed_steps == 1
    assert accounting.captured_steps == 0
    assert accounting.uncaptured_physics_steps == 1
    assert not accounting.integrity_passed


def test_uncertain_attempt_retained() -> None:
    accounting = ExecutionAccounting()

    accounting.record(
        empty_result(
            attempted=1,
            uncertain=1,
            error="uncertain physics advancement",
        ),
        LoadPeaks(),
    )

    assert accounting.accounting_uncertain_attempts == 1
    assert not accounting.integrity_passed


def test_noncontiguous_execution_detected() -> None:
    accounting = ExecutionAccounting(initial_step=80)

    accounting.record(
        empty_result(
            start_step=160,
            error="execution failed",
        ),
        LoadPeaks(),
    )

    assert "noncontiguous_execution_start" in accounting.integrity_violations


def test_empty_successful_execution_rejected() -> None:
    accounting = ExecutionAccounting()

    accounting.record(
        empty_result(),
        LoadPeaks(),
    )

    assert "empty_error_free_execution" in accounting.integrity_violations

    assert not accounting.integrity_passed
