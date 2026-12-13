"""Deterministic tests for prospective experiment orchestration."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from robustlearn.prospective_recovery import HandoffRegime, PhysicalMeasurement
from robustlearn.prospective_recovery_runner import (
    Cohort,
    EpisodeRecord,
    HandoffRecord,
    HistoricalGenerator,
    Outcome,
    Scenario,
    begin_recovery,
    run_episode,
)


def scenario(cohort: Cohort = Cohort.INITIAL) -> Scenario:
    return Scenario(
        scenario_id="regression-only",
        cohort=cohort,
        condition="synthetic",
        environment_seed=140000,
        x_m=0.0001,
        y_m=-0.0002,
        yaw_rad=0.01,
        handoff_regime=(None if cohort is Cohort.INITIAL else HandoffRegime.LOADED_SHALLOW),
        checkpoint_training_seed=(42 if cohort is Cohort.HISTORICAL else None),
    )


def handoff(step: int = 80) -> HandoffRecord:
    measurement = PhysicalMeasurement(
        physics_step=step,
        depth_m=0.003,
        lateral_error_m=0.0005,
        orientation_error_rad=0.01,
        linear_speed_m_s=0.002,
        angular_speed_rad_s=0.01,
        tracking_error_rad=0.005,
        wrist_force_n=3.0,
        peg_normal_load_n=2.0,
        unintended_normal_load_n=0.0,
        loaded_peg_contact=True,
        unintended_loaded_contact=False,
    )

    return HandoffRecord(
        measurement=measurement,
        simulator_sha256="synthetic_simulator",
        boundary_sha256="synthetic_boundary",
        remaining_episode_steps=(measurement.remaining_episode_steps),
    )


def test_initial_execution_identity() -> None:
    assert scenario().execution_id == "regression-only"


def test_historical_execution_identity() -> None:
    assert scenario(Cohort.HISTORICAL).execution_id == "regression-only__seed-42"


def test_invalid_environment_seed() -> None:
    with pytest.raises(ValueError):
        replace(scenario(), environment_seed=-1)


def test_nonfinite_offset() -> None:
    with pytest.raises(ValueError):
        replace(scenario(), yaw_rad=float("nan"))


def test_initial_scenario_rejects_generation_regime() -> None:
    with pytest.raises(ValueError):
        replace(
            scenario(),
            handoff_regime=HandoffRegime.LOADED_SHALLOW,
        )


def test_generation_requires_regime() -> None:
    with pytest.raises(ValueError):
        replace(
            scenario(Cohort.CONTROLLED),
            handoff_regime=None,
        )


def test_historical_requires_checkpoint_identity() -> None:
    with pytest.raises(ValueError):
        replace(
            scenario(Cohort.HISTORICAL),
            checkpoint_training_seed=None,
        )


def test_unexpected_checkpoint_identity() -> None:
    with pytest.raises(ValueError):
        replace(
            scenario(Cohort.CONTROLLED),
            checkpoint_training_seed=42,
        )


def test_reserved_execution_blocked_before_reset() -> None:
    reserved = replace(
        scenario(),
        reserved_confirmatory=True,
    )

    with pytest.raises(
        ValueError,
        match="Reserved scenario",
    ):
        run_episode(reserved)


def test_missing_historical_policy_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Historical policy required",
    ):
        run_episode(scenario(Cohort.HISTORICAL))


def test_unexpected_historical_policy_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Unexpected historical policy",
    ):
        run_episode(
            scenario(),
            historical_policy=Mock(),
        )


def test_historical_generator_requires_p6() -> None:
    policy = Mock()

    policy.representation.name = "incorrect"
    policy.representation.action_mode = "residual"

    with pytest.raises(ValueError):
        HistoricalGenerator(policy)


def test_historical_generator_requires_residual_metadata() -> None:
    policy = Mock()

    policy.representation.name = "P6_residual_position_only"
    policy.representation.action_mode = "absolute"

    with pytest.raises(ValueError):
        HistoricalGenerator(policy)


def test_historical_generator_accepts_frozen_representation() -> None:
    policy = Mock()

    policy.representation.name = "P6_residual_position_only"
    policy.representation.action_mode = "residual"

    generator = HistoricalGenerator(policy)

    assert generator.policy is policy

    policy.predict.assert_not_called()


def test_no_handoff_retains_generation_failure() -> None:
    record = EpisodeRecord(scenario(Cohort.CONTROLLED))

    record.finish(
        Outcome.NO_HANDOFF,
        "generation_timeout",
    )

    assert record.outcome is Outcome.NO_HANDOFF
    assert record.generation_outcome == "no_handoff"
    assert record.recovery_outcome is None


def test_recovery_keeps_original_episode_step() -> None:
    record = EpisodeRecord(scenario(Cohort.CONTROLLED))

    captured = handoff(4000)

    begin_recovery(
        record,
        captured,
    )

    assert record.handoff is captured
    assert captured.remaining_episode_steps == 8000

    accounting = record.recovery_accounting

    assert accounting is not None
    assert accounting.initial_step == 4000
    assert accounting.expected_next_step == 4000
    assert record.generation_outcome == "valid_handoff"


def test_recovery_peaks_include_handoff() -> None:
    record = EpisodeRecord(scenario(Cohort.CONTROLLED))

    begin_recovery(record, handoff())

    assert record.recovery_peaks.samples == 1
    assert record.recovery_peaks.peak_wrist_force_n == 3.0
    assert record.recovery_peaks.peak_peg_normal_load_n == 2.0


def test_duplicate_recovery_initialization_rejected() -> None:
    record = EpisodeRecord(scenario(Cohort.CONTROLLED))

    begin_recovery(record, handoff())

    with pytest.raises(RuntimeError):
        begin_recovery(record, handoff())


def test_exclusion_does_not_discard_handoff() -> None:
    record = EpisodeRecord(scenario(Cohort.CONTROLLED))

    captured = handoff()

    begin_recovery(record, captured)

    record.screening_eligible = False

    record.finish(
        Outcome.SCREENING_EXCLUDED,
        "unsupported_loaded_depth",
    )

    assert record.handoff is captured
    assert record.generation_outcome == "valid_handoff"
    assert record.recovery_outcome == "screening_excluded"
    assert not record.screening_eligible


def test_initial_abstention_retains_eligibility() -> None:
    record = EpisodeRecord(scenario(Cohort.CONTROLLED))

    begin_recovery(record, handoff())

    record.screening_eligible = True

    record.finish(
        Outcome.INITIAL_EXPERT_ABSTENTION,
        "excessive_tracking_error",
    )

    assert record.screening_eligible
    assert record.recovery_outcome == "initial_expert_abstention"


def test_initial_condition_outcome_is_recovery_outcome() -> None:
    record = EpisodeRecord(scenario())

    record.finish(
        Outcome.PHYSICAL_TERMINATION_FAILURE,
        "force_limit",
    )

    assert record.generation_outcome is None
    assert record.recovery_outcome == "physical_termination_failure"


def test_generation_interruption_retained() -> None:
    record = EpisodeRecord(scenario(Cohort.HISTORICAL))

    record.finish(
        Outcome.INTERRUPTED,
        "keyboard_interrupt",
    )

    assert record.generation_outcome == "interrupted"
    assert record.recovery_outcome is None


def test_recovery_interruption_retains_generation_success() -> None:
    record = EpisodeRecord(scenario(Cohort.CONTROLLED))

    begin_recovery(record, handoff())

    record.finish(
        Outcome.INTERRUPTED,
        "keyboard_interrupt",
    )

    assert record.generation_outcome == "valid_handoff"
    assert record.recovery_outcome == "interrupted"
