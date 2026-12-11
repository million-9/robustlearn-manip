"""Tests for explicit recovery eligibility and abstention."""

from dataclasses import replace

import numpy as np
import pytest

from robustlearn.bc_representation import BCRepresentationConfig
from robustlearn.dagger_recovery_expert import (
    RecoveryInsertionExpert,
    RecoveryPhase,
)
from robustlearn.dagger_recovery_screen import (
    RecoveryScreenConfig,
    RecoveryScreenResult,
    RecoveryScreenStatus,
    ScreenedRecoveryExpert,
    screen_recovery_state,
)
from robustlearn.dagger_recovery_state import (
    RecoveryContact,
    RecoveryState,
    capture_recovery_state,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE

PROFILE = DEEP_INSERTION_PROFILE

LIMITS = PROFILE.recovery_limits()

CONFIG = RecoveryScreenConfig()

REPRESENTATION = BCRepresentationConfig(
    name="screening_test",
    action_mode="residual",
)


@pytest.fixture
def state() -> RecoveryState:
    env = PandaInsertionEnv(
        config=PROFILE.task_config()
    )

    try:
        env.reset(seed=133900)

        return capture_recovery_state(env)

    finally:
        env.close()


def contact(
    force_n: float,
    *,
    intended: bool = True,
) -> RecoveryContact:
    return RecoveryContact(
        geom1_id=0,
        geom2_id=1,
        geom1_name="peg_collision",
        geom2_name="fixture_collision",
        body1_name="peg_tool",
        body2_name="insertion_fixture",
        distance_m=-0.00001,
        normal_force_n=force_n,
        tangential_force_n=0.0,
        force_magnitude_n=force_n,
        peg_fixture_contact=intended,
    )


def screen(state: RecoveryState) -> RecoveryScreenResult:
    return screen_recovery_state(
        state,
        limits=LIMITS,
        config=CONFIG,
    )


def test_nominal_state_is_eligible(
    state: RecoveryState,
) -> None:
    result = screen(state)

    assert result.eligible
    assert result.status is RecoveryScreenStatus.ELIGIBLE
    assert result.reasons == ()
    assert result.peg_normal_load_n == 0.0


def test_unloaded_deep_state_is_not_excluded(
    state: RecoveryState,
) -> None:
    result = screen(
        replace(
            state,
            insertion_depth_m=0.040,
        )
    )

    assert result.eligible


@pytest.mark.parametrize(
    ("depth", "eligible"),
    [
        (0.014999, True),
        (0.015, True),
        (0.015001, False),
        (0.040, False),
    ],
)
def test_loaded_depth_boundary(
    state: RecoveryState,
    depth: float,
    eligible: bool,
) -> None:
    result = screen(
        replace(
            state,
            insertion_depth_m=depth,
            contacts=(contact(2.0),),
        )
    )

    assert result.eligible is eligible

    if not eligible:
        assert result.reasons == (
            "unsupported_loaded_depth",
        )


@pytest.mark.parametrize(
    ("lateral", "eligible"),
    [
        (0.001499, True),
        (0.0015, False),
        (0.001501, False),
    ],
)
def test_loaded_lateral_boundary(
    state: RecoveryState,
    lateral: float,
    eligible: bool,
) -> None:
    result = screen(
        replace(
            state,
            insertion_depth_m=0.005,
            lateral_error_m=lateral,
            contacts=(contact(2.0),),
        )
    )

    assert result.eligible is eligible

    if not eligible:
        assert result.reasons == (
            "unsupported_loaded_lateral_error",
        )


@pytest.mark.parametrize(
    ("force", "eligible"),
    [
        (24.999, True),
        (25.0, False),
        (25.001, False),
    ],
)
def test_summed_normal_load_boundary(
    state: RecoveryState,
    force: float,
    eligible: bool,
) -> None:
    result = screen(
        replace(
            state,
            contacts=(
                contact(force / 2),
                contact(force / 2),
            ),
        )
    )

    assert result.eligible is eligible

    assert result.peg_normal_load_n == pytest.approx(
        force
    )


def test_all_unsupported_reasons_are_retained(
    state: RecoveryState,
) -> None:
    result = screen(
        replace(
            state,
            insertion_depth_m=0.020,
            lateral_error_m=0.0018,
            contacts=(contact(26.0),),
        )
    )

    assert result.status is RecoveryScreenStatus.UNSUPPORTED

    assert result.reasons == (
        "unsupported_loaded_depth",
        "unsupported_loaded_lateral_error",
        "unsupported_peg_normal_load",
    )


def test_unintended_contact_precedes_screening(
    state: RecoveryState,
) -> None:
    result = screen(
        replace(
            state,
            contacts=(
                contact(2.0, intended=False),
                contact(30.0),
            ),
        )
    )

    assert result.status is (
        RecoveryScreenStatus.INELIGIBLE_STATE
    )

    assert result.reasons == ("unintended_contact",)


def test_terminal_success_precedes_screening(
    state: RecoveryState,
) -> None:
    result = screen(
        replace(
            state,
            task_success=True,
            insertion_depth_m=0.045,
        )
    )

    assert not result.eligible
    assert result.reasons == ("terminal_success",)


def test_force_limit_precedes_screening(
    state: RecoveryState,
) -> None:
    result = screen(
        replace(
            state,
            wrist_force_magnitude_n=50.0,
        )
    )

    assert not result.eligible
    assert result.reasons == ("force_limit",)


def test_excessive_depth_precedes_screening(
    state: RecoveryState,
) -> None:
    result = screen(
        replace(
            state,
            insertion_depth_m=0.050,
            contacts=(contact(2.0),),
        )
    )

    assert not result.eligible
    assert result.reasons == ("excessive_depth",)


def test_screened_expert_preserves_eligible_proposal(
    state: RecoveryState,
) -> None:
    original = RecoveryInsertionExpert()

    screened = ScreenedRecoveryExpert(
        expert=original
    )

    expected = original.query(
        state,
        REPRESENTATION,
    )

    result = screened.query(
        state,
        REPRESENTATION,
    )

    assert result.screening.eligible
    assert result.proposal == expected


def test_unsupported_state_has_no_action(
    state: RecoveryState,
) -> None:
    result = ScreenedRecoveryExpert().query(
        replace(
            state,
            insertion_depth_m=0.030,
            contacts=(contact(4.0),),
        ),
        REPRESENTATION,
    )

    assert not result.screening.eligible
    assert result.proposal.phase is RecoveryPhase.ABSTAIN

    label = result.proposal.label

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None
    assert label.reason == "unsupported_loaded_depth"


def test_terminal_state_has_no_action(
    state: RecoveryState,
) -> None:
    result = ScreenedRecoveryExpert().query(
        replace(
            state,
            task_success=True,
            insertion_depth_m=0.045,
        ),
        REPRESENTATION,
    )

    assert not result.proposal.label.has_candidate

    assert (
        result.proposal.label.absolute_target_rad
        is None
    )


def test_screened_query_is_deterministic_and_read_only() -> None:
    env = PandaInsertionEnv(
        config=PROFILE.task_config()
    )

    try:
        env.reset(seed=133901)

        before = capture_recovery_state(env)

        controls = env.simulation.data.ctrl.copy()

        expert = ScreenedRecoveryExpert()

        first = expert.query(
            before,
            REPRESENTATION,
        )

        second = expert.query(
            before,
            REPRESENTATION,
        )

        assert first == second
        assert capture_recovery_state(env) == before

        np.testing.assert_array_equal(
            env.simulation.data.ctrl,
            controls,
        )

    finally:
        env.close()


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_screening_limit(
    value: float,
) -> None:
    with pytest.raises(ValueError):
        RecoveryScreenConfig(
            maximum_peg_normal_load_n=value
        )


def test_inconsistent_contact_threshold_rejected() -> None:
    with pytest.raises(ValueError):
        ScreenedRecoveryExpert(
            config=RecoveryScreenConfig(
                loaded_contact_threshold_n=0.02
            )
        )
