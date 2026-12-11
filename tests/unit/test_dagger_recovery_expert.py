"""Recovery expert geometry, phase and label regression tests."""

import math
from dataclasses import replace
from typing import TypedDict

import numpy as np
import pytest

from robustlearn.bc_representation import BCRepresentationConfig
from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.dagger_recovery_expert import (
    RecoveryExpertConfig,
    RecoveryInsertionExpert,
    RecoveryPhase,
    _scale_feasible_joint_correction,
    square_peg_orientation_correction,
)
from robustlearn.dagger_recovery_state import (
    RecoveryContact,
    RecoveryState,
    capture_recovery_state,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE

REPRESENTATION = BCRepresentationConfig(
    name="recovery_candidate_test",
    action_mode="residual",
)

NOMINAL = np.asarray([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
])


def _rotation_z(angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)

    return np.asarray([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])


def _matrix_tuple(
    matrix: np.ndarray,
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(float(value) for value in row)
        for row in matrix
    )


@pytest.fixture
def state() -> RecoveryState:
    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        env.reset(seed=133400)
        return capture_recovery_state(env)
    finally:
        env.close()


@pytest.mark.parametrize("index", range(4))
def test_four_square_symmetric_orientations(index: int) -> None:
    peg = _rotation_z(
        index * math.pi / 2.0
    ) @ NOMINAL

    correction = square_peg_orientation_correction(
        peg,
        np.eye(3),
    )

    assert correction.error_angle_rad < 1e-7
    assert correction.symmetry_index == index

    np.testing.assert_allclose(
        correction.error_vector_world_rad,
        np.zeros(3),
        atol=1e-12,
    )


@pytest.mark.parametrize("yaw_deg", [-10.0, -7.0, 7.0, 10.0])
def test_world_frame_yaw_correction_sign(
    yaw_deg: float,
) -> None:
    correction = square_peg_orientation_correction(
        NOMINAL,
        _rotation_z(math.radians(yaw_deg)),
    )

    np.testing.assert_allclose(
        correction.error_vector_world_rad,
        [0.0, 0.0, math.radians(yaw_deg)],
        atol=1e-10,
    )


def test_nominal_state_proposes_insertion(
    state: RecoveryState,
) -> None:
    result = RecoveryInsertionExpert().query(
        state, REPRESENTATION
    )

    assert result.phase is RecoveryPhase.INSERT
    assert result.label.has_candidate

    assert result.desired_translation_m is not None

    direction = np.dot(
        result.desired_translation_m,
        state.insertion_axis_world,
    )

    assert direction < 0.0


@pytest.mark.parametrize("yaw", [-7.0, 7.0])
def test_real_randomized_reset_requires_orientation(
    yaw: float,
) -> None:
    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_yaw_offset_rad=FloatRange(
            math.radians(yaw),
            math.radians(yaw),
        ),
    )

    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config(
            randomization=randomization
        )
    )

    try:
        env.reset(seed=133401)

        before = capture_recovery_state(env)

        expert = RecoveryInsertionExpert()

        first = expert.query(before, REPRESENTATION)
        second = expert.query(before, REPRESENTATION)

        assert first == second
        assert first.phase is RecoveryPhase.ORIENT
        assert first.label.has_candidate

        assert first.orientation_error_rad is not None
        assert first.orientation_error_rad > math.radians(6)

        assert capture_recovery_state(env) == before

    finally:
        env.close()


def test_misalignment_inside_fixture_requires_retreat(
    state: RecoveryState,
) -> None:
    modified = replace(
        state,
        insertion_depth_m=0.004,
        lateral_error_m=0.001,
        lateral_vector_m=(0.001, 0.0, 0.0),
    )

    result = RecoveryInsertionExpert().query(
        modified, REPRESENTATION
    )

    assert result.phase is RecoveryPhase.RETREAT
    assert result.label.has_candidate
    assert result.desired_translation_m is not None

    assert np.dot(
        result.desired_translation_m,
        state.insertion_axis_world,
    ) > 0.0


def test_free_space_lateral_error_requires_alignment(
    state: RecoveryState,
) -> None:
    modified = replace(
        state,
        insertion_depth_m=-0.010,
        lateral_error_m=0.001,
        lateral_vector_m=(0.001, 0.0, 0.0),
    )

    result = RecoveryInsertionExpert().query(
        modified, REPRESENTATION
    )

    assert result.phase is RecoveryPhase.ALIGN
    assert result.label.has_candidate

    assert result.desired_translation_m is not None

    np.testing.assert_allclose(
        np.asarray(result.desired_translation_m),
        np.asarray([-0.001, 0.0, 0.0]),
        atol=1e-12,
    )


def test_orientation_error_near_opening_requires_retreat(
    state: RecoveryState,
) -> None:
    peg = np.asarray(state.peg_rotation_world)

    modified = replace(
        state,
        insertion_depth_m=-0.001,
        peg_rotation_world=_matrix_tuple(
            _rotation_z(math.radians(7)) @ peg
        ),
    )

    result = RecoveryInsertionExpert().query(
        modified, REPRESENTATION
    )

    assert result.phase is RecoveryPhase.RETREAT
    assert result.label.has_candidate


def test_moderate_lateral_force_triggers_retreat(
    state: RecoveryState,
) -> None:
    modified = replace(
        state,
        insertion_depth_m=0.008,
        wrist_force_world_n=(6.0, 0.0, 0.0),
        wrist_force_magnitude_n=6.0,
    )

    result = RecoveryInsertionExpert().query(
        modified, REPRESENTATION
    )

    assert result.phase is RecoveryPhase.RETREAT
    assert result.label.has_candidate


def test_loaded_peg_contact_triggers_retreat(
    state: RecoveryState,
) -> None:
    contact = RecoveryContact(
        geom1_id=1,
        geom2_id=2,
        geom1_name="peg_collision",
        geom2_name="fixture_right_collision",
        body1_name="peg_tool",
        body2_name="insertion_fixture",
        distance_m=-0.00001,
        normal_force_n=2.0,
        tangential_force_n=0.0,
        force_magnitude_n=2.0,
        peg_fixture_contact=True,
    )

    result = RecoveryInsertionExpert().query(
        replace(
            state,
            contacts=(contact,),
            insertion_depth_m=0.006,
        ),
        REPRESENTATION,
    )

    assert result.phase is RecoveryPhase.RETREAT
    assert result.label.has_candidate


class TerminalStateChanges(TypedDict, total=False):
    insertion_depth_m: float
    wrist_force_magnitude_n: float
    task_failure: bool
    task_success: bool


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {"insertion_depth_m": 0.050},
            "excessive_depth",
        ),
        (
            {"wrist_force_magnitude_n": 50.0},
            "force_limit",
        ),
        (
            {"task_failure": True},
            "terminal_failure",
        ),
        (
            {"task_success": True},
            "terminal_success",
        ),
    ],
)
def test_independent_termination_conditions_abstain(
    state: RecoveryState,
    changes: TerminalStateChanges,
    reason: str,
) -> None:
    result = RecoveryInsertionExpert().query(
        replace(state, **changes),
        REPRESENTATION,
    )

    assert result.phase is RecoveryPhase.ABSTAIN
    assert result.label.reason == reason
    assert not result.label.has_candidate
    assert result.label.absolute_target_rad is None


def test_profile_mismatch_abstains(
    state: RecoveryState,
) -> None:
    result = RecoveryInsertionExpert().query(
        replace(state, success_depth_m=0.010),
        REPRESENTATION,
    )

    assert result.phase is RecoveryPhase.ABSTAIN
    assert not result.label.has_candidate


def test_unsupported_jacobian_abstains(
    state: RecoveryState,
) -> None:
    modified = replace(
        state,
        peg_tip_jacobian=_matrix_tuple(
            np.zeros((6, 7))
        ),
    )

    result = RecoveryInsertionExpert().query(
        modified, REPRESENTATION
    )

    assert result.phase is RecoveryPhase.ABSTAIN
    assert result.label.reason == "no_effective_joint_correction"


def test_excessive_tracking_error_abstains(
    state: RecoveryState,
) -> None:
    previous = np.asarray(
        state.previous_arm_targets_rad
    )

    previous[0] += 0.1

    modified = replace(
        state,
        previous_arm_targets_rad=tuple(
            float(value) for value in previous
        ),
    )

    result = RecoveryInsertionExpert().query(
        modified, REPRESENTATION
    )

    assert result.phase is RecoveryPhase.ABSTAIN
    assert result.label.reason == "excessive_target_tracking_error"


def test_candidate_action_is_bounded_and_finite(
    state: RecoveryState,
) -> None:
    expert = RecoveryInsertionExpert()

    result = expert.query(state, REPRESENTATION)

    assert result.label.absolute_target_rad is not None

    target = np.asarray(
        result.label.absolute_target_rad
    )

    previous = np.asarray(
        state.previous_arm_targets_rad
    )

    assert target.shape == (7,)
    assert np.all(np.isfinite(target))

    assert np.max(
        np.abs(target - previous)
    ) <= expert.config.maximum_joint_step_rad + 1e-12

    assert np.all(target >= state.arm_lower_rad)
    assert np.all(target <= state.arm_upper_rad)

    assert result.label.represented_action_rad is not None

    np.testing.assert_allclose(
        np.asarray(result.label.represented_action_rad),
        target - np.asarray(state.observation[:7]),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_recovery_parameters(value: float) -> None:
    with pytest.raises(ValueError):
        RecoveryExpertConfig(damping=value)


def test_invalid_rotation_is_rejected() -> None:
    with pytest.raises(ValueError):
        square_peg_orientation_correction(
            np.zeros((3, 3)),
            np.eye(3),
        )


def test_adaptive_scaling_respects_tracking_headroom() -> None:
    measured = np.zeros(7)

    previous = np.zeros(7)
    previous[0] = 0.008

    requested = np.asarray([
        0.030, 0.015, -0.010, 0.0, 0.0, 0.0, 0.0,
    ])

    scaled = _scale_feasible_joint_correction(
        requested,
        previous,
        measured,
        np.full(7, -2.0),
        np.full(7, 2.0),
        maximum_joint_step_rad=0.03,
        maximum_tracking_error_rad=0.03,
    )

    expected_scale = 0.022 / 0.030

    np.testing.assert_allclose(
        scaled,
        requested * expected_scale,
        atol=1e-12,
        rtol=0.0,
    )

    target = previous + scaled

    assert np.max(np.abs(target - measured)) <= 0.03 + 1e-12


def test_adaptive_scaling_respects_joint_bound() -> None:
    measured = np.zeros(7)
    previous = measured.copy()

    upper = np.full(7, 2.0)
    upper[0] = 0.005

    requested = np.asarray([
        0.020, -0.010, 0.0, 0.0, 0.0, 0.0, 0.0,
    ])

    scaled = _scale_feasible_joint_correction(
        requested,
        previous,
        measured,
        np.full(7, -2.0),
        upper,
        maximum_joint_step_rad=0.03,
        maximum_tracking_error_rad=0.03,
    )

    np.testing.assert_allclose(
        scaled,
        requested * 0.25,
        atol=1e-12,
        rtol=0.0,
    )

    assert np.all(previous + scaled <= upper)


def test_adaptive_scaling_respects_maximum_joint_step() -> None:
    requested = np.asarray([
        0.060, -0.030, 0.0, 0.0, 0.0, 0.0, 0.0,
    ])

    scaled = _scale_feasible_joint_correction(
        requested,
        np.zeros(7),
        np.zeros(7),
        np.full(7, -2.0),
        np.full(7, 2.0),
        maximum_joint_step_rad=0.03,
        maximum_tracking_error_rad=0.05,
    )

    np.testing.assert_allclose(
        scaled,
        requested * 0.5,
        atol=1e-12,
        rtol=0.0,
    )


def test_adaptive_scaling_allows_inward_tracking_correction() -> None:
    previous = np.zeros(7)
    previous[0] = 0.03

    requested = np.asarray([
        -0.010, 0.005, 0.0, 0.0, 0.0, 0.0, 0.0,
    ])

    scaled = _scale_feasible_joint_correction(
        requested,
        previous,
        np.zeros(7),
        np.full(7, -2.0),
        np.full(7, 2.0),
        maximum_joint_step_rad=0.03,
        maximum_tracking_error_rad=0.03,
    )

    np.testing.assert_array_equal(
        scaled,
        requested,
    )


def test_adaptive_scaling_rejects_blocked_direction() -> None:
    previous = np.zeros(7)
    previous[0] = 0.03

    requested = np.asarray([
        0.010, 0.005, 0.0, 0.0, 0.0, 0.0, 0.0,
    ])

    scaled = _scale_feasible_joint_correction(
        requested,
        previous,
        np.zeros(7),
        np.full(7, -2.0),
        np.full(7, 2.0),
        maximum_joint_step_rad=0.03,
        maximum_tracking_error_rad=0.03,
    )

    np.testing.assert_array_equal(
        scaled,
        np.zeros(7),
    )


@pytest.mark.parametrize("yaw", [-7.0, 7.0])
def test_orientation_command_adapts_to_existing_tracking_error(
    yaw: float,
) -> None:
    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_yaw_offset_rad=FloatRange(
            math.radians(yaw),
            math.radians(yaw),
        ),
    )

    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config(
            randomization=randomization,
        ),
    )

    try:
        env.reset(seed=133401)

        state = capture_recovery_state(env)

        expert = RecoveryInsertionExpert()

        initial = expert.query(
            state,
            REPRESENTATION,
        )

        assert initial.label.has_candidate, initial.label.reason
        assert initial.label.absolute_target_rad is not None

        previous = np.asarray(
            state.previous_arm_targets_rad
        )

        measured = np.asarray(
            state.measured_joints_rad
        )

        initial_delta = (
            np.asarray(initial.label.absolute_target_rad)
            - previous
        )

        joint = int(np.argmax(np.abs(initial_delta)))

        previous[joint] += (
            0.008 * np.sign(initial_delta[joint])
        )

        controls = list(state.actuator_controls)
        controls[joint] = float(previous[joint])

        modified = replace(
            state,
            previous_arm_targets_rad=tuple(
                float(value) for value in previous
            ),
            actuator_controls=tuple(controls),
        )

        result = expert.query(
            modified,
            REPRESENTATION,
        )

        assert result.phase is RecoveryPhase.ORIENT
        assert result.label.has_candidate, result.label.reason
        assert result.label.absolute_target_rad is not None

        target = np.asarray(
            result.label.absolute_target_rad
        )

        adapted_delta = target - previous

        assert np.max(
            np.abs(target - measured)
        ) <= 0.03 + 1e-12

        assert np.max(
            np.abs(adapted_delta)
        ) < np.max(np.abs(initial_delta))

        assert np.dot(adapted_delta, initial_delta) > 0.0

        scale = (
            adapted_delta[joint]
            / initial_delta[joint]
        )

        assert 0.0 < scale < 1.0

        np.testing.assert_allclose(
            adapted_delta,
            initial_delta * scale,
            atol=1e-12,
            rtol=0.0,
        )

        assert capture_recovery_state(env) == state

    finally:
        env.close()


def test_small_insertion_error_is_corrected_without_retreat(
    state: RecoveryState,
) -> None:
    modified = replace(
        state,
        insertion_depth_m=0.005,
        lateral_error_m=0.0005,
        lateral_vector_m=(0.0005, 0.0, 0.0),
    )

    result = RecoveryInsertionExpert().query(
        modified,
        REPRESENTATION,
    )

    assert result.phase is RecoveryPhase.INSERT
    assert result.label.has_candidate, result.label.reason
    assert result.desired_translation_m is not None

    np.testing.assert_allclose(
        result.desired_translation_m,
        [-0.0002, 0.0, -0.001],
        atol=1e-12,
    )


def test_minor_orientation_error_does_not_force_retreat(
    state: RecoveryState,
) -> None:
    peg = np.asarray(state.peg_rotation_world)

    modified = replace(
        state,
        insertion_depth_m=0.005,
        peg_rotation_world=_matrix_tuple(
            _rotation_z(math.radians(0.75)) @ peg
        ),
    )

    result = RecoveryInsertionExpert().query(
        modified,
        REPRESENTATION,
    )

    assert result.phase is RecoveryPhase.INSERT
    assert result.label.has_candidate, result.label.reason
    assert result.desired_rotation_rad is not None

    assert np.linalg.norm(
        result.desired_rotation_rad
    ) > 0.0


def test_large_insertion_orientation_error_requires_retreat(
    state: RecoveryState,
) -> None:
    peg = np.asarray(state.peg_rotation_world)

    modified = replace(
        state,
        insertion_depth_m=0.005,
        peg_rotation_world=_matrix_tuple(
            _rotation_z(math.radians(2.0)) @ peg
        ),
    )

    result = RecoveryInsertionExpert().query(
        modified,
        REPRESENTATION,
    )

    assert result.phase is RecoveryPhase.RETREAT
    assert result.label.has_candidate, result.label.reason


def test_strict_alignment_remains_active_in_free_space(
    state: RecoveryState,
) -> None:
    modified = replace(
        state,
        insertion_depth_m=-0.010,
        lateral_error_m=0.0005,
        lateral_vector_m=(0.0005, 0.0, 0.0),
    )

    result = RecoveryInsertionExpert().query(
        modified,
        REPRESENTATION,
    )

    assert result.phase is RecoveryPhase.ALIGN
    assert result.label.has_candidate, result.label.reason


def test_retreat_threshold_must_exceed_alignment_tolerance() -> None:
    with pytest.raises(ValueError):
        RecoveryExpertConfig(
            retreat_lateral_threshold_m=0.0002
        )


def test_retreat_angle_must_exceed_orientation_tolerance() -> None:
    with pytest.raises(ValueError):
        RecoveryExpertConfig(
            retreat_orientation_threshold_rad=math.radians(0.25)
        )


def test_insertion_lateral_step_cannot_exceed_alignment_step() -> None:
    with pytest.raises(ValueError):
        RecoveryExpertConfig(
            insertion_lateral_step_m=0.002
        )
