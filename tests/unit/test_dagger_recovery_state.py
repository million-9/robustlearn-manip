"""Recovery-state contract and noninterference regression tests."""

from dataclasses import replace
from typing import TypedDict

import numpy as np
import pytest

from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
    PandaInsertionTaskConfig,
)
from robustlearn.dagger_recovery_state import (
    RecoveryContact,
    RecoveryLimits,
    RecoveryStateKind,
    capture_recovery_state,
    classify_recovery_state,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv


def test_capture_is_deterministic_and_nonmutating() -> None:
    env = PandaInsertionEnv()

    try:
        env.reset(seed=133001)

        data = env.simulation.data
        model = env.simulation.model

        data_fields = (
            "qpos",
            "qvel",
            "act",
            "ctrl",
            "qacc_warmstart",
            "qfrc_applied",
            "xfrc_applied",
            "sensordata",
            "site_xpos",
            "site_xmat",
        )

        before = {
            name: np.asarray(getattr(data, name)).copy()
            for name in data_fields
        }

        model_position = model.body_pos.copy()
        model_quaternion = model.body_quat.copy()
        time_before = float(data.time)

        first = capture_recovery_state(env)
        second = capture_recovery_state(env)

        assert first == second
        assert first.time_s == time_before
        assert float(data.time) == time_before

        for name, values in before.items():
            np.testing.assert_array_equal(
                getattr(data, name), values
            )

        np.testing.assert_array_equal(
            model.body_pos, model_position
        )

        np.testing.assert_array_equal(
            model.body_quat, model_quaternion
        )

        assert len(first.observation) == 23
        assert len(first.measured_joints_rad) == 7
        assert len(first.actuator_controls) == 8
        assert np.asarray(first.peg_tip_jacobian).shape == (6, 7)

        assert classify_recovery_state(
            first, RecoveryLimits()
        ) is RecoveryStateKind.CANDIDATE

    finally:
        env.close()


def test_capture_uses_randomized_live_fixture() -> None:
    config = PandaInsertionTaskConfig(
        randomization=PandaInsertionRandomizationConfig(
            enabled=True,
            receptacle_x_offset_m=FloatRange(0.0013, 0.0013),
            receptacle_y_offset_m=FloatRange(-0.0007, -0.0007),
            receptacle_yaw_offset_rad=FloatRange(0.08, 0.08),
        )
    )

    nominal = PandaInsertionEnv()
    shifted = PandaInsertionEnv(config=config)

    try:
        nominal.reset(seed=133002)
        shifted.reset(seed=133003)

        first = capture_recovery_state(nominal)
        second = capture_recovery_state(shifted)

        difference = (
            np.asarray(second.receptacle_position_m)
            - np.asarray(first.receptacle_position_m)
        )

        np.testing.assert_allclose(
            difference,
            [0.0013, -0.0007, 0.0],
            atol=1e-12,
            rtol=0.0,
        )

        assert (
            first.receptacle_rotation_world
            != second.receptacle_rotation_world
        )

    finally:
        nominal.close()
        shifted.close()


class StateClassificationChanges(TypedDict, total=False):
    insertion_depth_m: float
    wrist_force_magnitude_n: float
    task_success: bool
    task_failure: bool
    observation: tuple[float, ...]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {"insertion_depth_m": 0.015},
            RecoveryStateKind.EXCESSIVE_DEPTH,
        ),
        (
            {
                "insertion_depth_m": 0.016,
                "task_success": True,
            },
            RecoveryStateKind.EXCESSIVE_DEPTH,
        ),
        (
            {"wrist_force_magnitude_n": 50.0},
            RecoveryStateKind.FORCE_LIMIT,
        ),
        (
            {"task_failure": True},
            RecoveryStateKind.TERMINAL_FAILURE,
        ),
        (
            {"task_success": True},
            RecoveryStateKind.TERMINAL_SUCCESS,
        ),
        (
            {"insertion_depth_m": float("nan")},
            RecoveryStateKind.INVALID_STATE,
        ),
        (
            {"observation": (0.0,)},
            RecoveryStateKind.INVALID_STATE,
        ),
    ],
)
def test_state_classification(
    changes: StateClassificationChanges,
    expected: RecoveryStateKind,
) -> None:
    env = PandaInsertionEnv()

    try:
        env.reset(seed=133004)
        state = capture_recovery_state(env)

        candidate = replace(state, **changes)

        assert classify_recovery_state(
            candidate, RecoveryLimits()
        ) is expected

    finally:
        env.close()


def test_contact_classification_distinguishes_peg_and_finger() -> None:
    env = PandaInsertionEnv()

    try:
        env.reset(seed=133005)
        state = capture_recovery_state(env)

        contact = RecoveryContact(
            geom1_id=1,
            geom2_id=2,
            geom1_name="peg_collision",
            geom2_name="fixture_left_collision",
            body1_name="peg_tool",
            body2_name="insertion_fixture",
            distance_m=-0.00001,
            normal_force_n=1.0,
            tangential_force_n=0.0,
            force_magnitude_n=1.0,
            peg_fixture_contact=True,
        )

        peg_state = replace(state, contacts=(contact,))

        assert classify_recovery_state(
            peg_state, RecoveryLimits()
        ) is RecoveryStateKind.CANDIDATE

        finger_contact = replace(
            contact,
            geom1_name="finger_collision",
            body1_name="left_finger",
            peg_fixture_contact=False,
        )

        finger_state = replace(
            state, contacts=(finger_contact,)
        )

        assert classify_recovery_state(
            finger_state, RecoveryLimits()
        ) is RecoveryStateKind.UNINTENDED_CONTACT

    finally:
        env.close()


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_recovery_limits_reject_invalid_values(value: float) -> None:
    with pytest.raises(ValueError):
        RecoveryLimits(maximum_depth_m=value)


def test_nonfinite_live_state_is_rejected() -> None:
    env = PandaInsertionEnv()

    try:
        env.reset(seed=133006)
        env.simulation.data.ctrl[0] = np.nan

        with pytest.raises(ValueError, match="Nonfinite"):
            capture_recovery_state(env)

    finally:
        env.close()
