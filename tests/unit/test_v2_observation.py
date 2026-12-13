"""Tests for the V2 O33 learner observation contract."""

from dataclasses import replace
from math import radians

import numpy as np
import pytest

from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.dagger_recovery_expert import (
    square_peg_orientation_correction,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_observation import (
    OBSERVATION_DIM,
    OBSERVATION_VERSION,
    ORIENTATION_SLICE,
    P6_INDICES,
    PREVIOUS_TARGET_SLICE,
    build_observation,
    observation_contract,
    observation_contract_sha256,
    tracking_error_rad,
    validate_observation,
)
from robustlearn.v2_telemetry import (
    V2Telemetry,
    V2TelemetrySampler,
)


def sample_at_yaw(yaw_deg: float) -> V2Telemetry:
    yaw = radians(yaw_deg)

    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_yaw_offset_rad=FloatRange(yaw, yaw),
    )

    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config(
            randomization=randomization
        ),
    )

    try:
        return V2TelemetrySampler(env).reset(seed=139400)
    finally:
        env.close()


@pytest.fixture
def telemetry() -> V2Telemetry:
    return sample_at_yaw(7.0)


def test_schema_identity() -> None:
    contract = observation_contract()

    assert contract["dimension"] == 33
    assert contract["dtype"] == "float32"
    assert contract["observation_version"] == OBSERVATION_VERSION
    assert contract["privileged_contact_features"] is False

    fingerprint = observation_contract_sha256()

    assert len(fingerprint) == 64
    assert fingerprint == observation_contract_sha256()


def test_ordered_observation_features(
    telemetry: V2Telemetry,
) -> None:
    observation = build_observation(telemetry)
    values = observation.as_array()

    assert values.shape == (OBSERVATION_DIM,)
    assert values.dtype == np.float32

    current = telemetry.current
    transition = telemetry.transition

    correction = square_peg_orientation_correction(
        current.peg_rotation_world,
        current.receptacle_rotation_world,
    )

    expected = np.concatenate(
        (
            current.joint_positions_rad,
            current.joint_velocities_rad_s,
            np.asarray(current.receptacle_position_m)
            - np.asarray(current.peg_tip_position_m),
            transition.wrist_force_world_n,
            transition.wrist_torque_world_nm,
            correction.error_vector_world_rad,
            current.previous_arm_targets_rad,
        )
    ).astype(np.float32)

    np.testing.assert_array_equal(values, expected)

    assert observation.physics_step == telemetry.physics_step
    assert observation.time_s == current.time_s
    assert (
        observation.wrench_configuration_time_s
        == transition.configuration_time_s
    )


def test_orientation_resolves_reset_aliasing() -> None:
    negative = build_observation(
        sample_at_yaw(-7.0)
    ).as_array()

    positive = build_observation(
        sample_at_yaw(7.0)
    ).as_array()

    np.testing.assert_array_equal(
        negative[:23],
        positive[:23],
    )

    np.testing.assert_array_equal(
        negative[list(P6_INDICES)],
        positive[list(P6_INDICES)],
    )

    assert not np.array_equal(
        negative[ORIENTATION_SLICE],
        positive[ORIENTATION_SLICE],
    )

    assert not np.array_equal(negative, positive)


def test_previous_command_context(
    telemetry: V2Telemetry,
) -> None:
    previous = list(
        telemetry.current.previous_arm_targets_rad
    )

    previous[6] += 0.005

    modified = replace(
        telemetry,
        current=replace(
            telemetry.current,
            previous_arm_targets_rad=tuple(previous),
        ),
    )

    original = build_observation(telemetry).as_array()
    changed = build_observation(modified).as_array()

    np.testing.assert_array_equal(
        original[:26],
        changed[:26],
    )

    assert not np.array_equal(
        original[PREVIOUS_TARGET_SLICE],
        changed[PREVIOUS_TARGET_SLICE],
    )


def test_tracking_error_is_derived(
    telemetry: V2Telemetry,
) -> None:
    observation = build_observation(telemetry)

    values = observation.as_array().astype(np.float64)

    np.testing.assert_array_equal(
        tracking_error_rad(observation),
        values[26:33] - values[:7],
    )


def test_observation_is_detached(
    telemetry: V2Telemetry,
) -> None:
    observation = build_observation(telemetry)

    first = observation.as_array()
    second = observation.as_array()

    first.fill(123.0)

    np.testing.assert_array_equal(
        observation.as_array(),
        second,
    )


def test_invalid_observation_dtype() -> None:
    with pytest.raises(ValueError, match="float32"):
        validate_observation(
            np.zeros(33, dtype=np.float64)
        )


@pytest.mark.parametrize("dimension", [10, 23, 26, 32, 34, 35])
def test_invalid_dimension(dimension: int) -> None:
    with pytest.raises(ValueError, match="dimension"):
        validate_observation(
            np.zeros(dimension, dtype=np.float32)
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_observation(value: float) -> None:
    invalid = np.zeros(33, dtype=np.float32)
    invalid[0] = value

    with pytest.raises(ValueError, match="Nonfinite"):
        validate_observation(invalid)


def test_telemetry_fingerprint_rejected(
    telemetry: V2Telemetry,
) -> None:
    modified = replace(
        telemetry,
        contract_sha256="invalid",
    )

    with pytest.raises(ValueError, match="fingerprint"):
        build_observation(modified)


def test_observation_fingerprint_rejected(
    telemetry: V2Telemetry,
) -> None:
    observation = build_observation(telemetry)

    invalid = replace(
        observation,
        contract_sha256="invalid",
    )

    with pytest.raises(ValueError, match="fingerprint"):
        invalid.as_array()


def test_invalid_sample_timing(
    telemetry: V2Telemetry,
) -> None:
    modified = replace(
        telemetry,
        physics_step=1,
    )

    with pytest.raises(ValueError, match="current time"):
        build_observation(modified)


def test_invalid_wrench_frames(
    telemetry: V2Telemetry,
) -> None:
    modified = replace(
        telemetry,
        transition=replace(
            telemetry.transition,
            wrist_force_world_n=(100.0, 0.0, 0.0),
        ),
    )

    with pytest.raises(ValueError, match="force frames"):
        build_observation(modified)


def test_nonfinite_physical_input(
    telemetry: V2Telemetry,
) -> None:
    modified = replace(
        telemetry,
        current=replace(
            telemetry.current,
            joint_positions_rad=(float("nan"),) * 7,
        ),
    )

    with pytest.raises(ValueError, match="Nonfinite"):
        build_observation(modified)


def test_float32_overflow_rejected(
    telemetry: V2Telemetry,
) -> None:
    modified = replace(
        telemetry,
        current=replace(
            telemetry.current,
            joint_positions_rad=(1e100,) * 7,
        ),
    )

    with pytest.raises(ValueError, match="Nonfinite"):
        build_observation(modified)


def test_invalid_orientation_rejected(
    telemetry: V2Telemetry,
) -> None:
    modified = replace(
        telemetry,
        current=replace(
            telemetry.current,
            peg_rotation_world=(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            ),
        ),
    )

    with pytest.raises(ValueError, match="Nonorthogonal"):
        build_observation(modified)


def test_completed_transition_observation() -> None:
    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        sampler = V2TelemetrySampler(env)
        sampler.reset(seed=139400)

        command = env.simulation.data.ctrl.copy()
        command[6] += 0.01

        for step in range(10):
            sample = sampler.advance(command)
            observation = build_observation(sample)

            assert observation.physics_step == step + 1

            assert (
                observation.time_s
                - observation.wrench_configuration_time_s
            ) == pytest.approx(0.002)

            np.testing.assert_array_equal(
                observation.as_array()[:7],
                np.asarray(
                    sample.current.joint_positions_rad,
                    dtype=np.float32,
                ),
            )

            np.testing.assert_array_equal(
                observation.as_array()[17:20],
                np.asarray(
                    sample.transition.wrist_force_world_n,
                    dtype=np.float32,
                ),
            )

    finally:
        env.close()
