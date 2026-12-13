"""Regression tests for the V2 telemetry sampling contract."""

from dataclasses import FrozenInstanceError

import mujoco
import numpy as np
import pytest
from numpy.typing import NDArray

from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.dagger_recovery_state import read_recovery_contacts
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import panda_site_spatial_jacobian
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_telemetry import (
    STATE_SPEC,
    TelemetrySampleKind,
    V2TelemetrySampler,
    telemetry_contract,
    telemetry_contract_sha256,
)

FloatArray = NDArray[np.float64]


@pytest.fixture
def env() -> PandaInsertionEnv:
    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_x_offset_m=FloatRange(0.0009, 0.0009),
        receptacle_y_offset_m=FloatRange(-0.0006, -0.0006),
        receptacle_yaw_offset_rad=FloatRange(
            float(np.deg2rad(7.0)),
            float(np.deg2rad(7.0)),
        ),
    )

    return PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config(
            randomization=randomization
        ),
    )


def integration_state(env: PandaInsertionEnv) -> FloatArray:
    model = env.simulation.model
    data = env.simulation.data

    values = np.empty(
        mujoco.mj_stateSize(model, STATE_SPEC),
        dtype=np.float64,
    )

    mujoco.mj_getState(
        model, data, values, STATE_SPEC
    )

    return values


def test_contract_fingerprint() -> None:
    assert telemetry_contract() == telemetry_contract()

    fingerprint = telemetry_contract_sha256()

    assert len(fingerprint) == 64
    assert fingerprint == telemetry_contract_sha256()

    assert telemetry_contract()["integrator"] == "implicitfast"

    assert not telemetry_contract()[
        "scratch_dynamics_recomputation"
    ]


def test_reset_required(env: PandaInsertionEnv) -> None:
    sampler = V2TelemetrySampler(env)

    with pytest.raises(RuntimeError, match="requires reset"):
        _ = sampler.latest

    with pytest.raises(RuntimeError, match="requires reset"):
        sampler.advance(env.simulation.data.ctrl.copy())


def test_reset_sample(env: PandaInsertionEnv) -> None:
    sampler = V2TelemetrySampler(env)
    sample = sampler.reset(seed=139100)

    assert sample.physics_step == 0
    assert sample.current.time_s == 0.0
    assert sample.transition.kind is TelemetrySampleKind.RESET
    assert sample.transition.configuration_time_s == 0.0
    assert sample.transition.available_time_s == 0.0
    assert sample.transition.transition_start_s is None
    assert sample.transition.transition_end_s is None

    assert (
        sample.current.joint_positions_rad
        == sample.transition.sampled_joint_positions_rad
    )

    assert (
        sample.current.joint_velocities_rad_s
        == sample.transition.sampled_joint_velocities_rad_s
    )

    assert sample.contract_sha256 == telemetry_contract_sha256()


def test_completed_transition(env: PandaInsertionEnv) -> None:
    sampler = V2TelemetrySampler(env)
    initial = sampler.reset(seed=139100)

    command = env.simulation.data.ctrl.copy()
    command[3] -= 0.01

    sample = sampler.advance(command)

    assert sample.physics_step == 1

    assert sample.transition.kind is (
        TelemetrySampleKind.COMPLETED_TRANSITION
    )

    assert sample.transition.transition_start_s == 0.0
    assert sample.transition.transition_end_s == pytest.approx(0.002)
    assert sample.current.time_s == pytest.approx(0.002)

    assert sample.transition.configuration_time_s == 0.0

    assert sample.transition.available_time_s == (
        sample.current.time_s
    )

    assert (
        sample.transition.sampled_joint_positions_rad
        == initial.current.joint_positions_rad
    )

    assert (
        sample.transition.sampled_joint_velocities_rad_s
        == initial.current.joint_velocities_rad_s
    )

    np.testing.assert_array_equal(
        sample.transition.actuator_controls,
        command,
    )


def test_current_kinematics_matches_full_forward(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)

    sampler.reset(seed=139100)

    command = env.simulation.data.ctrl.copy()
    command[3] -= 0.02
    command[5] += 0.015

    for _ in range(20):
        sample = sampler.advance(command)

    model = env.simulation.model
    scratch = mujoco.MjData(model)

    mujoco.mj_setState(
        model,
        scratch,
        integration_state(env),
        STATE_SPEC,
    )

    mujoco.mj_forward(model, scratch)

    for name, position, rotation in (
        (
            "peg_tip",
            sample.current.peg_tip_position_m,
            sample.current.peg_rotation_world,
        ),
        (
            "receptacle_center",
            sample.current.receptacle_position_m,
            sample.current.receptacle_rotation_world,
        ),
    ):
        site_id = int(
            mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_SITE,
                name,
            )
        )

        np.testing.assert_array_equal(
            position,
            scratch.site_xpos[site_id],
        )

        np.testing.assert_array_equal(
            rotation,
            scratch.site_xmat[site_id].reshape(3, 3),
        )

    np.testing.assert_array_equal(
        sample.current.peg_tip_jacobian,
        panda_site_spatial_jacobian(
            model, scratch, "peg_tip"
        ),
    )

    expected_twist = (
        np.asarray(sample.current.peg_tip_jacobian)
        @ np.asarray(sample.current.joint_velocities_rad_s)
    )

    np.testing.assert_allclose(
        sample.current.peg_tip_linear_velocity_world_m_s,
        expected_twist[:3],
        atol=1e-12,
        rtol=0.0,
    )

    np.testing.assert_allclose(
        sample.current.peg_tip_angular_velocity_world_rad_s,
        expected_twist[3:],
        atol=1e-12,
        rtol=0.0,
    )


def test_wrench_uses_original_rotation(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)
    sampler.reset(seed=139100)

    command = env.simulation.data.ctrl.copy()
    command[6] += 0.02

    for _ in range(10):
        sample = sampler.advance(command)

    sensors = env.simulation.sensor_snapshot()

    model = env.simulation.model
    data = env.simulation.data

    site_id = int(
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            "panda_wrist_ft",
        )
    )

    rotation = data.site_xmat[site_id].reshape(3, 3)

    np.testing.assert_array_equal(
        sample.transition.wrist_force_local_n,
        sensors.wrist_force,
    )

    np.testing.assert_array_equal(
        sample.transition.wrist_torque_local_nm,
        sensors.wrist_torque,
    )

    np.testing.assert_array_equal(
        sample.transition.wrist_rotation_world,
        rotation,
    )

    np.testing.assert_array_equal(
        sample.transition.wrist_force_world_n,
        rotation @ sensors.wrist_force,
    )

    np.testing.assert_array_equal(
        sample.transition.wrist_torque_world_nm,
        rotation @ sensors.wrist_torque,
    )

    assert sample.transition.contacts == read_recovery_contacts(env)


def test_latest_is_read_only(env: PandaInsertionEnv) -> None:
    sampler = V2TelemetrySampler(env)
    sample = sampler.reset(seed=139100)

    before = integration_state(env)

    sensors_before = env.simulation.data.sensordata.copy()
    positions_before = env.simulation.data.site_xpos.copy()

    for _ in range(10):
        assert sampler.latest is sample

    np.testing.assert_array_equal(
        integration_state(env),
        before,
    )

    np.testing.assert_array_equal(
        env.simulation.data.sensordata,
        sensors_before,
    )

    np.testing.assert_array_equal(
        env.simulation.data.site_xpos,
        positions_before,
    )


def test_sample_is_immutable(env: PandaInsertionEnv) -> None:
    sampler = V2TelemetrySampler(env)
    sample = sampler.reset(seed=139100)

    with pytest.raises(FrozenInstanceError):
        # Deliberately violate immutability for runtime validation.
        sample.physics_step = 100  # type: ignore[misc]

    assert isinstance(
        sample.current.joint_positions_rad,
        tuple,
    )

    assert isinstance(
        sample.current.peg_tip_jacobian[0],
        tuple,
    )


def test_previous_sample_remains_detached(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)
    sample = sampler.reset(seed=139100)

    original = sample.current.joint_positions_rad

    command = env.simulation.data.ctrl.copy()
    command[3] -= 0.02

    for _ in range(10):
        later = sampler.advance(command)

    assert sample.current.joint_positions_rad == original
    assert sample.physics_step == 0
    assert later.physics_step == 10

    assert later.current.joint_positions_rad != original


@pytest.mark.parametrize(
    "invalid_command",
    [
        np.zeros(7),
        np.full(8, np.nan),
        np.full(8, np.inf),
        np.full(8, 1000.0),
    ],
)
def test_invalid_command_does_not_step(
    env: PandaInsertionEnv,
    invalid_command: FloatArray,
) -> None:
    sampler = V2TelemetrySampler(env)
    initial = sampler.reset(seed=139100)

    before = integration_state(env)

    with pytest.raises(ValueError):
        sampler.advance(invalid_command)

    np.testing.assert_array_equal(
        integration_state(env),
        before,
    )

    assert sampler.latest is initial


def test_external_step_is_detected(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)
    sampler.reset(seed=139100)

    env.simulation.step(1)

    with pytest.raises(RuntimeError, match="changed outside"):
        sampler.advance(env.simulation.data.ctrl.copy())

    with pytest.raises(RuntimeError, match="requires reset"):
        _ = sampler.latest


def test_external_command_change_is_detected(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)
    sampler.reset(seed=139100)

    env.simulation.data.ctrl[3] -= 0.01

    with pytest.raises(RuntimeError, match="changed outside"):
        sampler.advance(env.simulation.data.ctrl.copy())


def test_external_fixture_change_is_detected(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)
    sampler.reset(seed=139100)

    fixture_id = int(
        mujoco.mj_name2id(
            env.simulation.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "insertion_fixture",
        )
    )

    assert fixture_id >= 0

    env.simulation.model.body_pos[fixture_id, 0] += 0.001

    with pytest.raises(RuntimeError, match="changed outside"):
        sampler.advance(env.simulation.data.ctrl.copy())


def test_reset_reestablishes_sequence(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)
    first = sampler.reset(seed=139100)

    command = env.simulation.data.ctrl.copy()
    command[3] -= 0.01

    sampler.advance(command)

    second = sampler.reset(seed=139100)

    assert first == second


def test_legacy_frame_skip_rejected() -> None:
    env = PandaInsertionEnv(frame_skip=5)

    with pytest.raises(ValueError, match="frame_skip=1"):
        V2TelemetrySampler(env)


def test_matched_physics_remains_identical(
    env: PandaInsertionEnv,
) -> None:
    reference = PandaInsertionEnv(config=env.config)

    sampler = V2TelemetrySampler(env)

    sampler.reset(seed=139100)
    reference.reset(seed=139100)

    command = env.simulation.data.ctrl.copy()

    command[3] -= 0.02
    command[5] += 0.015
    command[6] += 0.01

    for step in range(80):
        sample = sampler.advance(command)

        reference.simulation.data.ctrl[:] = command
        reference.simulation.step(1)

        np.testing.assert_array_equal(
            integration_state(env),
            integration_state(reference),
        )

        np.testing.assert_array_equal(
            env.simulation.data.sensordata,
            reference.simulation.data.sensordata,
        )

        np.testing.assert_array_equal(
            env.simulation.data.site_xpos,
            reference.simulation.data.site_xpos,
        )

        np.testing.assert_array_equal(
            env.simulation.data.site_xmat,
            reference.simulation.data.site_xmat,
        )

        assert sample.physics_step == step + 1

        assert (
            sample.transition.contacts
            == read_recovery_contacts(reference)
        )
