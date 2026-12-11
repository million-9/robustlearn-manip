"""Tests for detached V2 screened expert candidate generation."""

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from gymnasium.spaces import Box

from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import panda_arm_actuator_ids
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import V2ActionMode, decode_action
from robustlearn.v2_execution import V2ExecutionRuntime
from robustlearn.v2_expert import (
    V2LabelStatus,
    V2ScreenedExpert,
    build_expert_state,
    expert_label_contract,
    expert_label_contract_sha256,
)
from robustlearn.v2_observation import build_observation
from robustlearn.v2_termination import EpisodePhase, StopReason


@pytest.fixture
def env() -> Iterator[PandaInsertionEnv]:
    instance = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        yield instance
    finally:
        instance.close()


def make_expert(env: PandaInsertionEnv) -> V2ScreenedExpert:
    action_space = env.action_space

    assert isinstance(action_space, Box)

    ids = tuple(
        panda_arm_actuator_ids(env.simulation.model)
    )

    return V2ScreenedExpert(
        arm_lower_rad=action_space.low[list(ids)],
        arm_upper_rad=action_space.high[list(ids)],
        arm_ids=ids,
    )


def test_label_contract() -> None:
    contract = expert_label_contract()

    assert contract["live_simulator_access"] is False
    assert contract["training_label_acceptance"] is False
    assert contract["query_phase"] == "approach_only"

    fingerprint = expert_label_contract_sha256()

    assert len(fingerprint) == 64
    assert fingerprint == expert_label_contract_sha256()


@pytest.mark.parametrize(
    "mode",
    [V2ActionMode.ABSOLUTE, V2ActionMode.RESIDUAL],
)
def test_candidate_action_roundtrip(
    env: PandaInsertionEnv,
    mode: V2ActionMode,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139800)

    expert = make_expert(env)

    label = expert.query(boundary, mode)

    assert label.has_candidate, label.reason
    assert label.status is V2LabelStatus.CANDIDATE
    assert label.screening_eligible is True
    assert label.observation is boundary.observation
    assert not label.accepted_for_training

    assert label.absolute_target_rad is not None
    assert label.represented_action_rad is not None

    np.testing.assert_allclose(
        decode_action(
            label.observation,
            label.represented_action_rad,
            mode,
        ),
        label.absolute_target_rad,
        atol=1e-12,
        rtol=0.0,
    )


def test_expert_query_is_nonmutating(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139801)

    data = env.simulation.data

    positions = data.qpos.copy()
    velocities = data.qvel.copy()
    controls = data.ctrl.copy()
    sensors = data.sensordata.copy()
    sites = data.site_xpos.copy()
    rotations = data.site_xmat.copy()
    time_before = float(data.time)

    expert = make_expert(env)

    first = expert.query(boundary)
    second = expert.query(boundary)

    assert first.has_candidate, first.reason
    assert first == second

    np.testing.assert_array_equal(data.qpos, positions)
    np.testing.assert_array_equal(data.qvel, velocities)
    np.testing.assert_array_equal(data.ctrl, controls)
    np.testing.assert_array_equal(data.sensordata, sensors)
    np.testing.assert_array_equal(data.site_xpos, sites)
    np.testing.assert_array_equal(data.site_xmat, rotations)

    assert float(data.time) == time_before


def test_expert_query_after_physics_interval(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139802)

    expert = make_expert(env)

    label = expert.query(boundary)

    assert label.represented_action_rad is not None

    execution = runtime.execute_action(
        label.observation,
        label.represented_action_rad,
        label.action_mode,
    )

    assert execution.error is None
    assert execution.captured_steps == 80

    next_label = expert.query(runtime.latest)

    assert next_label.has_candidate, next_label.reason
    assert next_label.observation.physics_step == 80
    assert next_label.observation is runtime.latest.observation


def test_expert_state_uses_current_telemetry(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139803)

    ids = tuple(
        panda_arm_actuator_ids(env.simulation.model)
    )

    action_space = env.action_space

    assert isinstance(action_space, Box)

    state = build_expert_state(
        boundary,
        arm_lower_rad=action_space.low[list(ids)],
        arm_upper_rad=action_space.high[list(ids)],
        arm_ids=ids,
    )

    current = boundary.telemetry.current
    transition = boundary.telemetry.transition

    assert state.measured_joints_rad == current.joint_positions_rad

    assert state.peg_tip_jacobian == current.peg_tip_jacobian

    assert state.contacts == transition.contacts

    assert state.wrist_force_world_n == transition.wrist_force_world_n

    assert state.previous_arm_targets_rad == (
        current.previous_arm_targets_rad
    )

    np.testing.assert_array_equal(
        state.observation,
        boundary.observation.as_array()[:23],
    )


@pytest.mark.parametrize(
    "phase",
    [EpisodePhase.SETTLING, EpisodePhase.DWELL],
)
def test_hold_phase_abstention(
    env: PandaInsertionEnv,
    phase: EpisodePhase,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139804)

    modified = replace(
        boundary,
        decision=replace(
            boundary.decision,
            phase=phase,
        ),
    )

    label = make_expert(env).query(modified)

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None
    assert "active approach" in label.reason


def test_terminal_boundary_abstention(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139805)

    modified = replace(
        boundary,
        decision=replace(
            boundary.decision,
            phase=EpisodePhase.FINISHED,
            terminated=True,
            reason=StopReason.SUCCESS,
        ),
    )

    label = make_expert(env).query(modified)

    assert label.status is V2LabelStatus.ABSTAIN
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None


def test_mismatched_observation_rejected(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139806)

    values = boundary.observation.as_array()
    values[0] += np.float32(0.01)

    modified = replace(
        boundary,
        observation=replace(
            boundary.observation,
            values=tuple(float(value) for value in values),
        ),
    )

    label = make_expert(env).query(modified)

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert "telemetry disagree" in label.reason


def test_mismatched_decision_step_rejected(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139807)

    modified = replace(
        boundary,
        decision=replace(
            boundary.decision,
            physics_step=1,
        ),
    )

    label = make_expert(env).query(modified)

    assert not label.has_candidate
    assert "step disagree" in label.reason


def test_inconsistent_actuator_context_rejected(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139808)

    previous = list(
        boundary.telemetry.current.previous_arm_targets_rad
    )

    previous[6] += 0.005

    telemetry = replace(
        boundary.telemetry,
        current=replace(
            boundary.telemetry.current,
            previous_arm_targets_rad=tuple(previous),
        ),
    )

    modified = replace(
        boundary,
        telemetry=telemetry,
        observation=build_observation(telemetry),
    )

    label = make_expert(env).query(modified)

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert "actuator controls disagree" in label.reason


def test_invalid_jacobian_rejected(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139809)

    jacobian = tuple(
        tuple(float("nan") for _ in range(7))
        for _ in range(6)
    )

    telemetry = replace(
        boundary.telemetry,
        current=replace(
            boundary.telemetry.current,
            peg_tip_jacobian=jacobian,
        ),
    )

    modified = replace(
        boundary,
        telemetry=telemetry,
    )

    label = make_expert(env).query(modified)

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert "Jacobian" in label.reason


def test_invalid_actuator_limits_rejected() -> None:
    with pytest.raises(ValueError, match="limits"):
        V2ScreenedExpert(
            arm_lower_rad=np.ones(7),
            arm_upper_rad=-np.ones(7),
            arm_ids=tuple(range(7)),
        )


def test_invalid_actuator_mapping_rejected() -> None:
    with pytest.raises(ValueError, match="mapping"):
        V2ScreenedExpert(
            arm_lower_rad=-np.ones(7),
            arm_upper_rad=np.ones(7),
            arm_ids=(0,) * 7,
        )


def test_detached_query_does_not_require_live_environment() -> None:
    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        runtime = V2ExecutionRuntime(env)
        boundary = runtime.reset(seed=139810)
        expert = make_expert(env)
    finally:
        env.close()

    label = expert.query(boundary)

    assert label.has_candidate, label.reason
    assert label.observation is boundary.observation
    assert not label.accepted_for_training
