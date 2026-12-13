"""Self-contained physical regressions for the V2 learning contract."""

import math

import mujoco
import numpy as np
import pytest
from numpy.typing import NDArray

from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.scripted_insertion import ClassicalInsertionExpert
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import V2ActionMode, decode_action
from robustlearn.v2_execution import (
    ExecutionResult,
    V2ExecutionRuntime,
)
from robustlearn.v2_expert import V2ScreenedExpert
from robustlearn.v2_termination import (
    DEFAULT_TERMINATION_CONFIG,
    StopReason,
    sample_from_telemetry,
)

PROFILE = DEEP_INSERTION_PROFILE
CONFIG = DEFAULT_TERMINATION_CONFIG


def integration_state(
    env: PandaInsertionEnv,
) -> NDArray[np.float64]:
    model = env.simulation.model
    data = env.simulation.data

    spec = mujoco.mjtState.mjSTATE_INTEGRATION

    values = np.empty(
        mujoco.mj_stateSize(model, spec),
        dtype=np.float64,
    )

    mujoco.mj_getState(model, data, values, spec)

    return values


def make_environment(
    x_m: float,
    y_m: float,
    yaw_deg: float,
) -> PandaInsertionEnv:
    yaw = math.radians(yaw_deg)

    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_x_offset_m=FloatRange(x_m, x_m),
        receptacle_y_offset_m=FloatRange(y_m, y_m),
        receptacle_yaw_offset_rad=FloatRange(yaw, yaw),
    )

    return PandaInsertionEnv(
        config=PROFILE.task_config(
            randomization=randomization,
        ),
    )


def assert_execution(
    result: ExecutionResult,
    runtime: V2ExecutionRuntime,
) -> None:
    assert result.error is None, result.error

    assert result.physics_accounting_complete
    assert result.accounting_uncertain_attempts == 0
    assert result.uncaptured_physics_steps == 0
    assert result.uncaptured_attempts == 0

    assert (
        result.attempted_steps
        == result.observed_completed_physics_steps
        == result.captured_steps
    )

    assert result.captured_steps > 0

    for offset, transition in enumerate(
        result.transitions,
        start=1,
    ):
        boundary = transition.boundary

        telemetry = boundary.telemetry

        assert (
            telemetry.physics_step
            == result.start_step + offset
        )

        assert (
            boundary.observation.physics_step
            == telemetry.physics_step
            == boundary.decision.physics_step
        )

        assert (
            boundary.actuator_context
            is runtime.actuator_context
        )

        assert transition.command == (
            telemetry.transition.actuator_controls
        )

        assert boundary.observation.as_array().shape == (33,)

        sample = sample_from_telemetry(telemetry)

        assert sample.depth_m < CONFIG.maximum_depth_m

        assert (
            sample.wrist_force_n
            < CONFIG.maximum_wrist_force_n
        )

        assert not sample.unintended_loaded_contact


def complete_with_expert(
    env: PandaInsertionEnv,
    runtime: V2ExecutionRuntime,
    mode: V2ActionMode,
) -> set[str]:
    expert = V2ScreenedExpert.from_actuator_context(
        runtime.actuator_context
    )

    phases: set[str] = set()

    while runtime.can_query_policy:
        boundary = runtime.latest

        before = integration_state(env)

        label = expert.query(boundary, mode)

        np.testing.assert_array_equal(
            before,
            integration_state(env),
        )

        assert label.has_candidate, label.reason
        assert label.screening_eligible is True
        assert not label.accepted_for_training

        assert label.observation is boundary.observation

        assert (
            label.actuator_context_sha256
            == runtime.actuator_context.sha256
        )

        assert label.absolute_target_rad is not None
        assert label.represented_action_rad is not None
        assert label.expert_phase is not None

        phases.add(label.expert_phase)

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

        result = runtime.execute_action(
            label.observation,
            label.represented_action_rad,
            mode,
        )

        assert_execution(result, runtime)

    assert runtime.decision.hold_required, runtime.decision

    hold_boundary = runtime.latest

    frozen_command = (
        hold_boundary.telemetry.transition.actuator_controls
    )

    hold_label = expert.query(hold_boundary, mode)

    assert not hold_label.has_candidate
    assert hold_label.absolute_target_rad is None
    assert hold_label.represented_action_rad is None

    result = runtime.execute_terminal_hold()

    assert_execution(result, runtime)

    for transition in result.transitions:
        assert transition.command == frozen_command

    assert runtime.decision.reason is StopReason.SUCCESS
    assert runtime.decision.terminated
    assert not runtime.decision.truncated

    assert runtime.decision.dwell_elapsed_steps == 80

    final = runtime.latest

    sample = sample_from_telemetry(final.telemetry)

    assert sample.depth_m >= CONFIG.target_depth_m
    assert sample.depth_m < CONFIG.maximum_depth_m

    assert (
        sample.lateral_error_m
        <= CONFIG.success_lateral_tolerance_m
    )

    assert (
        sample.orientation_error_rad
        <= CONFIG.orientation_tolerance_rad
    )

    assert (
        sample.linear_speed_m_s
        <= CONFIG.maximum_linear_speed_m_s
    )

    assert (
        sample.angular_speed_rad_s
        <= CONFIG.maximum_angular_speed_rad_s
    )

    before_terminal = integration_state(env)

    terminal_label = expert.query(final, mode)

    assert not terminal_label.has_candidate
    assert terminal_label.absolute_target_rad is None
    assert terminal_label.represented_action_rad is None
    assert not terminal_label.accepted_for_training

    with pytest.raises(RuntimeError):
        runtime.execute_action(
            final.observation,
            np.zeros(7),
            mode,
        )

    with pytest.raises(RuntimeError):
        runtime.execute_terminal_hold()

    np.testing.assert_array_equal(
        before_terminal,
        integration_state(env),
    )

    print(
        f"\nmode={mode.value}"
        f" | step={final.telemetry.physics_step}"
        f" | depth={sample.depth_m * 1000:.6f} mm"
        f" | lateral={sample.lateral_error_m * 1000:.6f} mm"
        f" | orientation={math.degrees(sample.orientation_error_rad):.6f} deg"
        f" | dwell={runtime.decision.dwell_elapsed_steps}"
        f" | phases={sorted(phases)}"
    )

    return phases


@pytest.mark.parametrize(
    ("x_m", "y_m", "yaw_deg", "seed", "mode", "expected_step"),
    [
        pytest.param(
            0.0,
            0.0,
            0.0,
            139500,
            V2ActionMode.ABSOLUTE,
            5208,
            id="nominal-absolute",
        ),
        pytest.param(
            0.0009,
            -0.0006,
            -7.0,
            139505,
            V2ActionMode.RESIDUAL,
            5686,
            id="combined-residual",
        ),
    ],
)
def test_production_settled_insertion(
    x_m: float,
    y_m: float,
    yaw_deg: float,
    seed: int,
    mode: V2ActionMode,
    expected_step: int,
) -> None:
    env = make_environment(x_m, y_m, yaw_deg)

    try:
        runtime = V2ExecutionRuntime(env)

        runtime.reset(seed=seed)

        phases = complete_with_expert(env, runtime, mode)

        assert "insert" in phases

        if yaw_deg != 0.0:
            assert "orient" in phases

        assert runtime.decision.physics_step == expected_step

    finally:
        env.close()



@pytest.mark.parametrize(
    ("x_m", "y_m", "seed", "handoff_step", "mode", "expected_step"),
    [
        pytest.param(
            0.0,
            0.0,
            133502,
            1840,
            V2ActionMode.ABSOLUTE,
            7768,
            id="loaded-yaw-absolute",
        ),
        pytest.param(
            0.0009,
            -0.0006,
            133504,
            2240,
            V2ActionMode.RESIDUAL,
            8405,
            id="loaded-combined-residual",
        ),
    ],
)
def test_production_loaded_contact_recovery(
    x_m: float,
    y_m: float,
    seed: int,
    handoff_step: int,
    mode: V2ActionMode,
    expected_step: int,
) -> None:
    env = make_environment(x_m, y_m, 7.0)

    try:
        runtime = V2ExecutionRuntime(env)

        runtime.reset(seed=seed)

        classical = ClassicalInsertionExpert()

        while runtime.decision.physics_step < handoff_step:
            assert runtime.can_query_policy

            boundary = runtime.latest

            current = boundary.telemetry.current
            transition = boundary.telemetry.transition

            center = np.asarray(
                current.receptacle_position_m,
                dtype=np.float64,
            )

            axis = np.asarray(
                current.insertion_axis_world,
                dtype=np.float64,
            )

            target = classical.joint_targets(
                current_joint_targets=np.asarray(
                    current.previous_arm_targets_rad,
                    dtype=np.float64,
                ),
                peg_tip_position=np.asarray(
                    current.peg_tip_position_m,
                    dtype=np.float64,
                ),
                receptacle_center_position=center,
                insertion_axis_position=center + 0.05 * axis,
                peg_tip_jacobian=np.asarray(
                    current.peg_tip_jacobian,
                    dtype=np.float64,
                ),
                success_insertion_depth_m=PROFILE.target_depth_m,
                wrist_force_world_n=np.asarray(
                    transition.wrist_force_world_n,
                    dtype=np.float64,
                ),
                failed=False,
            )

            result = runtime.execute_action(
                boundary.observation,
                target,
                V2ActionMode.ABSOLUTE,
            )

            assert_execution(result, runtime)
            assert result.schedule_completed

        assert runtime.decision.physics_step == handoff_step

        handoff = runtime.latest

        loaded = [
            contact
            for contact in handoff.telemetry.transition.contacts
            if (
                contact.peg_fixture_contact
                and contact.force_magnitude_n
                >= CONFIG.loaded_contact_threshold_n
            )
        ]

        assert loaded, "Expected physical loaded contact"

        expert = V2ScreenedExpert.from_actuator_context(
            runtime.actuator_context
        )

        first = expert.query(handoff, mode)

        assert first.has_candidate, first.reason
        assert first.screening_eligible is True
        assert first.expert_phase == "retreat"

        phases = complete_with_expert(env, runtime, mode)

        assert "retreat" in phases
        assert "orient" in phases
        assert "insert" in phases

        assert runtime.decision.physics_step == expected_step

    finally:
        env.close()
