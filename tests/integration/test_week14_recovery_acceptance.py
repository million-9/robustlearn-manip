"""Deterministic physical integration regressions for the V2 recovery expert."""

import math

import mujoco
import numpy as np
import pytest
from gymnasium.spaces import Box
from numpy.typing import NDArray

from robustlearn.bc_control_runtime import (
    schedule_actuator_commands,
    validate_actuator_command,
)
from robustlearn.bc_representation import BCRepresentationConfig
from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.dagger_recovery_expert import (
    RecoveryInsertionExpert,
    RecoveryPhase,
    square_peg_orientation_correction,
)
from robustlearn.dagger_recovery_screen import ScreenedRecoveryExpert
from robustlearn.dagger_recovery_state import (
    RecoveryState,
    RecoveryStateKind,
    capture_recovery_state,
    classify_recovery_state,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import panda_arm_actuator_ids
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE

PROFILE = DEEP_INSERTION_PROFILE
TIMING = PROFILE.timing
LIMITS = PROFILE.recovery_limits()

REPRESENTATION = BCRepresentationConfig(
    name="deep_expert_diagnostic_only",
    action_mode="residual",
)


def integration_state(
    env: PandaInsertionEnv,
) -> NDArray[np.float64]:
    """Capture MuJoCo integration state without advancing physics."""
    model = env.simulation.model
    data = env.simulation.data

    spec = mujoco.mjtState.mjSTATE_INTEGRATION

    values = np.empty(
        mujoco.mj_stateSize(model, spec),
        dtype=np.float64,
    )

    mujoco.mj_getState(
        model,
        data,
        values,
        spec,
    )

    return values


def orientation_error_deg(state: RecoveryState) -> float:
    correction = square_peg_orientation_correction(
        state.peg_rotation_world,
        state.receptacle_rotation_world,
    )

    return math.degrees(correction.error_angle_rad)


def assert_physical_sample(state: RecoveryState) -> None:
    """Check sampled monitoring independently of expert eligibility."""
    assert math.isfinite(state.insertion_depth_m)
    assert math.isfinite(state.lateral_error_m)
    assert math.isfinite(state.wrist_force_magnitude_n)

    assert state.insertion_depth_m < PROFILE.maximum_depth_m

    assert (
        state.wrist_force_magnitude_n
        < PROFILE.maximum_wrist_force_n
    )

    assert not state.task_failure

    for contact in state.contacts:
        assert math.isfinite(contact.force_magnitude_n)
        assert math.isfinite(contact.normal_force_n)

        # These controlled reference scenarios previously
        # completed without loaded peg or unintended contact.
        assert (
            contact.force_magnitude_n
            < LIMITS.loaded_contact_threshold_n
        ), contact


@pytest.mark.parametrize(
    ("x_m", "y_m", "yaw_deg", "seed"),
    [
        pytest.param(
            0.0,
            0.0,
            0.0,
            133500,
            id="nominal",
        ),
        pytest.param(
            0.0009,
            -0.0006,
            7.0,
            133504,
            id="combined-positive-yaw",
        ),
        pytest.param(
            0.0009,
            -0.0006,
            -7.0,
            133505,
            id="combined-negative-yaw",
        ),
    ],
)
def test_screened_expert_completes_deep_insertion(
    x_m: float,
    y_m: float,
    yaw_deg: float,
    seed: int,
) -> None:
    """Exercise the actual simulator and screened expert end to end."""
    yaw_rad = math.radians(yaw_deg)

    randomization = PandaInsertionRandomizationConfig(
        enabled=bool(x_m or y_m or yaw_rad),
        receptacle_x_offset_m=FloatRange(x_m, x_m),
        receptacle_y_offset_m=FloatRange(y_m, y_m),
        receptacle_yaw_offset_rad=FloatRange(yaw_rad, yaw_rad),
    )

    env = PandaInsertionEnv(
        config=PROFILE.task_config(
            randomization=randomization,
        ),
    )

    expert = ScreenedRecoveryExpert(
        expert=RecoveryInsertionExpert(
            profile=PROFILE,
        ),
    )

    phases: set[RecoveryPhase] = set()

    physics_steps = 0
    query_checks = 0
    peak_wrist_force_n = 0.0
    peak_peg_load_n = 0.0
    peak_unintended_load_n = 0.0

    try:
        TIMING.verify_physics_timestep(
            env.simulation.timestep
        )

        env.reset(seed=seed)

        model = env.simulation.model
        data = env.simulation.data

        arm_ids = panda_arm_actuator_ids(model)
        arm_indices = list(arm_ids)

        non_arm_indices = [
            index
            for index in range(8)
            if index not in arm_ids
        ]

        assert len(non_arm_indices) == 1

        assert isinstance(env.action_space, Box)

        lower = np.asarray(
            env.action_space.low,
            dtype=np.float64,
        )

        upper = np.asarray(
            env.action_space.high,
            dtype=np.float64,
        )

        state = capture_recovery_state(env)

        initial_non_arm_controls = np.asarray(
            state.actuator_controls,
            dtype=np.float64,
        )[non_arm_indices].copy()

        assert state.insertion_depth_m < 0.0
        assert_physical_sample(state)

        peak_wrist_force_n = state.wrist_force_magnitude_n

        assert classify_recovery_state(
            state,
            LIMITS,
        ) is RecoveryStateKind.CANDIDATE

        if yaw_deg != 0.0:
            assert orientation_error_deg(state) > 0.5

        reached_success = False

        for _ in range(TIMING.maximum_policy_updates):
            start = np.asarray(
                state.actuator_controls,
                dtype=np.float64,
            )

            before_query = integration_state(env)

            derived_before = (
                data.site_xpos.copy(),
                data.site_xmat.copy(),
                data.sensordata.copy(),
                model.body_pos.copy(),
                model.body_quat.copy(),
            )

            result = expert.query(
                state,
                REPRESENTATION,
            )

            np.testing.assert_array_equal(
                integration_state(env),
                before_query,
            )

            for before, after in zip(
                derived_before,
                (
                    data.site_xpos,
                    data.site_xmat,
                    data.sensordata,
                    model.body_pos,
                    model.body_quat,
                ),
                strict=True,
            ):
                np.testing.assert_array_equal(
                    before,
                    after,
                )

            query_checks += 1

            assert result.screening.eligible, (
                result.screening.reasons
            )

            proposal = result.proposal
            label = proposal.label

            assert label.has_candidate, label.reason
            assert label.absolute_target_rad is not None
            assert label.represented_action_rad is not None

            assert (
                label.policy_interval_ms
                == TIMING.policy_interval_ms
            )

            phases.add(proposal.phase)

            arm_target = np.asarray(
                label.absolute_target_rad,
                dtype=np.float64,
            )

            represented = np.asarray(
                label.represented_action_rad,
                dtype=np.float64,
            )

            assert arm_target.shape == (7,)
            assert represented.shape == (7,)

            assert np.all(np.isfinite(arm_target))
            assert np.all(np.isfinite(represented))

            np.testing.assert_allclose(
                represented,
                arm_target - np.asarray(state.observation[:7]),
                atol=1e-12,
                rtol=0.0,
            )

            target = start.copy()
            target[arm_indices] = arm_target

            commands = schedule_actuator_commands(
                start,
                target,
                lower,
                upper,
                TIMING,
                arm_ids,
            )

            assert commands.shape == (
                TIMING.physics_steps_per_policy_update,
                8,
            )

            expected_first = start.copy()

            expected_first[arm_indices] += (
                target[arm_indices] - start[arm_indices]
            ) / TIMING.interpolation_steps

            np.testing.assert_allclose(
                commands[0],
                expected_first,
                atol=1e-12,
                rtol=0.0,
            )

            np.testing.assert_array_equal(
                commands[TIMING.interpolation_steps - 1],
                target,
            )

            np.testing.assert_array_equal(
                commands[TIMING.interpolation_steps - 1:],
                np.repeat(
                    target[np.newaxis, :],
                    (
                        TIMING.physics_steps_per_policy_update
                        - TIMING.interpolation_steps
                        + 1
                    ),
                    axis=0,
                ),
            )

            for command in commands:
                validate_actuator_command(
                    command,
                    lower,
                    upper,
                )

                np.testing.assert_array_equal(
                    command[non_arm_indices],
                    initial_non_arm_controls,
                )

                _, _, terminated, truncated, _ = env.step(
                    command
                )

                physics_steps += 1

                state = capture_recovery_state(env)

                assert_physical_sample(state)

                np.testing.assert_array_equal(
                    data.ctrl[non_arm_indices],
                    initial_non_arm_controls,
                )

                peak_wrist_force_n = max(
                    peak_wrist_force_n,
                    state.wrist_force_magnitude_n,
                )

                peak_peg_load_n = max(
                    peak_peg_load_n,
                    sum(
                        contact.normal_force_n
                        for contact in state.contacts
                        if contact.peg_fixture_contact
                    ),
                )

                peak_unintended_load_n = max(
                    peak_unintended_load_n,
                    sum(
                        contact.normal_force_n
                        for contact in state.contacts
                        if not contact.peg_fixture_contact
                    ),
                )

                kind = classify_recovery_state(
                    state,
                    LIMITS,
                )

                if kind is RecoveryStateKind.TERMINAL_SUCCESS:
                    assert terminated
                    assert not truncated

                    assert orientation_error_deg(state) <= (
                        0.5 + 1e-9
                    )

                    reached_success = True
                    break

                assert kind is RecoveryStateKind.CANDIDATE, kind
                assert not terminated
                assert not truncated

            if reached_success:
                break

        assert reached_success, (
            f"Depth: {state.insertion_depth_m * 1000:.3f} mm"
        )

        assert state.task_success
        assert state.insertion_depth_m >= PROFILE.target_depth_m

        assert (
            state.lateral_error_m
            <= PROFILE.success_lateral_tolerance_m
        )

        assert RecoveryPhase.INSERT in phases
        assert RecoveryPhase.ABSTAIN not in phases

        if yaw_deg != 0.0:
            assert RecoveryPhase.ORIENT in phases

        assert 0 < query_checks <= TIMING.maximum_policy_updates
        assert 0 < physics_steps <= TIMING.maximum_physics_steps

        assert state.time_s <= TIMING.horizon_ms / 1000 + 1e-9

        assert math.isclose(
            state.time_s,
            physics_steps * TIMING.physics_interval_ms / 1000,
            rel_tol=0.0,
            abs_tol=1e-9,
        )

        # A terminal state must not generate another action.
        before_terminal_query = integration_state(env)

        terminal_result = expert.query(
            state,
            REPRESENTATION,
        )

        assert not terminal_result.screening.eligible

        assert (
            terminal_result.proposal.phase
            is RecoveryPhase.ABSTAIN
        )

        terminal_label = terminal_result.proposal.label

        assert not terminal_label.has_candidate
        assert terminal_label.absolute_target_rad is None
        assert terminal_label.represented_action_rad is None
        assert terminal_label.reason == "terminal_success"

        np.testing.assert_array_equal(
            integration_state(env),
            before_terminal_query,
        )

        print(
            f"\nseed={seed}"
            f" | depth={state.insertion_depth_m * 1000:.6f} mm"
            f" | lateral={state.lateral_error_m * 1000:.6f} mm"
            f" | orientation={orientation_error_deg(state):.6f} deg"
            f" | time={state.time_s:.3f} s"
            f" | physics_steps={physics_steps}"
            f" | queries={query_checks}"
            f" | peak_wrist={peak_wrist_force_n:.6f} N"
            f" | peak_peg_load={peak_peg_load_n:.6f} N"
            f" | peak_unintended_load={peak_unintended_load_n:.6f} N"
        )

    finally:
        env.close()
