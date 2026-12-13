"""Regression tests for the monitored V2 execution boundary."""

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest

import robustlearn.v2_termination as termination
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import panda_arm_actuator_ids
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import V2ActionMode
from robustlearn.v2_execution import (
    V2ExecutionRuntime,
    execution_contract,
    execution_contract_sha256,
)
from robustlearn.v2_telemetry import V2Telemetry
from robustlearn.v2_termination import (
    EpisodePhase,
    StopReason,
    TerminationConfig,
    TerminationSample,
)


@pytest.fixture
def env() -> Iterator[PandaInsertionEnv]:
    instance = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        yield instance
    finally:
        instance.close()


def test_execution_contract() -> None:
    contract = execution_contract()

    assert contract["physics_steps_per_policy_update"] == 80
    assert contract["interpolation_steps"] == 50
    assert contract["implicit_clipping"] is False
    assert contract["training_label_acceptance"] is False

    fingerprint = execution_contract_sha256()

    assert len(fingerprint) == 64
    assert fingerprint == execution_contract_sha256()


def test_legacy_task_configuration_rejected() -> None:
    env = PandaInsertionEnv()

    try:
        with pytest.raises(ValueError, match="V2 task profile"):
            V2ExecutionRuntime(env)
    finally:
        env.close()


def test_reset_boundary(env: PandaInsertionEnv) -> None:
    runtime = V2ExecutionRuntime(env)

    assert not runtime.can_query_policy

    boundary = runtime.reset(seed=139700)

    assert boundary.decision.physics_step == 0
    assert boundary.observation.physics_step == 0
    assert boundary.decision.phase is EpisodePhase.APPROACH
    assert runtime.can_query_policy


def test_full_policy_interval(env: PandaInsertionEnv) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139700)

    target = np.asarray(
        initial.telemetry.current.previous_arm_targets_rad
    )

    target[6] += 0.001

    result = runtime.execute_action(
        initial.observation,
        target,
        V2ActionMode.ABSOLUTE,
    )

    assert result.error is None
    assert result.schedule_completed
    assert result.planned_steps == 80
    assert result.attempted_steps == 80
    assert result.captured_steps == 80
    assert result.uncaptured_attempts == 0
    assert result.observed_completed_physics_steps == 80
    assert result.uncaptured_physics_steps == 0
    assert result.physics_accounting_complete

    assert result.decision.physics_step == 80

    assert float(env.simulation.data.time) == pytest.approx(0.16)

    assert [
        entry.boundary.decision.physics_step
        for entry in result.transitions
    ] == list(range(1, 81))

    arm_ids = list(
        panda_arm_actuator_ids(env.simulation.model)
    )

    start = np.asarray(
        initial.telemetry.transition.actuator_controls
    )

    for index, entry in enumerate(result.transitions, 1):
        alpha = min(index / 50.0, 1.0)

        expected = start.copy()

        expected[arm_ids] = (
            start[arm_ids]
            + alpha * (target - start[arm_ids])
        )

        np.testing.assert_allclose(
            entry.command,
            expected,
            atol=1e-12,
            rtol=0.0,
        )

    np.testing.assert_array_equal(
        runtime.latest.telemetry.current.previous_arm_targets_rad,
        target,
    )


@pytest.mark.parametrize(
    "mode",
    [
        V2ActionMode.ABSOLUTE,
        V2ActionMode.RESIDUAL,
    ],
)
def test_supported_action_modes(
    env: PandaInsertionEnv,
    mode: V2ActionMode,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139701)

    if mode is V2ActionMode.ABSOLUTE:
        action = boundary.telemetry.current.previous_arm_targets_rad
    else:
        action = (0.0,) * 7

    result = runtime.execute_action(
        boundary.observation,
        action,
        mode,
    )

    assert result.error is None
    assert result.captured_steps == 80
    assert result.requested_action_mode is mode
    assert result.requested_absolute_target_rad is not None


@pytest.mark.parametrize(
    "action",
    [
        (0.0,) * 6,
        (float("nan"),) * 7,
        (float("inf"),) * 7,
        (1000.0,) * 7,
    ],
)
def test_invalid_action_fails_closed(
    env: PandaInsertionEnv,
    action: tuple[float, ...],
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139702)

    result = runtime.execute_action(
        boundary.observation,
        action,
        V2ActionMode.ABSOLUTE,
    )

    assert result.error is not None
    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.captured_steps == 0
    assert result.attempted_steps == 0
    assert float(env.simulation.data.time) == 0.0
    assert not runtime.can_query_policy


def test_stale_observation_rejected(env: PandaInsertionEnv) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139703)

    target = initial.telemetry.current.previous_arm_targets_rad

    first = runtime.execute_action(
        initial.observation,
        target,
        V2ActionMode.ABSOLUTE,
    )

    assert first.error is None

    time_before = float(env.simulation.data.time)

    result = runtime.execute_action(
        initial.observation,
        target,
        V2ActionMode.ABSOLUTE,
    )

    assert result.error is not None
    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.attempted_steps == 0

    assert float(env.simulation.data.time) == time_before


def test_observation_from_previous_reset_rejected(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)

    previous = runtime.reset(seed=139704)
    current = runtime.reset(seed=139704)

    assert previous.observation == current.observation

    assert previous.observation is not current.observation

    result = runtime.execute_action(
        previous.observation,
        current.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.attempted_steps == 0


def test_hold_not_available_during_approach(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    runtime.reset(seed=139705)

    with pytest.raises(RuntimeError, match="not active"):
        runtime.execute_terminal_hold()

    assert float(env.simulation.data.time) == 0.0


def test_external_command_mutation_fails_closed(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139706)

    env.simulation.data.ctrl[6] += 0.001

    result = runtime.execute_action(
        initial.observation,
        initial.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.error is not None
    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.captured_steps == 0
    assert result.attempted_steps == 1
    assert result.uncaptured_attempts == 1
    assert result.observed_completed_physics_steps == 0
    assert result.uncaptured_physics_steps == 0
    assert result.physics_accounting_complete

    assert float(env.simulation.data.time) == 0.0


def test_reset_after_invalid_action(env: PandaInsertionEnv) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139707)

    failed = runtime.execute_action(
        initial.observation,
        (1000.0,) * 7,
        V2ActionMode.ABSOLUTE,
    )

    assert failed.decision.finished

    current = runtime.reset(seed=139707)

    assert current.decision.phase is EpisodePhase.APPROACH
    assert not current.decision.finished
    assert runtime.can_query_policy


@pytest.mark.parametrize(
    "violation,reason",
    [
        ("depth", StopReason.EXCESSIVE_DEPTH),
        ("force", StopReason.FORCE_LIMIT),
        ("collision", StopReason.UNINTENDED_CONTACT),
        ("lateral", StopReason.LATERAL_FAILURE),
    ],
)
def test_independent_monitor_interrupts_schedule(
    env: PandaInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
    violation: str,
    reason: StopReason,
) -> None:
    original = termination.sample_from_telemetry

    def injected(
        telemetry: V2Telemetry,
        config: TerminationConfig,
    ) -> TerminationSample:
        sample = original(telemetry, config)

        if sample.physics_step != 7:
            return sample

        if violation == "depth":
            return replace(sample, depth_m=0.050)

        if violation == "force":
            return replace(sample, wrist_force_n=50.0)

        if violation == "collision":
            return replace(
                sample,
                unintended_loaded_contact=True,
            )

        return replace(
            sample,
            depth_m=0.001,
            lateral_error_m=0.0022,
        )

    monkeypatch.setattr(
        termination,
        "sample_from_telemetry",
        injected,
    )

    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139708)

    result = runtime.execute_action(
        boundary.observation,
        boundary.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is reason
    assert result.decision.terminated
    assert result.captured_steps == 7
    assert result.attempted_steps == 7
    assert not result.schedule_completed

    assert float(env.simulation.data.time) == pytest.approx(0.014)

    with pytest.raises(RuntimeError, match="already finished"):
        runtime.execute_action(
            runtime.latest.observation,
            (0.0,) * 7,
            V2ActionMode.RESIDUAL,
        )

    assert float(env.simulation.data.time) == pytest.approx(0.014)


def test_arrival_interrupts_and_freezes_applied_command(
    env: PandaInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = termination.sample_from_telemetry

    def injected(
        telemetry: V2Telemetry,
        config: TerminationConfig,
    ) -> TerminationSample:
        sample = original(telemetry, config)

        if sample.physics_step < 7:
            return sample

        return replace(
            sample,
            depth_m=0.0451,
            lateral_error_m=0.0001,
            orientation_error_rad=0.0,
            linear_speed_m_s=0.0,
            angular_speed_rad_s=0.0,
        )

    monkeypatch.setattr(
        termination,
        "sample_from_telemetry",
        injected,
    )

    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139709)

    target = np.asarray(
        initial.telemetry.current.previous_arm_targets_rad
    )

    target[6] += 0.005

    approach = runtime.execute_action(
        initial.observation,
        target,
        V2ActionMode.ABSOLUTE,
    )

    assert approach.captured_steps == 7
    assert approach.decision.phase is EpisodePhase.DWELL
    assert not approach.schedule_completed
    assert not runtime.can_query_policy

    frozen = runtime.latest.telemetry.transition.actuator_controls

    assert (
        runtime.latest.telemetry.current.previous_arm_targets_rad
        != tuple(float(value) for value in target)
    )

    with pytest.raises(RuntimeError, match="forbidden"):
        runtime.execute_action(
            runtime.latest.observation,
            target,
            V2ActionMode.ABSOLUTE,
        )

    hold = runtime.execute_terminal_hold()

    assert hold.error is None
    assert hold.decision.success
    assert hold.decision.physics_step == 87
    assert hold.captured_steps == 80
    assert hold.attempted_steps == 80

    assert hold.requested_action_rad is None
    assert hold.requested_absolute_target_rad is None

    for transition in hold.transitions:
        assert transition.command == frozen

    assert float(env.simulation.data.time) == pytest.approx(0.174)

    with pytest.raises(RuntimeError, match="already finished"):
        runtime.execute_terminal_hold()

    assert float(env.simulation.data.time) == pytest.approx(0.174)


def test_telemetry_failure_interrupts_execution(
    env: PandaInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = termination.sample_from_telemetry

    def injected(
        telemetry: V2Telemetry,
        config: TerminationConfig,
    ) -> TerminationSample:
        if telemetry.physics_step == 5:
            raise ValueError("Injected telemetry validation failure")

        return original(telemetry, config)

    monkeypatch.setattr(
        termination,
        "sample_from_telemetry",
        injected,
    )

    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139710)

    result = runtime.execute_action(
        initial.observation,
        initial.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.attempted_steps == 5
    assert result.captured_steps == 4
    assert result.observed_completed_physics_steps == 5
    assert result.uncaptured_physics_steps == 1
    assert result.uncaptured_attempts == 1
    assert result.physics_accounting_complete

    assert result.decision.physics_step == 4

    with pytest.raises(RuntimeError, match="No valid execution boundary"):
        _ = runtime.latest
    assert not runtime.can_query_policy

    assert float(env.simulation.data.time) == pytest.approx(0.010)


def test_invalid_action_withdraws_boundary(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139950)

    result = runtime.execute_action(
        initial.observation,
        (1000.0,) * 7,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.observed_completed_physics_steps == 0
    assert result.uncaptured_physics_steps == 0
    assert result.physics_accounting_complete

    with pytest.raises(
        RuntimeError,
        match="No valid execution boundary",
    ):
        _ = runtime.latest

    assert not runtime.can_query_policy


def test_failure_before_physics_advancement(
    env: PandaInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139951)

    def fail_before_step(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Injected pre-step failure")

    monkeypatch.setattr(
        env.simulation,
        "step",
        fail_before_step,
    )

    result = runtime.execute_action(
        initial.observation,
        initial.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.attempted_steps == 1
    assert result.captured_steps == 0
    assert result.observed_completed_physics_steps == 0
    assert result.uncaptured_physics_steps == 0
    assert result.uncaptured_attempts == 1
    assert result.physics_accounting_complete

    assert float(env.simulation.data.time) == 0.0


def test_failure_after_physics_advancement(
    env: PandaInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139952)

    original = env.simulation.step

    def fail_after_step(steps: int = 1) -> None:
        original(steps)

        raise RuntimeError("Injected post-step failure")

    monkeypatch.setattr(
        env.simulation,
        "step",
        fail_after_step,
    )

    result = runtime.execute_action(
        initial.observation,
        initial.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.decision.physics_step == 0
    assert result.attempted_steps == 1
    assert result.captured_steps == 0
    assert result.observed_completed_physics_steps == 1
    assert result.uncaptured_physics_steps == 1
    assert result.uncaptured_attempts == 1
    assert result.physics_accounting_complete

    assert float(env.simulation.data.time) == pytest.approx(0.002)

    with pytest.raises(
        RuntimeError,
        match="No valid execution boundary",
    ):
        _ = runtime.latest


def test_unexpected_time_advancement_is_uncertain(
    env: PandaInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139953)

    original = env.simulation.step

    def unexpected_step(steps: int = 1) -> None:
        original(steps + 1)

    monkeypatch.setattr(
        env.simulation,
        "step",
        unexpected_step,
    )

    result = runtime.execute_action(
        initial.observation,
        initial.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is StopReason.INVALID_STATE
    assert result.attempted_steps == 1
    assert result.captured_steps == 0
    assert result.accounting_uncertain_attempts == 1
    assert not result.physics_accounting_complete
    assert not result.schedule_completed

    assert float(env.simulation.data.time) == pytest.approx(0.004)


def test_physical_failure_retains_evaluated_boundary(
    env: PandaInsertionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = termination.sample_from_telemetry

    def injected(
        telemetry: V2Telemetry,
        config: TerminationConfig,
    ) -> TerminationSample:
        sample = original(telemetry, config)

        if telemetry.physics_step == 3:
            return replace(sample, depth_m=0.050)

        return sample

    monkeypatch.setattr(
        termination,
        "sample_from_telemetry",
        injected,
    )

    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139954)

    result = runtime.execute_action(
        initial.observation,
        initial.telemetry.current.previous_arm_targets_rad,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.reason is StopReason.EXCESSIVE_DEPTH
    assert result.decision.physics_step == 3

    assert result.observed_completed_physics_steps == 3
    assert result.captured_steps == 3
    assert result.uncaptured_physics_steps == 0

    assert runtime.latest.decision == result.decision
    assert not runtime.can_query_policy


def test_reset_restores_boundary_after_execution_failure(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    initial = runtime.reset(seed=139955)

    result = runtime.execute_action(
        initial.observation,
        (float("nan"),) * 7,
        V2ActionMode.ABSOLUTE,
    )

    assert result.decision.finished

    current = runtime.reset(seed=139955)

    assert runtime.latest is current
    assert runtime.can_query_policy
    assert current.decision.physics_step == 0
    assert not current.decision.finished
