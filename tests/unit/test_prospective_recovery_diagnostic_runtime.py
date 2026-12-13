"""Real MuJoCo correspondence tests for diagnostic runtime replay."""

from dataclasses import replace

import numpy as np
import pytest

from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.prospective_recovery import measure_boundary
from robustlearn.prospective_recovery_diagnostic_execution import (
    classify_advancement,
)
from robustlearn.prospective_recovery_diagnostic_guard import DiagnosticReason
from robustlearn.prospective_recovery_diagnostic_runtime import DiagnosticRuntime
from robustlearn.prospective_recovery_runner import (
    Cohort,
    HandoffRecord,
    Scenario,
    boundary_fingerprint,
    make_environment,
    simulator_fingerprint,
)
from robustlearn.v2_action import V2ActionMode
from robustlearn.v2_execution import V2ExecutionRuntime

SEED = 139500


def environment() -> PandaInsertionEnv:
    """Known nominal regression, not a prospective scenario."""

    return make_environment(
        Scenario(
            scenario_id="diagnostic-runtime-regression",
            cohort=Cohort.INITIAL,
            condition="regression",
            environment_seed=SEED,
            x_m=0.0,
            y_m=0.0,
            yaw_rad=0.0,
        )
    )


def current_handoff(runtime: DiagnosticRuntime) -> HandoffRecord:
    measurement = measure_boundary(runtime.latest)

    return HandoffRecord(
        measurement=measurement,
        simulator_sha256=simulator_fingerprint(runtime.env),
        boundary_sha256=boundary_fingerprint(runtime.latest),
        remaining_episode_steps=measurement.remaining_episode_steps,
    )


def test_production_time_tolerance() -> None:
    assert classify_advancement(0.0, 0.002 + 5e-11) == (1, 0)

    assert classify_advancement(0.0, 0.002 + 5e-9) == (0, 1)


def test_exact_reset_and_multi_interval_equivalence() -> None:
    production_env = environment()
    diagnostic_env = environment()

    try:
        production = V2ExecutionRuntime(production_env)
        diagnostic = DiagnosticRuntime(diagnostic_env)

        initial = production.reset(seed=SEED)
        replay_initial = diagnostic.reset(seed=SEED)

        assert initial == replay_initial

        assert simulator_fingerprint(production_env) == simulator_fingerprint(diagnostic_env)

        checked = 0

        for offset in (0.001, -0.002, 0.001):
            target = np.asarray(
                production.latest.telemetry.current.previous_arm_targets_rad,
                dtype=np.float64,
            )

            target[0] += offset

            result = production.execute_action(
                production.latest.observation,
                target,
                V2ActionMode.ABSOLUTE,
            )

            replay = diagnostic.replay_interval(target)

            assert result.error is None
            assert result.captured_steps == 80
            assert len(replay) == 80

            assert replay == result.transitions
            assert diagnostic.latest == production.latest

            assert simulator_fingerprint(production_env) == simulator_fingerprint(diagnostic_env)

            checked += len(replay)

        assert checked == 240
        assert diagnostic.latest.telemetry.physics_step == 240
        assert not diagnostic.diagnostic_active

    finally:
        production_env.close()
        diagnostic_env.close()


def test_single_episode_reset() -> None:
    env = environment()

    try:
        runtime = DiagnosticRuntime(env)
        runtime.reset(seed=SEED)

        with pytest.raises(RuntimeError, match="single episode"):
            runtime.reset(seed=SEED)

    finally:
        env.close()


def test_diagnostic_execution_requires_admission() -> None:
    env = environment()

    try:
        runtime = DiagnosticRuntime(env)
        boundary = runtime.reset(seed=SEED)

        with pytest.raises(RuntimeError, match="not active"):
            runtime.execute_diagnostic(boundary.telemetry.current.previous_arm_targets_rad)

        assert runtime.read_time() == 0.0

    finally:
        env.close()


def test_unloaded_eligible_state_is_not_diagnostic_candidate() -> None:
    env = environment()

    try:
        runtime = DiagnosticRuntime(env)
        runtime.reset(seed=SEED)

        admission = runtime.assess_and_activate(
            current_handoff(runtime),
            (),
        )

        assert not admission.allowed
        assert DiagnosticReason.NOT_LOADED in admission.reasons

        assert DiagnosticReason.SCREEN_NOT_UNSUPPORTED in admission.reasons

        assert not runtime.diagnostic_active
        assert not runtime.can_query_policy
        assert runtime.read_time() == 0.0

    finally:
        env.close()


def test_wrong_handoff_fingerprint_blocks_admission() -> None:
    env = environment()

    try:
        runtime = DiagnosticRuntime(env)
        runtime.reset(seed=SEED)

        expected = replace(
            current_handoff(runtime),
            simulator_sha256="0" * 64,
        )

        admission = runtime.assess_and_activate(
            expected,
            (),
        )

        assert not admission.allowed

        assert DiagnosticReason.HANDOFF_REPLAY_MISMATCH in admission.reasons

        assert runtime.read_time() == 0.0

    finally:
        env.close()


def test_replay_forbidden_after_admission_attempt() -> None:
    env = environment()

    try:
        runtime = DiagnosticRuntime(env)
        boundary = runtime.reset(seed=SEED)

        runtime.assess_and_activate(
            current_handoff(runtime),
            (),
        )

        with pytest.raises(RuntimeError, match="no longer permitted"):
            runtime.replay_interval(boundary.telemetry.current.previous_arm_targets_rad)

        assert runtime.read_time() == 0.0

    finally:
        env.close()


def test_invalid_replay_target_closes_runtime() -> None:
    env = environment()

    try:
        runtime = DiagnosticRuntime(env)
        runtime.reset(seed=SEED)

        with pytest.raises(ValueError):
            runtime.replay_interval([100.0] * 7)

        assert runtime.read_time() == 0.0
        assert not runtime.can_query_policy

    finally:
        env.close()
