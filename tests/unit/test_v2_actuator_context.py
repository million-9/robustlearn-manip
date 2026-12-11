"""Regression coverage for runtime/expert actuator binding."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import V2ActionMode
from robustlearn.v2_actuator_context import (
    V2ActuatorContext,
    actuator_context_contract_sha256,
)
from robustlearn.v2_execution import V2ExecutionRuntime
from robustlearn.v2_expert import V2ScreenedExpert


@pytest.fixture
def env() -> Iterator[PandaInsertionEnv]:
    instance = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        yield instance
    finally:
        instance.close()


def make_context() -> V2ActuatorContext:
    return V2ActuatorContext.from_arrays(
        arm_ids=tuple(range(7)),
        lower=(-2.0,) * 7 + (0.0,),
        upper=(2.0,) * 7 + (255.0,),
    )


def test_context_contract_fingerprint() -> None:
    first = actuator_context_contract_sha256()

    assert len(first) == 64
    assert first == actuator_context_contract_sha256()


def test_context_fingerprint_is_deterministic() -> None:
    first = make_context()
    second = make_context()

    assert first == second
    assert first.sha256 == second.sha256


def test_context_fingerprint_includes_bounds() -> None:
    context = make_context()

    changed = replace(
        context,
        upper=(3.0,) + context.upper[1:],
    )

    assert changed.sha256 != context.sha256


def test_context_fingerprint_includes_mapping() -> None:
    context = make_context()

    changed = replace(
        context,
        arm_ids=tuple(reversed(context.arm_ids)),
    )

    assert changed.sha256 != context.sha256


def test_context_is_immutable() -> None:
    context = make_context()

    with pytest.raises(FrozenInstanceError):
        context.lower = (0.0,) * 8  # type: ignore[misc]


def test_context_detaches_input_arrays() -> None:
    lower = np.full(8, -2.0)
    upper = np.full(8, 2.0)

    context = V2ActuatorContext.from_arrays(
        arm_ids=tuple(range(7)),
        lower=lower,
        upper=upper,
    )

    lower[:] = -100.0
    upper[:] = 100.0

    assert context.lower == (-2.0,) * 8
    assert context.upper == (2.0,) * 8


@pytest.mark.parametrize(
    "ids",
    [
        (0,) * 7,
        tuple(range(6)),
        (0, 1, 2, 3, 4, 5, 8),
        (0, 1, 2, 3, 4, 5, -1),
    ],
)
def test_invalid_mapping_rejected(
    ids: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="mapping"):
        replace(make_context(), arm_ids=ids)


@pytest.mark.parametrize(
    "upper",
    [
        (2.0,) * 7,
        (float("nan"),) * 8,
        (float("inf"),) * 8,
        (-3.0,) * 8,
    ],
)
def test_invalid_bounds_rejected(
    upper: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError):
        replace(make_context(), upper=upper)


@pytest.mark.parametrize(
    "command",
    [
        (0.0,) * 7,
        (float("nan"),) * 8,
        (3.0,) + (0.0,) * 7,
        (0.0,) * 7 + (256.0,),
        (0.0,) * 7 + (-1.0,),
    ],
)
def test_invalid_full_command_rejected(
    command: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError):
        make_context().validate_command(command)


def test_full_command_inclusive_bounds() -> None:
    context = make_context()

    assert context.validate_command(context.lower) == context.lower
    assert context.validate_command(context.upper) == context.upper


def test_runtime_boundary_contains_context(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139970)

    assert boundary.actuator_context is runtime.actuator_context

    assert len(runtime.actuator_context.sha256) == 64


def test_context_remains_bound_after_execution(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139971)

    context = runtime.actuator_context

    expert = V2ScreenedExpert.from_actuator_context(context)

    label = expert.query(boundary)

    assert label.has_candidate, label.reason
    assert label.represented_action_rad is not None

    assert label.actuator_context_sha256 == context.sha256

    result = runtime.execute_action(
        label.observation,
        label.represented_action_rad,
        label.action_mode,
    )

    assert result.error is None
    assert result.captured_steps == 80

    for transition in result.transitions:
        assert transition.boundary.actuator_context is context

    assert runtime.latest.actuator_context is context


@pytest.mark.parametrize(
    "mode",
    [V2ActionMode.ABSOLUTE, V2ActionMode.RESIDUAL],
)
def test_expert_broader_bounds_rejected(
    env: PandaInsertionEnv,
    mode: V2ActionMode,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139972)

    context = runtime.actuator_context

    expert = V2ScreenedExpert(
        arm_lower_rad=np.asarray(context.arm_lower_rad) - 0.1,
        arm_upper_rad=np.asarray(context.arm_upper_rad) + 0.1,
        arm_ids=context.arm_ids,
    )

    label = expert.query(boundary, mode)

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None
    assert "actuator bounds mismatch" in label.reason
    assert not label.accepted_for_training


def test_expert_mapping_mismatch_rejected(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139973)

    context = runtime.actuator_context

    expert = V2ScreenedExpert(
        arm_lower_rad=context.arm_lower_rad,
        arm_upper_rad=context.arm_upper_rad,
        arm_ids=tuple(reversed(context.arm_ids)),
    )

    label = expert.query(boundary)

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None
    assert "actuator mapping mismatch" in label.reason


def test_out_of_bounds_non_arm_command_rejected(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139974)

    context = runtime.actuator_context

    non_arm = next(
        index
        for index in range(8)
        if index not in context.arm_ids
    )

    commands = list(
        boundary.telemetry.transition.actuator_controls
    )

    commands[non_arm] = context.upper[non_arm] + 1.0

    telemetry = replace(
        boundary.telemetry,
        transition=replace(
            boundary.telemetry.transition,
            actuator_controls=tuple(commands),
        ),
    )

    modified = replace(
        boundary,
        telemetry=telemetry,
    )

    expert = V2ScreenedExpert.from_actuator_context(context)

    label = expert.query(modified)

    assert not label.has_candidate
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None
    assert "outside context bounds" in label.reason
    assert not label.accepted_for_training


def test_context_bound_query_is_detached(
    env: PandaInsertionEnv,
) -> None:
    runtime = V2ExecutionRuntime(env)
    boundary = runtime.reset(seed=139975)

    context = runtime.actuator_context

    expert = V2ScreenedExpert.from_actuator_context(context)

    data = env.simulation.data

    before = (
        data.qpos.copy(),
        data.qvel.copy(),
        data.ctrl.copy(),
        data.sensordata.copy(),
    )

    time_before = float(data.time)

    label = expert.query(boundary)

    assert label.has_candidate, label.reason
    assert label.actuator_context_sha256 == context.sha256

    for expected, actual in zip(
        before,
        (
            data.qpos,
            data.qvel,
            data.ctrl,
            data.sensordata,
        ),
        strict=True,
    ):
        np.testing.assert_array_equal(expected, actual)

    assert float(data.time) == time_before
