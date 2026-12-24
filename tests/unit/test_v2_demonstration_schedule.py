"""Regression tests for independent schedule reconstruction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from robustlearn.bc_control_runtime import (
    schedule_actuator_commands,
)
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)
from robustlearn.v2_demonstration_schedule import (
    CONFIG,
    TIMING,
    verify_interval_schedule,
)


@pytest.fixture
def boundary() -> dict[str, Any]:
    return {
        "actuator_context": {
            "arm_ids": list(range(7)),
            "lower": [-2.0] * 8,
            "upper": [2.0] * 8,
        },
        "decision": {
            "physics_step": 0,
            "phase": "approach",
            "terminated": False,
            "truncated": False,
            "arrival_step": None,
            "hold_elapsed_steps": 0,
        },
        "observation": {
            "values": [0.0] * 33,
        },
        "telemetry": {
            "physics_step": 0,
            "transition": {
                "actuator_controls": [0.0] * 8,
            },
        },
    }


def policy_result(
    boundary: dict[str, Any],
    *,
    mode: str = "residual",
) -> dict[str, Any]:
    context = boundary["actuator_context"]

    start = np.asarray(
        boundary["telemetry"]["transition"]["actuator_controls"],
        dtype=np.float64,
    )

    target = np.full(7, 0.1)

    target_command = start.copy()
    target_command[:7] = target

    schedule = tuple(
        schedule_actuator_commands(
            start,
            target_command,
            np.asarray(context["lower"]),
            np.asarray(context["upper"]),
            TIMING,
            tuple(context["arm_ids"]),
        )
    )

    if mode == "residual":
        action = target - np.asarray(boundary["observation"]["values"][:7])
    else:
        action = target

    return {
        "start_step": 0,
        "requested_action_mode": mode,
        "requested_action_rad": action.tolist(),
        "requested_absolute_target_rad": target.tolist(),
        "planned_steps": len(schedule),
        "transitions": [
            {
                "command": np.asarray(command).tolist(),
            }
            for command in schedule
        ],
    }


@pytest.mark.parametrize(
    "mode",
    ["absolute", "residual"],
)
def test_complete_policy_schedule(
    boundary: dict[str, Any],
    mode: str,
) -> None:
    result = policy_result(
        boundary,
        mode=mode,
    )

    verify_interval_schedule(
        boundary,
        result,
        schedule_completed=True,
    )


def test_valid_interrupted_schedule(
    boundary: dict[str, Any],
) -> None:
    result = policy_result(boundary)

    result["transitions"] = result["transitions"][:31]

    verify_interval_schedule(
        boundary,
        result,
        schedule_completed=False,
    )


def test_schedule_mutation(
    boundary: dict[str, Any],
) -> None:
    result = policy_result(boundary)

    result["transitions"][10]["command"][0] += 0.001

    with pytest.raises(
        EvidenceIntegrityError,
        match="Reconstructed actuator schedule mismatch",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=True,
        )


def test_non_arm_actuator_mutation(
    boundary: dict[str, Any],
) -> None:
    result = policy_result(boundary)

    result["transitions"][0]["command"][7] = 0.1

    with pytest.raises(
        EvidenceIntegrityError,
        match="Reconstructed actuator schedule mismatch",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=True,
        )


def test_wrong_decoded_target(
    boundary: dict[str, Any],
) -> None:
    result = policy_result(boundary)

    result["requested_absolute_target_rad"][0] += 0.001

    with pytest.raises(
        EvidenceIntegrityError,
        match="Requested action decoding mismatch",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=True,
        )


def test_wrong_schedule_length(
    boundary: dict[str, Any],
) -> None:
    result = policy_result(boundary)

    result["planned_steps"] -= 1

    with pytest.raises(
        EvidenceIntegrityError,
        match="Policy schedule length mismatch",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=True,
        )


def test_wrong_completion_metadata(
    boundary: dict[str, Any],
) -> None:
    result = policy_result(boundary)

    with pytest.raises(
        EvidenceIntegrityError,
        match="Schedule completion metadata mismatch",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=False,
        )


def test_schedule_after_termination(
    boundary: dict[str, Any],
) -> None:
    result = policy_result(boundary)

    boundary["decision"]["terminated"] = True

    with pytest.raises(
        EvidenceIntegrityError,
        match="Schedule started after termination",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=True,
        )


def hold_result(
    boundary: dict[str, Any],
) -> dict[str, Any]:
    boundary["decision"]["phase"] = "settling"

    boundary["decision"]["arrival_step"] = 100

    boundary["decision"]["physics_step"] = 100

    boundary["telemetry"]["physics_step"] = 100

    return {
        "start_step": 100,
        "requested_action_mode": None,
        "requested_action_rad": None,
        "requested_absolute_target_rad": None,
        "planned_steps": CONFIG.maximum_hold_steps,
        "transitions": [{"command": [0.0] * 8} for _ in range(100)],
    }


def test_valid_terminal_hold(
    boundary: dict[str, Any],
) -> None:
    result = hold_result(boundary)

    verify_interval_schedule(
        boundary,
        result,
        schedule_completed=False,
    )


def test_terminal_hold_mutation(
    boundary: dict[str, Any],
) -> None:
    result = hold_result(boundary)

    result["transitions"][20]["command"][7] = 0.1

    with pytest.raises(
        EvidenceIntegrityError,
        match="Terminal hold command changed",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=False,
        )


def test_terminal_hold_budget(
    boundary: dict[str, Any],
) -> None:
    result = hold_result(boundary)

    result["planned_steps"] -= 1

    with pytest.raises(
        EvidenceIntegrityError,
        match="Terminal hold budget mismatch",
    ):
        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=False,
        )


def test_reference_schedule_known_values() -> None:
    from robustlearn.v2_demonstration_schedule import (
        reconstruct_reference_schedule,
    )

    start = np.zeros(8)
    target = np.array([1.0] * 7 + [0.0])
    lower = np.full(8, -2.0)
    upper = np.full(8, 2.0)

    actual = reconstruct_reference_schedule(
        start,
        target,
        lower,
        upper,
        physics_steps=5,
        interpolation_steps=4,
        arm_ids=tuple(range(7)),
    )

    expected = np.array(
        [
            [0.25] * 7 + [0.0],
            [0.50] * 7 + [0.0],
            [0.75] * 7 + [0.0],
            [1.00] * 7 + [0.0],
            [1.00] * 7 + [0.0],
        ]
    )

    np.testing.assert_array_equal(actual, expected)


def test_reference_schedule_zero_interpolation() -> None:
    from robustlearn.v2_demonstration_schedule import (
        reconstruct_reference_schedule,
    )

    start = np.zeros(8)
    target = np.array([0.5] * 7 + [0.0])

    actual = reconstruct_reference_schedule(
        start,
        target,
        np.full(8, -2.0),
        np.full(8, 2.0),
        physics_steps=3,
        interpolation_steps=0,
        arm_ids=tuple(range(7)),
    )

    np.testing.assert_array_equal(
        actual,
        np.repeat(target[None, :], 3, axis=0),
    )


@pytest.mark.parametrize(
    ("physics_steps", "interpolation_steps"),
    [(0, 0), (5, -1), (5, 6), (True, 0)],
)
def test_reference_rejects_invalid_timing(
    physics_steps: int,
    interpolation_steps: int,
) -> None:
    from robustlearn.v2_demonstration_schedule import (
        reconstruct_reference_schedule,
    )

    with pytest.raises(ValueError, match="timing"):
        reconstruct_reference_schedule(
            np.zeros(8),
            np.zeros(8),
            np.full(8, -2.0),
            np.full(8, 2.0),
            physics_steps=physics_steps,
            interpolation_steps=interpolation_steps,
            arm_ids=tuple(range(7)),
        )


def test_reference_rejects_nonfinite_command() -> None:
    from robustlearn.v2_demonstration_schedule import (
        reconstruct_reference_schedule,
    )

    target = np.zeros(8)
    target[0] = np.nan

    with pytest.raises(ValueError, match="Nonfinite"):
        reconstruct_reference_schedule(
            np.zeros(8),
            target,
            np.full(8, -2.0),
            np.full(8, 2.0),
            physics_steps=5,
            interpolation_steps=2,
            arm_ids=tuple(range(7)),
        )


def test_verifier_does_not_depend_on_production_scheduler(
    boundary: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import robustlearn.bc_control_runtime as runtime

    result = policy_result(boundary)

    def broken_scheduler(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Production scheduler was called")

    monkeypatch.setattr(
        runtime,
        "schedule_actuator_commands",
        broken_scheduler,
    )

    verify_interval_schedule(
        boundary,
        result,
        schedule_completed=True,
    )
