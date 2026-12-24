"""Reconstruct expected V2 execution schedules from persisted boundaries."""

from __future__ import annotations

from typing import Any

import numpy as np

from robustlearn.prospective_recovery_integrity import (
    count,
    require,
)
from robustlearn.prospective_recovery_physical_integrity import (
    physical_array,
)
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_termination import DEFAULT_TERMINATION_CONFIG

TIMING = DEEP_INSERTION_PROFILE.timing
CONFIG = DEFAULT_TERMINATION_CONFIG


def reconstruct_reference_schedule(
    start: np.ndarray,
    target: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    physics_steps: int,
    interpolation_steps: int,
    arm_ids: tuple[int, ...],
) -> np.ndarray:
    """Independently calculate the frozen actuator schedule.

    This reference does not invoke the production scheduler.
    The final interpolation step uses the exact target.
    """
    if (
        type(physics_steps) is not int
        or physics_steps <= 0
        or type(interpolation_steps) is not int
        or not 0 <= interpolation_steps <= physics_steps
    ):
        raise ValueError("Invalid reference schedule timing")

    if (
        len(arm_ids) != 7
        or len(set(arm_ids)) != 7
        or any(type(i) is not int or not 0 <= i < 8 for i in arm_ids)
    ):
        raise ValueError("Invalid reference actuator mapping")

    arrays = (start, target, lower, upper)

    if any(array.shape != (8,) for array in arrays):
        raise ValueError("Invalid reference actuator shape")

    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("Nonfinite reference actuator values")

    if np.any(lower > upper):
        raise ValueError("Invalid reference actuator bounds")

    for command in (start, target):
        if np.any(command < lower) or np.any(command > upper):
            raise ValueError("Reference actuator limits exceeded")

    non_arm = tuple(i for i in range(8) if i not in arm_ids)

    if not np.array_equal(start[list(non_arm)], target[list(non_arm)]):
        raise ValueError("Reference non-arm command changed")

    commands = np.empty((physics_steps, 8), dtype=np.float64)
    commands[:] = target

    for index in range(interpolation_steps):
        if index + 1 == interpolation_steps:
            commands[index] = target
        else:
            alpha = (index + 1) / interpolation_steps
            commands[index, list(arm_ids)] = (1.0 - alpha) * start[list(arm_ids)] + alpha * target[
                list(arm_ids)
            ]

    if not np.all(np.isfinite(commands)) or np.any(commands < lower) or np.any(commands > upper):
        raise ValueError("Invalid reconstructed actuator command")

    return commands


def verify_interval_schedule(
    boundary: dict[str, Any],
    result: dict[str, Any],
    *,
    schedule_completed: bool,
) -> None:
    """Verify every applied command against its reconstructed schedule."""

    context = boundary["actuator_context"]
    decision = boundary["decision"]

    observation = physical_array(
        boundary["observation"]["values"],
        (33,),
    )

    arm_ids = context["arm_ids"]

    require(
        isinstance(arm_ids, list)
        and len(arm_ids) == 7
        and len(set(arm_ids)) == 7
        and all(type(index) is int and 0 <= index < 8 for index in arm_ids),
        "Invalid schedule actuator mapping",
    )

    lower = physical_array(
        context["lower"],
        (8,),
    )

    upper = physical_array(
        context["upper"],
        (8,),
    )

    start = physical_array(
        boundary["telemetry"]["transition"]["actuator_controls"],
        (8,),
    )

    require(
        bool(np.all(lower <= upper) and np.all(start >= lower) and np.all(start <= upper)),
        "Invalid schedule starting command",
    )

    start_step = count(boundary["telemetry"]["physics_step"])

    require(
        result["start_step"] == start_step and decision["physics_step"] == start_step,
        "Schedule start boundary mismatch",
    )

    require(
        decision["terminated"] is False and decision["truncated"] is False,
        "Schedule started after termination",
    )

    mode = result["requested_action_mode"]
    planned = count(result["planned_steps"])

    if mode is None:
        require(
            decision["phase"] in ("settling", "dwell")
            and decision["arrival_step"] is not None
            and result["requested_action_rad"] is None
            and result["requested_absolute_target_rad"] is None,
            "Invalid terminal hold request",
        )

        expected_steps = min(
            CONFIG.maximum_hold_steps - count(decision["hold_elapsed_steps"]),
            CONFIG.maximum_episode_steps - start_step,
        )

        require(
            expected_steps > 0 and planned == expected_steps,
            "Terminal hold budget mismatch",
        )

        schedule = tuple(start.copy() for _ in range(expected_steps))

    else:
        require(
            mode in ("absolute", "residual")
            and decision["phase"] == "approach"
            and decision["arrival_step"] is None,
            "Invalid policy schedule request",
        )

        action = physical_array(
            result["requested_action_rad"],
            (7,),
        )

        target = physical_array(
            result["requested_absolute_target_rad"],
            (7,),
        )

        if mode == "residual":
            decoded = observation[:7] + action
        else:
            decoded = action

        require(
            bool(np.array_equal(decoded, target)),
            "Requested action decoding mismatch",
        )

        require(
            bool(np.all(target >= lower[arm_ids]) and np.all(target <= upper[arm_ids])),
            "Requested target exceeds actuator limits",
        )

        target_command = start.copy()

        target_command[arm_ids] = target

        schedule = tuple(
            reconstruct_reference_schedule(
                start,
                target_command,
                lower,
                upper,
                physics_steps=TIMING.physics_steps_per_policy_update,
                interpolation_steps=TIMING.interpolation_steps,
                arm_ids=tuple(arm_ids),
            )
        )

        expected_steps = TIMING.physics_steps_per_policy_update

        require(
            planned == expected_steps and len(schedule) == expected_steps,
            "Policy schedule length mismatch",
        )

    transitions = result["transitions"]

    captured = len(transitions)

    require(
        captured <= len(schedule),
        "Captured commands exceed schedule length",
    )

    require(
        schedule_completed is (captured == planned),
        "Schedule completion metadata mismatch",
    )

    for index, (expected, transition) in enumerate(
        zip(
            schedule[:captured],
            transitions,
            strict=True,
        )
    ):
        applied = physical_array(
            transition["command"],
            (8,),
        )

        message = (
            "Terminal hold command changed"
            if mode is None
            else (f"Reconstructed actuator schedule mismatch at interval step {index + 1}")
        )

        require(
            bool(
                np.array_equal(
                    expected,
                    applied,
                )
            ),
            message,
        )
