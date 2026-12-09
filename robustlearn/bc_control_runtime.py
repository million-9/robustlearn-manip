"""Explicit BC policy timing and actuator command scheduling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BCControlTiming:
    """Integer-millisecond control schedule."""

    name: str
    physics_interval_ms: int = 2
    policy_interval_ms: int = 10
    horizon_ms: int = 8160
    interpolation_ms: int = 0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Timing name must not be empty")

        for value in (
            self.physics_interval_ms,
            self.policy_interval_ms,
            self.horizon_ms,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "Timing intervals must be positive integers"
                )

        if (
            type(self.interpolation_ms) is not int
            or self.interpolation_ms < 0
        ):
            raise ValueError("Invalid interpolation duration")

        if self.policy_interval_ms % self.physics_interval_ms:
            raise ValueError(
                "Policy interval must align with physics steps"
            )

        if self.horizon_ms % self.policy_interval_ms:
            raise ValueError(
                "Horizon must align with policy intervals"
            )

        if self.interpolation_ms % self.physics_interval_ms:
            raise ValueError(
                "Interpolation must align with physics steps"
            )

        if self.interpolation_ms > self.policy_interval_ms:
            raise ValueError(
                "Interpolation cannot exceed policy interval"
            )

    @property
    def physics_steps_per_policy_update(self) -> int:
        return (
            self.policy_interval_ms
            // self.physics_interval_ms
        )

    @property
    def maximum_physics_steps(self) -> int:
        return self.horizon_ms // self.physics_interval_ms

    @property
    def maximum_policy_updates(self) -> int:
        return self.horizon_ms // self.policy_interval_ms

    @property
    def interpolation_steps(self) -> int:
        return (
            self.interpolation_ms
            // self.physics_interval_ms
        )

    @property
    def policy_frequency_hz(self) -> float:
        return 1000.0 / self.policy_interval_ms

    def verify_physics_timestep(
        self,
        timestep_s: float,
    ) -> None:
        """Reject disagreement with the actual simulator timestep."""
        if not math.isclose(
            timestep_s,
            self.physics_interval_ms / 1000,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Simulator timestep mismatch")


def build_timing_variants() -> tuple[BCControlTiming, ...]:
    """Return the predeclared timing experiment matrix."""
    return (
        BCControlTiming(
            name="T0_immediate_10ms",
            policy_interval_ms=10,
        ),
        BCControlTiming(
            name="T1_immediate_20ms",
            policy_interval_ms=20,
        ),
        BCControlTiming(
            name="T2_immediate_40ms",
            policy_interval_ms=40,
        ),
        BCControlTiming(
            name="T3_immediate_80ms",
            policy_interval_ms=80,
        ),
        BCControlTiming(
            name="T4_immediate_160ms",
            policy_interval_ms=160,
        ),
        BCControlTiming(
            name="T5_interpolated_160ms",
            policy_interval_ms=160,
            interpolation_ms=100,
        ),
    )


def validate_actuator_command(
    command: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> None:
    """Reject invalid commands without implicit clipping."""
    if (
        command.shape != (8,)
        or lower.shape != (8,)
        or upper.shape != (8,)
    ):
        raise ValueError("Expected eight actuator values")

    if not all(
        np.all(np.isfinite(values))
        for values in (command, lower, upper)
    ):
        raise ValueError("Nonfinite actuator command or limits")

    if np.any(lower > upper):
        raise ValueError("Invalid actuator bounds")

    if np.any(command < lower) or np.any(command > upper):
        raise ValueError("Actuator command exceeds limits")


def schedule_actuator_commands(
    start: FloatArray,
    target: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    timing: BCControlTiming,
    arm_ids: tuple[int, ...],
) -> FloatArray:
    """Construct and validate a complete policy-interval schedule.

    Interpolation starts from the previous actuator command,
    not the measured joint position. Non-arm controls are
    preserved and are not interpolated.
    """
    validate_actuator_command(start, lower, upper)
    validate_actuator_command(target, lower, upper)

    if (
        len(arm_ids) != 7
        or len(set(arm_ids)) != 7
        or any(index < 0 or index >= 8 for index in arm_ids)
    ):
        raise ValueError("Invalid arm actuator mapping")

    arm_indices = list(arm_ids)

    non_arm_indices = [
        index for index in range(8)
        if index not in arm_ids
    ]

    if not np.array_equal(
        start[non_arm_indices],
        target[non_arm_indices],
    ):
        raise ValueError("Non-arm command must remain unchanged")

    commands = np.repeat(
        target[np.newaxis, :],
        timing.physics_steps_per_policy_update,
        axis=0,
    )

    interpolation_steps = timing.interpolation_steps

    for index in range(interpolation_steps):
        alpha = (index + 1) / interpolation_steps

        # Use the exact target at the interpolation endpoint.
        if index + 1 == interpolation_steps:
            commands[index] = target
        else:
            commands[index, arm_indices] = (
                (1.0 - alpha) * start[arm_indices]
                + alpha * target[arm_indices]
            )

    for command in commands:
        validate_actuator_command(command, lower, upper)

    return commands
