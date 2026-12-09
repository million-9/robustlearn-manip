"""Test BC scheduling, timing isolation and actuator validation."""

import numpy as np
import pytest

from robustlearn.bc_control_runtime import (
    BCControlTiming,
    build_timing_variants,
    schedule_actuator_commands,
    validate_actuator_command,
)

ARM_IDS = tuple(range(7))


@pytest.fixture
def command_case():
    start = np.zeros(8, dtype=np.float64)
    target = np.full(8, 0.1, dtype=np.float64)

    start[7] = 255.0
    target[7] = 255.0

    lower = np.full(8, -1.0, dtype=np.float64)
    upper = np.full(8, 1.0, dtype=np.float64)

    lower[7] = 0.0
    upper[7] = 255.0

    return start, target, lower, upper


def test_equal_simulation_horizon():
    variants = build_timing_variants()

    assert len(variants) == 6

    assert {
        variant.maximum_physics_steps
        for variant in variants
    } == {4080}

    assert [
        variant.maximum_policy_updates
        for variant in variants
    ] == [816, 408, 204, 102, 51, 51]


def test_unique_variant_names():
    variants = build_timing_variants()

    assert len({
        variant.name for variant in variants
    }) == len(variants)


def test_timestep_verification():
    timing = BCControlTiming(name="test")

    timing.verify_physics_timestep(0.002)

    with pytest.raises(ValueError, match="timestep"):
        timing.verify_physics_timestep(0.004)


def test_immediate_command_schedule(command_case):
    start, target, lower, upper = command_case

    timing = BCControlTiming(
        name="immediate",
        policy_interval_ms=160,
    )

    commands = schedule_actuator_commands(
        start, target, lower, upper, timing, ARM_IDS
    )

    assert commands.shape == (80, 8)
    assert np.all(commands == target)


def test_interpolated_command_schedule(command_case):
    start, target, lower, upper = command_case

    timing = BCControlTiming(
        name="interpolated",
        policy_interval_ms=160,
        interpolation_ms=100,
    )

    commands = schedule_actuator_commands(
        start, target, lower, upper, timing, ARM_IDS
    )

    assert commands.shape == (80, 8)

    assert np.allclose(commands[0, :7], 0.002)
    assert np.allclose(commands[24, :7], 0.05)
    assert np.array_equal(commands[49], target)
    assert np.all(commands[50:] == target)
    assert np.all(commands[:, 7] == 255.0)


def test_command_arrays_are_not_mutated(command_case):
    start, target, lower, upper = command_case

    start_before = start.copy()
    target_before = target.copy()

    schedule_actuator_commands(
        start,
        target,
        lower,
        upper,
        BCControlTiming(
            name="interpolation",
            policy_interval_ms=160,
            interpolation_ms=100,
        ),
        ARM_IDS,
    )

    assert np.array_equal(start, start_before)
    assert np.array_equal(target, target_before)


def test_out_of_range_endpoint_is_rejected(command_case):
    start, target, lower, upper = command_case

    target[5] = -7.0

    with pytest.raises(ValueError, match="exceeds limits"):
        schedule_actuator_commands(
            start,
            target,
            lower,
            upper,
            BCControlTiming(name="invalid"),
            ARM_IDS,
        )


def test_nonfinite_endpoint_is_rejected(command_case):
    start, target, lower, upper = command_case

    target[5] = np.nan

    with pytest.raises(ValueError, match="Nonfinite"):
        schedule_actuator_commands(
            start,
            target,
            lower,
            upper,
            BCControlTiming(name="invalid"),
            ARM_IDS,
        )


def test_non_arm_control_cannot_change(command_case):
    start, target, lower, upper = command_case

    target[7] = 200.0

    with pytest.raises(ValueError, match="Non-arm"):
        schedule_actuator_commands(
            start,
            target,
            lower,
            upper,
            BCControlTiming(name="invalid"),
            ARM_IDS,
        )


@pytest.mark.parametrize(
    "arm_ids",
    [
        (0, 1, 2, 3, 4, 5),
        (0, 1, 2, 3, 4, 5, 5),
        (0, 1, 2, 3, 4, 5, 8),
    ],
)
def test_invalid_arm_mapping(command_case, arm_ids):
    start, target, lower, upper = command_case

    with pytest.raises(ValueError, match="mapping"):
        schedule_actuator_commands(
            start,
            target,
            lower,
            upper,
            BCControlTiming(name="invalid"),
            arm_ids,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"physics_interval_ms": 0},
        {"policy_interval_ms": 3},
        {"policy_interval_ms": True},
        {"policy_interval_ms": 10.0},
        {"horizon_ms": 8159},
        {"interpolation_ms": -2},
        {"interpolation_ms": 3},
        {"interpolation_ms": 20},
    ],
)
def test_invalid_timing_configuration(kwargs):
    with pytest.raises(ValueError):
        BCControlTiming(name="invalid", **kwargs)


def test_valid_actuator_boundary(command_case):
    _, target, lower, upper = command_case

    target[5] = lower[5]

    validate_actuator_command(target, lower, upper)


def test_reversed_actuator_bounds(command_case):
    _, target, lower, upper = command_case

    lower[5] = 2.0

    with pytest.raises(ValueError, match="bounds"):
        validate_actuator_command(target, lower, upper)
