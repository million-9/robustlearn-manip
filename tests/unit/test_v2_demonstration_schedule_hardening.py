"""Adversarial tests for independent V2 actuator reconstruction."""

import numpy as np
import pytest
from numpy.typing import NDArray

from robustlearn.v2_demonstration_schedule import (
    reconstruct_reference_schedule,
)


def reconstruct(
    *,
    start: NDArray[np.float64] | None = None,
    target: NDArray[np.float64] | None = None,
    lower: NDArray[np.float64] | None = None,
    upper: NDArray[np.float64] | None = None,
    arm_ids: tuple[int, ...] = tuple(range(7)),
    physics_steps: int = 5,
    interpolation_steps: int = 3,
) -> NDArray[np.float64]:
    return reconstruct_reference_schedule(
        np.zeros(8) if start is None else start,
        np.zeros(8) if target is None else target,
        np.full(8, -2.0) if lower is None else lower,
        np.full(8, 2.0) if upper is None else upper,
        physics_steps=physics_steps,
        interpolation_steps=interpolation_steps,
        arm_ids=arm_ids,
    )


@pytest.mark.parametrize(
    "arm_ids",
    [
        (0, 1, 2, 3, 4, 5, 5),
        (0, 1, 2, 3, 4, 5, 8),
        (0, 1, 2, 3, 4, 5),
        (0, 1, 2, 3, 4, 5, True),
    ],
)
def test_invalid_arm_mapping(arm_ids: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        reconstruct(arm_ids=arm_ids)


@pytest.mark.parametrize("field", ["start", "target", "lower", "upper"])
def test_nonfinite_inputs(field: str) -> None:
    values = np.zeros(8)
    values[0] = np.nan

    with pytest.raises(ValueError):
        if field == "start":
            reconstruct(start=values)
        elif field == "target":
            reconstruct(target=values)
        elif field == "lower":
            reconstruct(lower=values)
        elif field == "upper":
            reconstruct(upper=values)
        else:
            pytest.fail(f"Unknown schedule field: {field}")


def test_reversed_bounds() -> None:
    lower = np.full(8, -2.0)
    upper = np.full(8, 2.0)
    lower[0] = 3.0

    with pytest.raises(ValueError):
        reconstruct(lower=lower, upper=upper)


def test_target_outside_limits() -> None:
    target = np.zeros(8)
    target[0] = 3.0

    with pytest.raises(ValueError):
        reconstruct(target=target)


def test_non_arm_target_change() -> None:
    target = np.zeros(8)
    target[7] = 0.1

    with pytest.raises(ValueError):
        reconstruct(target=target)


def test_non_arm_preserved_with_nonzero_start() -> None:
    start = np.zeros(8)
    start[7] = 0.75

    target = start.copy()
    target[:7] = 1.0

    actual = reconstruct(start=start, target=target)

    np.testing.assert_array_equal(
        actual[:, 7],
        np.full(5, 0.75),
    )


def test_exact_interpolation_endpoint() -> None:
    target = np.zeros(8)
    target[:7] = 0.3

    actual = reconstruct(target=target)

    np.testing.assert_array_equal(actual[2], target)
    np.testing.assert_array_equal(actual[3], target)
    np.testing.assert_array_equal(actual[4], target)


def test_zero_interpolation() -> None:
    target = np.zeros(8)
    target[:7] = 0.5

    actual = reconstruct(
        target=target,
        interpolation_steps=0,
    )

    np.testing.assert_array_equal(
        actual,
        np.repeat(target[None, :], 5, axis=0),
    )


def test_interpolation_overrun() -> None:
    with pytest.raises(ValueError):
        reconstruct(interpolation_steps=6)


def test_no_input_mutation() -> None:
    start = np.zeros(8)
    target = np.zeros(8)
    target[:7] = 1.0

    original_start = start.copy()
    original_target = target.copy()

    reconstruct(start=start, target=target)

    np.testing.assert_array_equal(start, original_start)
    np.testing.assert_array_equal(target, original_target)
