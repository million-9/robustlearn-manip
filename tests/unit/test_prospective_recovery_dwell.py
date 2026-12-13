"""Regression tests for elapsed qualified dwell reconstruction."""

import pytest

from robustlearn.prospective_recovery_runner import (
    update_dwell_reconstruction,
)


def test_first_qualified_boundary_counts_zero() -> None:
    assert update_dwell_reconstruction(
        None,
        physics_step=5128,
        qualified=True,
    ) == (5128, 0)


def test_next_qualified_boundary_counts_one() -> None:
    assert update_dwell_reconstruction(
        5128,
        physics_step=5129,
        qualified=True,
    ) == (5128, 1)


def test_delayed_settling_nominal_regression() -> None:
    start = None
    elapsed = 0

    for step in range(5031, 5209):
        start, elapsed = update_dwell_reconstruction(
            start,
            physics_step=step,
            qualified=step >= 5128,
        )

        expected = max(0, step - 5128)

        assert elapsed == expected

    assert start == 5128
    assert elapsed == 80


def test_immediate_velocity_qualification() -> None:
    start = None
    elapsed = 0

    for step in range(100, 181):
        start, elapsed = update_dwell_reconstruction(
            start,
            physics_step=step,
            qualified=True,
        )

    assert start == 100
    assert elapsed == 80


def test_zero_step_qualification() -> None:
    start, elapsed = update_dwell_reconstruction(
        None,
        physics_step=0,
        qualified=True,
    )

    assert start == 0
    assert elapsed == 0

    assert update_dwell_reconstruction(
        start,
        physics_step=1,
        qualified=True,
    ) == (0, 1)


def test_velocity_loss_resets_dwell() -> None:
    assert update_dwell_reconstruction(
        100,
        physics_step=150,
        qualified=False,
    ) == (None, 0)


def test_requalification_starts_new_dwell() -> None:
    start = None

    for step in range(100, 201):
        qualified = not (140 <= step < 160)

        start, elapsed = update_dwell_reconstruction(
            start,
            physics_step=step,
            qualified=qualified,
        )

        if 140 <= step < 160:
            assert start is None
            assert elapsed == 0

        elif step >= 160:
            assert start == 160
            assert elapsed == step - 160

    assert elapsed == 40


def test_79_intervals_are_not_80() -> None:
    assert update_dwell_reconstruction(
        5128,
        physics_step=5207,
        qualified=True,
    ) == (5128, 79)


def test_exact_80_interval_boundary() -> None:
    assert update_dwell_reconstruction(
        5128,
        physics_step=5208,
        qualified=True,
    ) == (5128, 80)


@pytest.mark.parametrize(
    ("start", "step"),
    [
        (None, -1),
        (-1, 100),
        (100, 100),
        (101, 100),
    ],
)
def test_invalid_dwell_steps(
    start: int | None,
    step: int,
) -> None:
    with pytest.raises(ValueError):
        update_dwell_reconstruction(
            start,
            physics_step=step,
            qualified=True,
        )
