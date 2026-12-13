"""Tests for independent physical evidence reconstruction."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from robustlearn.prospective_recovery import PhysicalMeasurement
from robustlearn.prospective_recovery_integrity import EvidenceIntegrityError
from robustlearn.prospective_recovery_physical_integrity import (
    IndependentTermination,
    boolean,
    magnitude,
    nearest_square_orientation,
    physical_array,
    physically_qualified,
    rotation_matrix,
)


def measurement(
    step: int = 1,
    **changes: Any,
) -> PhysicalMeasurement:
    base = PhysicalMeasurement(
        physics_step=step,
        depth_m=0.0451,
        lateral_error_m=0.0001,
        orientation_error_rad=0.001,
        linear_speed_m_s=0.0001,
        angular_speed_rad_s=0.001,
        tracking_error_rad=0.001,
        wrist_force_n=1.0,
        peg_normal_load_n=0.0,
        unintended_normal_load_n=0.0,
        loaded_peg_contact=False,
        unintended_loaded_contact=False,
    )

    return replace(base, **changes)


@pytest.mark.parametrize(
    "index",
    [0, 1, 2, 3],
)
def test_fourfold_equivalent_orientation(
    index: int,
) -> None:
    yaw = index * np.pi / 2.0

    c = np.cos(yaw)
    s = np.sin(yaw)

    nominal = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )

    rotation = np.asarray(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    angle, vector = nearest_square_orientation(
        rotation @ nominal,
        np.eye(3),
    )

    assert angle == pytest.approx(0.0, abs=1e-7)
    assert np.linalg.norm(vector) < 1e-7


def test_nonzero_orientation_error() -> None:
    yaw = 0.1

    c = np.cos(yaw)
    s = np.sin(yaw)

    nominal = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )

    rotation = np.asarray(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    angle, _ = nearest_square_orientation(
        rotation @ nominal,
        np.eye(3),
    )

    assert angle == pytest.approx(0.1)


def test_reflection_rejected() -> None:
    with pytest.raises(
        EvidenceIntegrityError,
        match="Improper rotation",
    ):
        rotation_matrix(np.diag([1.0, 1.0, -1.0]))


def test_nonorthogonal_rotation_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        rotation_matrix(np.diag([1.0, 2.0, 1.0]))


@pytest.mark.parametrize(
    "value",
    [
        [0.0, 0.0],
        [0.0, float("nan"), 0.0],
        [0.0, float("inf"), 0.0],
        [True, False, True],
        ["0.0", "0.0", "0.0"],
    ],
)
def test_invalid_physical_array(
    value: Any,
) -> None:
    with pytest.raises(EvidenceIntegrityError):
        physical_array(value, (3,))


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf"), True],
)
def test_invalid_magnitude(value: Any) -> None:
    with pytest.raises(EvidenceIntegrityError):
        magnitude(value)


def test_nonboolean_flag_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        boolean(1)


def test_first_qualified_boundary_zero_dwell() -> None:
    monitor = IndependentTermination()

    decision = monitor.update(measurement())

    assert decision["phase"] == "dwell"
    assert decision["arrival_step"] == 1
    assert decision["dwell_elapsed_steps"] == 0


def test_exact_elapsed_dwell_required() -> None:
    monitor = IndependentTermination()

    for step in range(1, 81):
        decision = monitor.update(measurement(step))

        assert decision["reason"] is None

    decision = monitor.update(measurement(81))

    assert decision["reason"] == "success"
    assert decision["dwell_elapsed_steps"] == 80


def test_delayed_velocity_qualification() -> None:
    monitor = IndependentTermination()

    for step in range(1, 11):
        decision = monitor.update(
            measurement(
                step,
                linear_speed_m_s=0.01,
            )
        )

        assert decision["phase"] == "settling"

    decision = monitor.update(measurement(11))

    assert decision["arrival_step"] == 1
    assert decision["dwell_elapsed_steps"] == 0
    assert decision["hold_elapsed_steps"] == 10


def test_velocity_loss_resets_dwell() -> None:
    monitor = IndependentTermination()

    monitor.update(measurement(1))

    monitor.update(measurement(2))

    decision = monitor.update(
        measurement(
            3,
            linear_speed_m_s=0.01,
        )
    )

    assert decision["dwell_elapsed_steps"] == 0

    decision = monitor.update(measurement(4))

    assert decision["dwell_elapsed_steps"] == 0


def test_arrival_loss_terminates() -> None:
    monitor = IndependentTermination()

    monitor.update(measurement(1))

    decision = monitor.update(measurement(2, depth_m=0.044))

    assert decision["reason"] == "qualified_arrival_lost"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {"depth_m": 0.05},
            "excessive_depth",
        ),
        (
            {"wrist_force_n": 50.0},
            "force_limit",
        ),
        (
            {"unintended_loaded_contact": True},
            "unintended_loaded_contact",
        ),
        (
            {"lateral_error_m": 0.0022},
            "lateral_failure",
        ),
        (
            {"orientation_error_rad": 0.02},
            "orientation_unqualified_arrival",
        ),
    ],
)
def test_physical_termination_precedence(
    changes: dict[str, Any],
    reason: str,
) -> None:
    monitor = IndependentTermination()

    decision = monitor.update(measurement(**changes))

    assert decision["reason"] == reason
    assert decision["terminated"]


def test_horizon_without_success() -> None:
    monitor = IndependentTermination(
        last_step=11999,
    )

    decision = monitor.update(
        measurement(
            12000,
            depth_m=0.02,
        )
    )

    assert decision["reason"] == "episode_horizon"
    assert decision["truncated"]


def test_nonconsecutive_measurement_rejected() -> None:
    with pytest.raises(
        EvidenceIntegrityError,
        match="Nonconsecutive",
    ):
        IndependentTermination().update(measurement(2))


def test_physics_after_termination_rejected() -> None:
    monitor = IndependentTermination()

    monitor.update(
        measurement(
            1,
            wrist_force_n=50.0,
        )
    )

    with pytest.raises(EvidenceIntegrityError):
        monitor.update(measurement(2))


def test_qualified_physical_measurement() -> None:
    assert physically_qualified(measurement())


def test_force_limit_not_physically_qualified() -> None:
    assert not physically_qualified(
        measurement(
            wrist_force_n=50.0,
        )
    )


def _contract_measurement(
    step: int = 1,
    **overrides: object,
) -> PhysicalMeasurement:
    """Construct a valid settled measurement for contract tests."""
    from dataclasses import replace
    from typing import Any, cast

    baseline = PhysicalMeasurement(
        physics_step=step,
        depth_m=0.0451,
        lateral_error_m=0.0001,
        orientation_error_rad=0.001,
        linear_speed_m_s=0.0001,
        angular_speed_rad_s=0.0001,
        tracking_error_rad=0.001,
        wrist_force_n=1.0,
        peg_normal_load_n=1.0,
        unintended_normal_load_n=0.0,
        loaded_peg_contact=True,
        unintended_loaded_contact=False,
    )

    return replace(
        baseline,
        **cast(dict[str, Any], overrides),
    )


def test_orientation_reason_serialization_contract() -> None:
    monitor = IndependentTermination(last_step=5165)

    measurement = PhysicalMeasurement(
        physics_step=5166,
        depth_m=0.0450051933996507,
        lateral_error_m=0.00017164807742233034,
        orientation_error_rad=0.0409394590830968,
        linear_speed_m_s=0.0036629948648727287,
        angular_speed_rad_s=3.4682880847050455e-05,
        tracking_error_rad=0.0066636953826836685,
        wrist_force_n=0.5512493865030793,
        peg_normal_load_n=0.0,
        unintended_normal_load_n=0.0,
        loaded_peg_contact=False,
        unintended_loaded_contact=False,
    )

    assert monitor.update(measurement) == {
        "physics_step": 5166,
        "phase": "finished",
        "terminated": True,
        "truncated": False,
        "reason": "orientation_unqualified_arrival",
        "qualified_arrival": False,
        "velocity_qualified": False,
        "arrival_step": None,
        "dwell_elapsed_steps": 0,
        "hold_elapsed_steps": 0,
    }


def test_arrival_lost_reason_serialization_contract() -> None:
    monitor = IndependentTermination()

    first = monitor.update(_contract_measurement(1))

    assert first["phase"] == "dwell"
    assert first["arrival_step"] == 1

    decision = monitor.update(
        _contract_measurement(
            2,
            depth_m=0.0449,
        )
    )

    assert decision["reason"] == "qualified_arrival_lost"
    assert decision["terminated"]
    assert not decision["truncated"]
    assert not decision["qualified_arrival"]
    assert decision["dwell_elapsed_steps"] == 0
    assert decision["arrival_step"] == 1
    assert decision["hold_elapsed_steps"] == 1


def test_hold_budget_reason_and_truncation_contract() -> None:
    monitor = IndependentTermination()

    for step in range(1, 502):
        decision = monitor.update(
            _contract_measurement(
                step,
                linear_speed_m_s=0.001,
            )
        )

        if step < 501:
            assert decision["phase"] == "settling"
            assert not decision["terminated"]
            assert not decision["truncated"]
        else:
            assert decision["reason"] == "terminal_hold_budget"
            assert decision["phase"] == "finished"
            assert decision["truncated"]
            assert not decision["terminated"]
            assert decision["hold_elapsed_steps"] == 500
            assert decision["dwell_elapsed_steps"] == 0


def test_unintended_contact_reason_serialization_contract() -> None:
    monitor = IndependentTermination()

    decision = monitor.update(
        _contract_measurement(
            unintended_loaded_contact=True,
            unintended_normal_load_n=1.0,
        )
    )

    assert decision["reason"] == "unintended_loaded_contact"
    assert decision["terminated"]
    assert not decision["truncated"]
    assert not decision["qualified_arrival"]
    assert not decision["velocity_qualified"]


def test_episode_horizon_truncation_contract() -> None:
    monitor = IndependentTermination(
        last_step=11999,
    )

    decision = monitor.update(
        _contract_measurement(
            12000,
            depth_m=0.020,
        )
    )

    assert decision["reason"] == "episode_horizon"
    assert decision["truncated"]
    assert not decision["terminated"]


def test_independent_reason_vocabulary_contract() -> None:
    import ast
    import inspect

    from robustlearn.v2_termination import StopReason

    tree = ast.parse(inspect.getsource(IndependentTermination))

    emitted = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue

        if not any(
            isinstance(target, ast.Name) and target.id == "reason" for target in node.targets
        ):
            continue

        value = node.value

        assert isinstance(value, ast.Attribute)
        assert value.attr == "value"
        assert isinstance(value.value, ast.Attribute)
        assert isinstance(value.value.value, ast.Name)
        assert value.value.value.id == "StopReason"

        emitted.add(StopReason[value.value.attr])

    assert emitted == (set(StopReason) - {StopReason.INVALID_STATE})
