"""Regression tests for independent persisted interval verification."""

from typing import Any

import pytest

from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
    ReconstructedAccounting,
    count,
    vector,
    verify_interval,
)


def interval() -> dict[str, Any]:
    decision = {
        "physics_step": 1,
        "terminated": False,
        "truncated": False,
        "reason": None,
    }

    return {
        "interval_number": 1,
        "phase": "generation",
        "start_step": 0,
        "requested_action_rad": [0.1] * 7,
        "requested_absolute_target_rad": [0.1] * 7,
        "requested_action_mode": "absolute",
        "planned_steps": 1,
        "attempted_steps": 1,
        "observed_completed_physics_steps": 1,
        "captured_steps": 1,
        "uncaptured_physics_steps": 0,
        "accounting_uncertain_attempts": 0,
        "error": None,
        "final_decision": dict(decision),
        "transitions": [
            {
                "physics_step": 1,
                "applied_command": [0.1] * 8,
                "boundary": {
                    "telemetry": {
                        "physics_step": 1,
                        "transition": {
                            "actuator_controls": [0.1] * 8,
                        },
                    },
                    "observation": {
                        "physics_step": 1,
                    },
                    "decision": dict(decision),
                },
                "measurement": {
                    "physics_step": 1,
                },
            }
        ],
    }


def command() -> dict[str, Any]:
    return {
        "phase": "generation",
        "start_step": 0,
        "requested_absolute_target_rad": [0.1] * 7,
        "observed_completed_steps": 1,
        "captured_steps": 1,
        "accounting_uncertain_attempts": 0,
        "error": None,
    }


def verify(data: dict[str, Any]) -> None:
    verify_interval(
        data,
        command(),
        expected_number=1,
        expected_start=0,
        accounting=ReconstructedAccounting(),
    )


def test_valid_interval_reconstructed() -> None:
    accounting = ReconstructedAccounting()

    result = verify_interval(
        interval(),
        command(),
        expected_number=1,
        expected_start=0,
        accounting=accounting,
    )

    assert result.captured_steps == 1
    assert result.end_step == 1
    assert result.applied_command_checks == 1
    assert accounting.results == 1
    assert accounting.captured_steps == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("interval_number", 2),
        ("start_step", 80),
        ("phase", "recovery"),
        ("captured_steps", 2),
        ("observed_completed_physics_steps", 2),
        ("attempted_steps", 2),
        ("planned_steps", 0),
        ("uncaptured_physics_steps", 1),
        ("accounting_uncertain_attempts", 1),
        ("requested_action_mode", "residual"),
        ("requested_action_rad", [0.2] * 7),
        ("requested_absolute_target_rad", [0.2] * 7),
        ("error", "unexpected error"),
    ],
)
def test_interval_corruption_rejected(
    field: str,
    value: Any,
) -> None:
    data = interval()
    data[field] = value

    with pytest.raises(EvidenceIntegrityError):
        verify(data)


def test_missing_transition_rejected() -> None:
    data = interval()
    data["transitions"] = []

    with pytest.raises(
        EvidenceIntegrityError,
        match="Transition count",
    ):
        verify(data)


@pytest.mark.parametrize(
    "location",
    [
        "transition",
        "telemetry",
        "observation",
        "decision",
        "measurement",
    ],
)
def test_boundary_step_corruption_rejected(
    location: str,
) -> None:
    data = interval()

    transition = data["transitions"][0]

    if location == "transition":
        transition["physics_step"] = 2

    elif location == "measurement":
        transition["measurement"]["physics_step"] = 2

    else:
        transition["boundary"][location]["physics_step"] = 2

    with pytest.raises(
        EvidenceIntegrityError,
        match="boundary identity",
    ):
        verify(data)


def test_applied_command_corruption_rejected() -> None:
    data = interval()

    data["transitions"][0]["applied_command"][0] = 0.5

    with pytest.raises(
        EvidenceIntegrityError,
        match="Applied command",
    ):
        verify(data)


def test_terminal_decision_corruption_rejected() -> None:
    data = interval()

    data["final_decision"]["terminated"] = True

    with pytest.raises(
        EvidenceIntegrityError,
        match="final decision disagrees",
    ):
        verify(data)


def test_accounting_reconciliation() -> None:
    accounting = ReconstructedAccounting(
        results=1,
        planned_steps=1,
        attempted_steps=1,
        observed_completed_steps=1,
        captured_steps=1,
    )

    accounting.verify_against(vars(accounting))


def test_accounting_tampering_rejected() -> None:
    accounting = ReconstructedAccounting(
        results=1,
        captured_steps=1,
    )

    stored = dict(vars(accounting))
    stored["captured_steps"] = 80

    with pytest.raises(
        EvidenceIntegrityError,
        match="captured_steps",
    ):
        accounting.verify_against(stored)


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, None, "1"],
)
def test_invalid_counter_rejected(
    value: Any,
) -> None:
    with pytest.raises(EvidenceIntegrityError):
        count(value)


@pytest.mark.parametrize(
    "value",
    [
        [0.0] * 6,
        [float("nan")] * 7,
        [float("inf")] * 7,
        [True] * 7,
        ["0.0"] * 7,
        None,
    ],
)
def test_invalid_vector_rejected(
    value: Any,
) -> None:
    with pytest.raises(EvidenceIntegrityError):
        vector(value, 7)


def test_valid_vector() -> None:
    assert vector([0.1] * 7, 7) == (0.1,) * 7
