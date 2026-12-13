"""Regression tests for diagnostic recovery outcome classification."""

from unittest.mock import Mock

import pytest

from robustlearn.prospective_recovery_diagnostic_execution import (
    DiagnosticIntervalResult,
    IntervalStop,
)
from robustlearn.prospective_recovery_diagnostic_recovery import (
    DiagnosticExpert,
    DiagnosticOutcome,
    DiagnosticQuery,
    classify_interval,
)


@pytest.mark.parametrize(
    ("stop", "expected"),
    [
        (
            IntervalStop.DIAGNOSTIC_VIOLATION,
            DiagnosticOutcome.GUARD_INTERRUPTED,
        ),
        (
            IntervalStop.SCHEDULE_COMPLETED,
            None,
        ),
        (
            IntervalStop.HOLD_REQUIRED,
            None,
        ),
        (
            IntervalStop.HORIZON_EXHAUSTED,
            DiagnosticOutcome.EXECUTION_ERROR,
        ),
        (
            IntervalStop.EXECUTION_ERROR,
            DiagnosticOutcome.EXECUTION_ERROR,
        ),
    ],
)
def test_interval_classification(
    stop: IntervalStop,
    expected: DiagnosticOutcome | None,
) -> None:
    result = Mock(spec=DiagnosticIntervalResult)

    result.stop = stop
    result.accounting_passed = True
    result.transitions = (Mock(),)

    assert classify_interval(result) is expected


def test_accounting_error_overrides_guard_outcome() -> None:
    result = Mock(spec=DiagnosticIntervalResult)

    result.accounting_passed = False
    result.stop = IntervalStop.DIAGNOSTIC_VIOLATION

    assert classify_interval(result) is DiagnosticOutcome.EXECUTION_ERROR


@pytest.mark.parametrize(
    ("success", "terminated", "truncated", "expected"),
    [
        (
            True,
            True,
            False,
            DiagnosticOutcome.STRICT_SUCCESS,
        ),
        (
            False,
            True,
            False,
            DiagnosticOutcome.PHYSICAL_FAILURE,
        ),
        (
            False,
            False,
            True,
            DiagnosticOutcome.TIMEOUT,
        ),
        (
            False,
            True,
            True,
            DiagnosticOutcome.EXECUTION_ERROR,
        ),
    ],
)
def test_terminal_classification(
    success: bool,
    terminated: bool,
    truncated: bool,
    expected: DiagnosticOutcome,
) -> None:
    result = Mock(spec=DiagnosticIntervalResult)

    result.accounting_passed = True
    result.stop = IntervalStop.PRODUCTION_TERMINATION
    result.strict_success = success

    transition = Mock()

    decision = transition.boundary.decision
    decision.terminated = terminated
    decision.truncated = truncated
    decision.success = success

    result.transitions = (transition,)

    assert classify_interval(result) is expected


def test_unqualified_success_is_integrity_error() -> None:
    result = Mock(spec=DiagnosticIntervalResult)

    result.accounting_passed = True
    result.stop = IntervalStop.PRODUCTION_TERMINATION
    result.strict_success = False

    transition = Mock()

    transition.boundary.decision.terminated = True
    transition.boundary.decision.truncated = False
    transition.boundary.decision.success = True

    result.transitions = (transition,)

    assert classify_interval(result) is DiagnosticOutcome.EXECUTION_ERROR


def test_diagnostic_query_is_not_training_label() -> None:
    query = DiagnosticQuery(
        physics_step=3000,
        boundary_sha256="example",
        screening_status="unsupported",
        screening_state_kind="candidate",
        screening_reasons=("unsupported_loaded_depth",),
        expert_phase="retreat",
        expert_reason="candidate",
        has_candidate=True,
        absolute_target_rad=(0.0,) * 7,
        nonmutating=True,
    )

    assert not query.accepted_for_training
    assert not query.production_screen_enforced


def test_raw_expert_requires_admission() -> None:
    runtime = Mock()

    runtime.diagnostic_active = False
    runtime.can_query_policy = True

    with pytest.raises(RuntimeError, match="admitted"):
        DiagnosticExpert().query(runtime)
