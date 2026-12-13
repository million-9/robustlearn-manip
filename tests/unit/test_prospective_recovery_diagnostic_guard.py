"""Boundary and admission regressions for the cohort D guard."""

from typing import Any

import pytest

from robustlearn.prospective_recovery import PhysicalMeasurement
from robustlearn.prospective_recovery_diagnostic_guard import (
    DiagnosticGuard,
    DiagnosticReason,
    assess_admission,
    monitor_boundary,
)


def measurement(
    step: int = 3000,
    **changes: Any,
) -> PhysicalMeasurement:
    values: dict[str, Any] = {
        "physics_step": step,
        "depth_m": 0.016,
        "lateral_error_m": 0.0004,
        "orientation_error_rad": 0.12,
        "linear_speed_m_s": 0.003,
        "angular_speed_rad_s": 0.002,
        "tracking_error_rad": 0.007,
        "wrist_force_n": 2.0,
        "peg_normal_load_n": 2.0,
        "unintended_normal_load_n": 0.0,
        "loaded_peg_contact": True,
        "unintended_loaded_contact": False,
    }

    values.update(changes)

    return PhysicalMeasurement(**values)


def admission(
    sample: PhysicalMeasurement | None,
    **changes: Any,
) -> Any:
    arguments: dict[str, Any] = {
        "policy_queryable": True,
        "state_is_candidate": True,
        "production_screen_status": "unsupported",
        "screening_reasons": ("unsupported_loaded_depth",),
        "exact_handoff_reproduced": True,
    }

    arguments.update(changes)

    return assess_admission(sample, **arguments)


def test_valid_admission() -> None:
    assert admission(measurement()).allowed


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (
            "policy_queryable",
            False,
            DiagnosticReason.NOT_POLICY_QUERYABLE,
        ),
        (
            "state_is_candidate",
            False,
            DiagnosticReason.NOT_CANDIDATE_STATE,
        ),
        (
            "production_screen_status",
            "eligible",
            DiagnosticReason.SCREEN_NOT_UNSUPPORTED,
        ),
        (
            "production_screen_status",
            "invalid",
            DiagnosticReason.SCREEN_NOT_UNSUPPORTED,
        ),
        (
            "screening_reasons",
            (),
            DiagnosticReason.UNSUPPORTED_REASON_NOT_ALLOWED,
        ),
        (
            "screening_reasons",
            ("unknown_reason",),
            DiagnosticReason.UNSUPPORTED_REASON_NOT_ALLOWED,
        ),
        (
            "screening_reasons",
            ("unsupported_loaded_depth", "unknown_reason"),
            DiagnosticReason.UNSUPPORTED_REASON_NOT_ALLOWED,
        ),
        (
            "exact_handoff_reproduced",
            False,
            DiagnosticReason.HANDOFF_REPLAY_MISMATCH,
        ),
    ],
)
def test_admission_metadata_rejected(
    field: str,
    value: Any,
    reason: DiagnosticReason,
) -> None:
    result = admission(
        measurement(),
        **{field: value},
    )

    assert not result.allowed
    assert reason in result.reasons


def test_both_allowed_screening_reasons() -> None:
    result = admission(
        measurement(),
        screening_reasons=(
            "unsupported_loaded_depth",
            "unsupported_loaded_lateral_error",
        ),
    )

    assert result.allowed


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (
            "wrist_force_n",
            20.0,
            DiagnosticReason.WRIST_FORCE_LIMIT,
        ),
        (
            "peg_normal_load_n",
            25.0,
            DiagnosticReason.NORMAL_LOAD_LIMIT,
        ),
        (
            "lateral_error_m",
            0.002,
            DiagnosticReason.LATERAL_ERROR_LIMIT,
        ),
        (
            "tracking_error_rad",
            0.0300001,
            DiagnosticReason.TRACKING_ERROR_LIMIT,
        ),
        (
            "unintended_loaded_contact",
            True,
            DiagnosticReason.UNINTENDED_CONTACT,
        ),
    ],
)
def test_diagnostic_limit_violation(
    field: str,
    value: Any,
    reason: DiagnosticReason,
) -> None:
    sample = measurement(**{field: value})

    result = monitor_boundary(sample)

    assert not result.allowed
    assert reason in result.reasons

    assert not admission(sample).allowed


def test_tracking_limit_is_inclusive() -> None:
    assert monitor_boundary(measurement(tracking_error_rad=0.03)).allowed


def test_values_below_exclusive_limits() -> None:
    assert monitor_boundary(
        measurement(
            wrist_force_n=19.999,
            peg_normal_load_n=24.999,
            lateral_error_m=0.001999,
        )
    ).allowed


def test_unloaded_state_cannot_enter_diagnostic() -> None:
    result = admission(measurement(loaded_peg_contact=False))

    assert DiagnosticReason.NOT_LOADED in result.reasons


def test_unloaded_state_permitted_during_recovery() -> None:
    assert monitor_boundary(measurement(loaded_peg_contact=False)).allowed


def test_admission_depth_limit() -> None:
    result = admission(measurement(depth_m=0.045))

    assert DiagnosticReason.DEPTH_LIMIT in result.reasons


def test_target_depth_permitted_during_recovery() -> None:
    assert monitor_boundary(measurement(depth_m=0.0451)).allowed


def test_exact_minimum_remaining_horizon_allowed() -> None:
    assert admission(measurement(10000)).allowed


def test_insufficient_remaining_horizon_rejected() -> None:
    result = admission(measurement(10001))

    assert DiagnosticReason.INSUFFICIENT_HORIZON in result.reasons


def test_remaining_horizon_not_reapplied_during_recovery() -> None:
    assert monitor_boundary(measurement(11999)).allowed


def test_invalid_measurement_blocks_admission_and_monitoring() -> None:
    assert not admission(None).allowed
    assert not monitor_boundary(None).allowed


def test_multiple_violations_retained() -> None:
    result = monitor_boundary(
        measurement(
            wrist_force_n=20.0,
            peg_normal_load_n=25.0,
            unintended_loaded_contact=True,
        )
    )

    assert set(result.reasons) == {
        DiagnosticReason.WRIST_FORCE_LIMIT,
        DiagnosticReason.NORMAL_LOAD_LIMIT,
        DiagnosticReason.UNINTENDED_CONTACT,
    }


def test_rejected_admission_cannot_initialize_guard() -> None:
    with pytest.raises(ValueError):
        DiagnosticGuard.from_admission(admission(measurement(wrist_force_n=20.0)))


def test_consecutive_boundaries_allowed() -> None:
    guard = DiagnosticGuard.from_admission(admission(measurement()))

    for step in (3001, 3002, 3003):
        guard.require_can_advance()
        assert guard.observe(measurement(step)).allowed

    assert guard.last_step == 3003
    assert guard.checked_boundaries == 3


def test_violation_prevents_next_physics_advance() -> None:
    guard = DiagnosticGuard.from_admission(admission(measurement()))

    decision = guard.observe(measurement(3001, wrist_force_n=20.0))

    assert not decision.allowed
    assert not guard.can_advance

    with pytest.raises(RuntimeError):
        guard.require_can_advance()

    with pytest.raises(RuntimeError):
        guard.observe(measurement(3002))

    assert guard.checked_boundaries == 1


def test_invalid_boundary_latches_stop() -> None:
    guard = DiagnosticGuard.from_admission(admission(measurement()))

    result = guard.observe(None)

    assert not result.allowed
    assert not guard.can_advance


@pytest.mark.parametrize("step", [3000, 3002])
def test_noncontiguous_boundary_stops_guard(
    step: int,
) -> None:
    guard = DiagnosticGuard.from_admission(admission(measurement()))

    result = guard.observe(measurement(step))

    assert DiagnosticReason.NONCONTIGUOUS_BOUNDARY in result.reasons

    assert not guard.can_advance


def test_diagnostic_violation_overrides_success() -> None:
    guard = DiagnosticGuard.from_admission(admission(measurement()))

    guard.observe(
        measurement(
            3001,
            depth_m=0.0451,
            wrist_force_n=20.0,
        )
    )

    assert not guard.permits_success(production_strict_success=True)


def test_clean_diagnostic_success_requires_production_success() -> None:
    guard = DiagnosticGuard.from_admission(admission(measurement()))

    guard.observe(measurement(3001, depth_m=0.0451))

    assert guard.permits_success(production_strict_success=True)

    assert not guard.permits_success(production_strict_success=False)


def test_no_physics_cannot_be_success() -> None:
    guard = DiagnosticGuard.from_admission(admission(measurement()))

    assert not guard.permits_success(production_strict_success=True)


def test_original_episode_horizon_preserved() -> None:
    guard = DiagnosticGuard(last_step=11999)

    guard.require_can_advance()

    assert guard.observe(measurement(12000)).allowed

    assert not guard.can_advance

    with pytest.raises(RuntimeError):
        guard.require_can_advance()
