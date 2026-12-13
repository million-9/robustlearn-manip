"""Tests for the integrated evidence verification gate."""

from dataclasses import replace
from typing import Any

import pytest

from robustlearn.prospective_recovery_evidence import (
    CombinedEvidenceReport,
    fingerprint,
    require_verified_population,
    verify_actuator_boundary,
    verify_outcome,
    verify_transition_timing,
)
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)


def report(
    identity: str = "case-1",
) -> CombinedEvidenceReport:
    return CombinedEvidenceReport(
        execution_id=identity,
        outcome="timeout",
        structural_passed=True,
        physical_passed=True,
        integrity_passed=True,
        interval_files=1,
        reconstructed_boundaries=80,
        timing_checks=80,
        actuator_checks=80,
        frozen_hold_checks=0,
        handoff_boundary_verified=True,
        recovery_peaks_verified=True,
        reset_telemetry_independently_verified=False,
        issues=(),
    )


def test_verified_population_accepted() -> None:
    require_verified_population(
        [report()],
        ["case-1"],
    )


@pytest.mark.parametrize(
    "field",
    [
        "structural_passed",
        "physical_passed",
        "integrity_passed",
    ],
)
def test_failed_layer_blocks_readiness(
    field: str,
) -> None:
    if field == "structural_passed":
        failed = replace(report(), structural_passed=False)
    elif field == "physical_passed":
        failed = replace(report(), physical_passed=False)
    elif field == "integrity_passed":
        failed = replace(report(), integrity_passed=False)
    else:
        raise ValueError(f"Unexpected verification field: {field}")

    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            [failed],
            ["case-1"],
        )


def test_missing_report_blocks_readiness() -> None:
    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            [report()],
            ["case-1", "case-2"],
        )


def test_duplicate_report_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            [report(), report()],
            ["case-1"],
        )


def test_duplicate_expected_identity_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            [report()],
            ["case-1", "case-1"],
        )


def test_empty_population_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        require_verified_population([], [])


def test_wrong_population_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            [report("different-case")],
            ["case-1"],
        )


def test_reported_issue_blocks_readiness() -> None:
    failed = replace(
        report(),
        issues=("unresolved_interval",),
    )

    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            [failed],
            ["case-1"],
        )


def test_fingerprint_key_order_independent() -> None:
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})


def timing_boundary() -> dict[str, Any]:
    return {
        "telemetry": {
            "physics_step": 1,
            "contract_sha256": "test-contract",
            "current": {
                "time_s": 0.002,
            },
            "transition": {
                "kind": "completed_transition",
                "configuration_time_s": 0.0,
                "available_time_s": 0.002,
                "transition_start_s": 0.0,
                "transition_end_s": 0.002,
            },
        },
        "observation": {
            "sample_kind": "completed_transition",
            "telemetry_sha256": "test-contract",
            "time_s": 0.002,
            "wrench_configuration_time_s": 0.0,
        },
    }


def test_valid_timing() -> None:
    verify_transition_timing(timing_boundary())


@pytest.mark.parametrize(
    "field",
    [
        "configuration_time_s",
        "available_time_s",
        "transition_start_s",
        "transition_end_s",
    ],
)
def test_corrupt_transition_timing(
    field: str,
) -> None:
    boundary = timing_boundary()

    boundary["telemetry"]["transition"][field] = 0.1

    with pytest.raises(EvidenceIntegrityError):
        verify_transition_timing(boundary)


def test_wrong_observation_fingerprint() -> None:
    boundary = timing_boundary()

    boundary["observation"]["telemetry_sha256"] = "different-contract"

    with pytest.raises(EvidenceIntegrityError):
        verify_transition_timing(boundary)


def actuator_boundary() -> dict[str, Any]:
    return {
        "actuator_context": {
            "arm_ids": list(range(7)),
            "lower": [-1.0] * 8,
            "upper": [1.0] * 8,
        },
        "telemetry": {
            "current": {
                "previous_arm_targets_rad": [0.0] * 7,
            },
        },
    }


def test_valid_actuator_command() -> None:
    boundary = actuator_boundary()

    verify_actuator_boundary(
        boundary,
        [0.0] * 8,
        boundary["actuator_context"],
    )


def test_out_of_bounds_command_rejected() -> None:
    boundary = actuator_boundary()

    with pytest.raises(EvidenceIntegrityError):
        verify_actuator_boundary(
            boundary,
            [2.0] * 8,
            boundary["actuator_context"],
        )


def test_arm_target_mismatch_rejected() -> None:
    boundary = actuator_boundary()

    with pytest.raises(EvidenceIntegrityError):
        verify_actuator_boundary(
            boundary,
            [0.5] * 8,
            boundary["actuator_context"],
        )


def test_actuator_context_change_rejected() -> None:
    boundary = actuator_boundary()

    context = dict(boundary["actuator_context"])
    context["upper"] = [2.0] * 8

    with pytest.raises(EvidenceIntegrityError):
        verify_actuator_boundary(
            boundary,
            [0.0] * 8,
            context,
        )


def test_exclusion_without_recovery_accepted() -> None:
    verify_outcome(
        {
            "outcome": "screening_excluded",
            "handoff": {},
            "screening_eligible": False,
        },
        None,
        None,
        recovery_steps=0,
        hold_checks=0,
    )


def test_exclusion_with_recovery_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        verify_outcome(
            {
                "outcome": "screening_excluded",
                "handoff": {},
                "screening_eligible": False,
            },
            None,
            None,
            recovery_steps=1,
            hold_checks=0,
        )


def test_timeout_classification_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        verify_outcome(
            {"outcome": "timeout"},
            {
                "reason": "force_limit",
                "terminated": True,
                "truncated": False,
            },
            None,
            recovery_steps=1,
            hold_checks=0,
        )


def test_success_without_terminal_evidence_rejected() -> None:
    with pytest.raises(EvidenceIntegrityError):
        verify_outcome(
            {"outcome": "strict_success"},
            None,
            None,
            recovery_steps=1,
            hold_checks=0,
        )


def test_generation_failure_without_handoff_accepted() -> None:
    verify_outcome(
        {
            "outcome": "generator_command_rejected",
            "handoff": None,
        },
        None,
        None,
        recovery_steps=0,
        hold_checks=0,
    )
