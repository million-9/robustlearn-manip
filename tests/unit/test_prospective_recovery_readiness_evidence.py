"""Regression tests for the independent evidence readiness connection."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

import robustlearn.prospective_recovery_aggregation as aggregation
import robustlearn.prospective_recovery_evidence as evidence
import robustlearn.prospective_recovery_gates as gates
from robustlearn.prospective_recovery_evidence import CombinedEvidenceReport
from robustlearn.prospective_recovery_journal import ExecutionJournal
from robustlearn.prospective_recovery_runner import Cohort, Scenario


def scenario() -> Scenario:
    return Scenario(
        scenario_id="readiness-evidence-regression",
        cohort=Cohort.INITIAL,
        condition="near_nominal_translation",
        environment_seed=140001,
        x_m=0.0,
        y_m=0.0,
        yaw_rad=0.0,
    )


def readiness() -> gates.ReadinessAssessment:
    return gates.ReadinessAssessment(
        complete_primary_population=True,
        runtime_integrity_passed=True,
        supported_initial_strata=("near_nominal_translation",),
        supported_recovery_regimes=("loaded_intermediate",),
        unrestricted_collection_supported=False,
        restricted_collection_candidate=True,
        actual_v2_learner_validation_pending=True,
        historical_policy_diagnostic_only=True,
        gates=(),
    )


def blocked_readiness() -> gates.ReadinessAssessment:
    return replace(
        readiness(),
        runtime_integrity_passed=False,
        supported_initial_strata=(),
        supported_recovery_regimes=(),
        unrestricted_collection_supported=False,
        restricted_collection_candidate=False,
    )


def evidence_report() -> CombinedEvidenceReport:
    return CombinedEvidenceReport(
        execution_id=scenario().execution_id,
        outcome="strict_success",
        structural_passed=True,
        physical_passed=True,
        integrity_passed=True,
        interval_files=64,
        reconstructed_boundaries=5208,
        timing_checks=5208,
        actuator_checks=5208,
        frozen_hold_checks=177,
        handoff_boundary_verified=False,
        recovery_peaks_verified=True,
        reset_telemetry_independently_verified=False,
        issues=(),
    )


def test_verified_population_preserves_original_assessment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal = Mock(spec=ExecutionJournal)

    expected_integrity = gates.IntegrityAssessment()
    expected_readiness = readiness()

    recorded = Mock(
        return_value=(
            expected_integrity,
            expected_readiness,
        )
    )

    verifier = Mock(return_value=(evidence_report(),))

    monkeypatch.setattr(
        gates,
        "_assess_recorded_primary_journal",
        recorded,
    )

    monkeypatch.setattr(
        evidence,
        "verify_combined_population",
        verifier,
    )

    scenarios = [scenario()]

    integrity, result = gates.assess_primary_journal(
        journal,
        scenarios,
    )

    assert integrity == expected_integrity
    assert result == expected_readiness

    verifier.assert_called_once_with(journal, scenarios)


def test_incomplete_population_remains_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal = Mock(spec=ExecutionJournal)

    expected = replace(
        blocked_readiness(),
        complete_primary_population=False,
    )

    monkeypatch.setattr(
        gates,
        "_assess_recorded_primary_journal",
        Mock(
            return_value=(
                gates.IntegrityAssessment(nonfinal_executions=1),
                expected,
            )
        ),
    )

    verifier = Mock()

    monkeypatch.setattr(
        evidence,
        "verify_combined_population",
        verifier,
    )

    integrity, result = gates.assess_primary_journal(
        journal,
        [scenario()],
    )

    assert integrity.nonfinal_executions == 1
    assert result == expected
    assert not result.restricted_collection_candidate

    verifier.assert_not_called()


def test_runtime_integrity_failure_remains_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal = Mock(spec=ExecutionJournal)

    monkeypatch.setattr(
        gates,
        "_assess_recorded_primary_journal",
        Mock(
            return_value=(
                gates.IntegrityAssessment(runtime_accounting_errors=1),
                blocked_readiness(),
            )
        ),
    )

    verifier = Mock()

    monkeypatch.setattr(
        evidence,
        "verify_combined_population",
        verifier,
    )

    integrity, result = gates.assess_primary_journal(
        journal,
        [scenario()],
    )

    assert integrity.runtime_accounting_errors == 1
    assert not result.runtime_integrity_passed
    assert not result.restricted_collection_candidate

    verifier.assert_not_called()


@pytest.mark.parametrize(
    "failure_kind",
    [
        "structural",
        "physical",
        "combined",
        "reported_issue",
        "missing",
        "duplicate",
        "wrong_identity",
    ],
)
def test_independent_failure_blocks_collection(
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    journal = Mock(spec=ExecutionJournal)

    monkeypatch.setattr(
        gates,
        "_assess_recorded_primary_journal",
        Mock(
            return_value=(
                gates.IntegrityAssessment(),
                readiness(),
            )
        ),
    )

    report = evidence_report()

    reports: tuple[CombinedEvidenceReport, ...]

    if failure_kind == "structural":
        reports = (replace(report, structural_passed=False),)

    elif failure_kind == "physical":
        reports = (replace(report, physical_passed=False),)

    elif failure_kind == "combined":
        reports = (replace(report, integrity_passed=False),)

    elif failure_kind == "reported_issue":
        reports = (replace(report, issues=("corrupt_interval",)),)

    elif failure_kind == "missing":
        reports = ()

    elif failure_kind == "duplicate":
        reports = (report, report)

    elif failure_kind == "wrong_identity":
        reports = (replace(report, execution_id="different-case"),)

    else:
        raise ValueError(failure_kind)

    monkeypatch.setattr(
        evidence,
        "verify_combined_population",
        Mock(return_value=reports),
    )

    assessments: list[object] = []

    assessment_reader = Mock(
        return_value=assessments,
    )

    monkeypatch.setattr(
        aggregation,
        "assess_journal",
        assessment_reader,
    )

    evaluator = Mock(
        return_value=blocked_readiness(),
    )

    monkeypatch.setattr(
        gates,
        "evaluate_readiness",
        evaluator,
    )

    scenarios = [scenario()]

    integrity, result = gates.assess_primary_journal(
        journal,
        scenarios,
    )

    assert integrity.accounting_violations == 1

    assert not result.runtime_integrity_passed
    assert not result.restricted_collection_candidate
    assert not result.unrestricted_collection_supported
    assert result.supported_initial_strata == ()
    assert result.supported_recovery_regimes == ()

    assessment_reader.assert_called_once_with(
        journal,
        scenarios,
    )

    evaluator.assert_called_once_with(
        assessments,
        integrity,
    )


def test_inconsistent_gate_result_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    journal = Mock(spec=ExecutionJournal)

    monkeypatch.setattr(
        gates,
        "_assess_recorded_primary_journal",
        Mock(
            return_value=(
                gates.IntegrityAssessment(),
                readiness(),
            )
        ),
    )

    monkeypatch.setattr(
        evidence,
        "verify_combined_population",
        Mock(return_value=()),
    )

    monkeypatch.setattr(
        aggregation,
        "assess_journal",
        Mock(return_value=[]),
    )

    monkeypatch.setattr(
        gates,
        "evaluate_readiness",
        Mock(return_value=readiness()),
    )

    with pytest.raises(
        RuntimeError,
        match="did not block readiness",
    ):
        gates.assess_primary_journal(
            journal,
            [scenario()],
        )
