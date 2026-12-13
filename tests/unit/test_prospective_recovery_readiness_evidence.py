"""Regression tests for the independent evidence readiness connection."""

from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import pytest

import robustlearn.prospective_recovery_aggregation as aggregation
import robustlearn.prospective_recovery_evidence as evidence
import robustlearn.prospective_recovery_gates as gates
import robustlearn.prospective_recovery_parallel as parallel
import robustlearn.prospective_recovery_resume as resume
from robustlearn.prospective_recovery_checkpoint import (
    CheckpointError,
    VerificationCheckpointStore,
)
from robustlearn.prospective_recovery_evidence import CombinedEvidenceReport
from robustlearn.prospective_recovery_fingerprint import (
    FingerprintError,
)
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


@pytest.mark.parametrize("mode", ["parallel", "resumable"])
def test_optimized_verification_preserves_readiness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: Literal["parallel", "resumable"],
) -> None:
    journal = Mock(spec=ExecutionJournal)

    expected = (
        gates.IntegrityAssessment(),
        readiness(),
    )

    monkeypatch.setattr(
        gates,
        "_assess_recorded_primary_journal",
        Mock(return_value=expected),
    )

    legacy = Mock()

    monkeypatch.setattr(
        evidence,
        "verify_combined_population",
        legacy,
    )

    parallel_verifier = Mock(
        return_value=(evidence_report(),),
    )

    resume_verifier = Mock(
        return_value=Mock(
            reports=(evidence_report(),),
        ),
    )

    monkeypatch.setattr(
        parallel,
        "verify_combined_population_parallel",
        parallel_verifier,
    )

    monkeypatch.setattr(
        resume,
        "verify_population_resumable",
        resume_verifier,
    )

    scenarios = [scenario()]
    callback = Mock()

    if mode == "parallel":
        result = gates.assess_primary_journal(
            journal,
            scenarios,
            verification_mode="parallel",
            workers=1,
            parallel_progress=callback,
        )

        parallel_verifier.assert_called_once_with(
            journal,
            scenarios,
            workers=1,
            progress=callback,
        )

        resume_verifier.assert_not_called()

    else:
        store = VerificationCheckpointStore(tmp_path / "checkpoints")

        result = gates.assess_primary_journal(
            journal,
            scenarios,
            verification_mode="resumable",
            repository_root=tmp_path / "repository",
            checkpoint_store=store,
            workers=1,
            force_reconstruction=True,
            resume_progress=callback,
        )

        resume_verifier.assert_called_once_with(
            journal,
            scenarios,
            repository_root=tmp_path / "repository",
            checkpoint_store=store,
            workers=1,
            force_reconstruction=True,
            progress=callback,
        )

        parallel_verifier.assert_not_called()

    assert result == expected

    legacy.assert_not_called()


@pytest.mark.parametrize("mode", ["parallel", "resumable"])
@pytest.mark.parametrize("incomplete", [True, False])
def test_optimized_modes_preserve_early_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: Literal["parallel", "resumable"],
    incomplete: bool,
) -> None:
    journal = Mock(spec=ExecutionJournal)

    expected = (
        gates.IntegrityAssessment(
            nonfinal_executions=int(incomplete),
            runtime_accounting_errors=int(not incomplete),
        ),
        replace(
            blocked_readiness(),
            complete_primary_population=not incomplete,
        ),
    )

    monkeypatch.setattr(
        gates,
        "_assess_recorded_primary_journal",
        Mock(return_value=expected),
    )

    parallel_verifier = Mock()
    resume_verifier = Mock()

    monkeypatch.setattr(
        parallel,
        "verify_combined_population_parallel",
        parallel_verifier,
    )

    monkeypatch.setattr(
        resume,
        "verify_population_resumable",
        resume_verifier,
    )

    if mode == "parallel":
        result = gates.assess_primary_journal(
            journal,
            [scenario()],
            verification_mode=mode,
        )

    else:
        result = gates.assess_primary_journal(
            journal,
            [scenario()],
            verification_mode=mode,
            repository_root=tmp_path / "repository",
            checkpoint_store=VerificationCheckpointStore(tmp_path / "checkpoints"),
        )

    assert result == expected

    parallel_verifier.assert_not_called()
    resume_verifier.assert_not_called()


@pytest.mark.parametrize("mode", ["parallel", "resumable"])
@pytest.mark.parametrize(
    "failure_kind",
    ["failed_report", "missing_report"],
)
def test_optimized_evidence_failure_blocks_readiness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: Literal["parallel", "resumable"],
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

    reports = (
        (
            replace(
                evidence_report(),
                integrity_passed=False,
                physical_passed=False,
                issues=("injected_failure",),
            ),
        )
        if failure_kind == "failed_report"
        else ()
    )

    monkeypatch.setattr(
        parallel,
        "verify_combined_population_parallel",
        Mock(return_value=reports),
    )

    monkeypatch.setattr(
        resume,
        "verify_population_resumable",
        Mock(return_value=Mock(reports=reports)),
    )

    monkeypatch.setattr(
        aggregation,
        "assess_journal",
        Mock(return_value=[]),
    )

    monkeypatch.setattr(
        gates,
        "evaluate_readiness",
        Mock(return_value=blocked_readiness()),
    )

    if mode == "parallel":
        integrity, result = gates.assess_primary_journal(
            journal,
            [scenario()],
            verification_mode=mode,
        )

    else:
        integrity, result = gates.assess_primary_journal(
            journal,
            [scenario()],
            verification_mode=mode,
            repository_root=tmp_path / "repository",
            checkpoint_store=VerificationCheckpointStore(tmp_path / "checkpoints"),
        )

    assert integrity.accounting_violations == 1

    assert not result.runtime_integrity_passed
    assert not result.restricted_collection_candidate
    assert not result.unrestricted_collection_supported
    assert result.supported_initial_strata == ()
    assert result.supported_recovery_regimes == ()


@pytest.mark.parametrize(
    "error",
    [
        CheckpointError("Injected checkpoint corruption"),
        FingerprintError("Injected fingerprint mismatch"),
        RuntimeError("Injected worker failure"),
        OSError("Injected storage failure"),
        KeyboardInterrupt(),
    ],
)
def test_resumable_errors_never_return_authorization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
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
        resume,
        "verify_population_resumable",
        Mock(side_effect=error),
    )

    with pytest.raises(type(error)):
        gates.assess_primary_journal(
            journal,
            [scenario()],
            verification_mode="resumable",
            repository_root=tmp_path / "repository",
            checkpoint_store=VerificationCheckpointStore(tmp_path / "checkpoints"),
        )


def test_legacy_rejects_multiple_workers() -> None:
    with pytest.raises(
        ValueError,
        match="Legacy verification requires one worker",
    ):
        gates.assess_primary_journal(
            Mock(spec=ExecutionJournal),
            [scenario()],
            workers=2,
        )


def test_resumable_requires_explicit_configuration() -> None:
    with pytest.raises(
        ValueError,
        match="requires repository and checkpoint store",
    ):
        gates.assess_primary_journal(
            Mock(spec=ExecutionJournal),
            [scenario()],
            verification_mode="resumable",
        )


def test_parallel_rejects_checkpoint_options() -> None:
    with pytest.raises(
        ValueError,
        match="Checkpoint options require resumable",
    ):
        gates.assess_primary_journal(
            Mock(spec=ExecutionJournal),
            [scenario()],
            verification_mode="parallel",
            force_reconstruction=True,
        )


def test_legacy_rejects_parallel_callback() -> None:
    with pytest.raises(
        ValueError,
        match="Parallel progress requires parallel",
    ):
        gates.assess_primary_journal(
            Mock(spec=ExecutionJournal),
            [scenario()],
            parallel_progress=Mock(),
        )


def test_parallel_rejects_resume_callback() -> None:
    with pytest.raises(
        ValueError,
        match="Resume progress requires resumable",
    ):
        gates.assess_primary_journal(
            Mock(spec=ExecutionJournal),
            [scenario()],
            verification_mode="parallel",
            resume_progress=Mock(),
        )
