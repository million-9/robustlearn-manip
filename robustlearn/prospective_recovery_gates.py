"""Frozen collection-readiness gates for prospective recovery validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from robustlearn.prospective_recovery import HandoffRegime
from robustlearn.prospective_recovery_aggregation import (
    ExecutionAssessment,
    PopulationMetrics,
    aggregate_groups,
    assess_journal,
)
from robustlearn.prospective_recovery_journal import (
    ExecutionJournal,
    JournalStatus,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Outcome,
    Scenario,
)

MINIMUM_INITIAL_TRIALS = 10
MINIMUM_ELIGIBLE_ATTEMPTS = 20

SUCCESS_RATE_NUMERATOR = 9
SUCCESS_RATE_DENOMINATOR = 10

INITIAL_CONDITIONS = (
    "near_nominal_translation",
    "moderate_translation",
    "challenging_translation",
    "rotation",
    "moderate_combined",
    "challenging_combined",
)


class GateStatus(StrEnum):
    SUPPORTED = "supported"
    INSUFFICIENT = "insufficiently_validated"
    RATE_FAILED = "success_rate_failed"
    INTEGRITY_BLOCKED = "integrity_blocked"
    INCOMPLETE = "incomplete_population"


@dataclass(frozen=True)
class IntegrityAssessment:
    runtime_accounting_errors: int = 0
    uncaptured_physics_steps: int = 0
    accounting_uncertain_attempts: int = 0
    uncaptured_attempts: int = 0
    expert_query_mutations: int = 0
    generator_mutations: int = 0
    invalid_accepted_training_labels: int = 0
    incorrect_success_classifications: int = 0
    unresolved_intervals: int = 0
    integrity_failure_executions: int = 0
    execution_error_executions: int = 0
    interrupted_executions: int = 0
    accounting_violations: int = 0
    nonfinal_executions: int = 0

    @property
    def passed(self) -> bool:
        return all(value == 0 for value in vars(self).values())


def nonnegative_count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Invalid integrity counter")

    return value


def inspect_integrity(
    payloads: Sequence[dict[str, Any]],
    *,
    nonfinal_executions: int = 0,
) -> IntegrityAssessment:
    """Count recorded integrity defects without dropping failures."""

    counters = {name: 0 for name in IntegrityAssessment.__dataclass_fields__}

    counters["nonfinal_executions"] = nonnegative_count(nonfinal_executions)

    for payload in payloads:
        outcome = Outcome(payload["outcome"])

        counters["integrity_failure_executions"] += int(outcome is Outcome.INTEGRITY_FAILURE)

        counters["execution_error_executions"] += int(outcome is Outcome.EXECUTION_ERROR)

        counters["interrupted_executions"] += int(outcome is Outcome.INTERRUPTED)

        counters["unresolved_intervals"] += int(payload["pending_interval_start_step"] is not None)

        counters["incorrect_success_classifications"] += int(
            payload["incorrect_success_classification"]
        )

        counters["generator_mutations"] += nonnegative_count(payload["generator_mutations"])

        for query in payload["expert_queries"]:
            counters["expert_query_mutations"] += int(query["nonmutating"] is not True)

            counters["invalid_accepted_training_labels"] += int(
                query["accepted_for_training"] is not False
            )

        for accounting in (
            payload["generation_accounting"],
            payload["recovery_accounting"],
        ):
            if accounting is None:
                continue

            counters["runtime_accounting_errors"] += len(accounting["errors"])

            counters["accounting_violations"] += len(accounting["integrity_violations"])

            for field in (
                "uncaptured_physics_steps",
                "accounting_uncertain_attempts",
                "uncaptured_attempts",
            ):
                counters[field] += nonnegative_count(accounting[field])

            attempted = nonnegative_count(accounting["attempted_steps"])

            observed = nonnegative_count(accounting["observed_completed_steps"])

            captured = nonnegative_count(accounting["captured_steps"])

            if attempted != observed or observed != captured:
                counters["accounting_violations"] += 1

    return IntegrityAssessment(**counters)


@dataclass(frozen=True)
class GateAssessment:
    domain: str
    cohort: Cohort
    status: GateStatus
    planned_executions: int
    completed_executions: int
    sample_count: int
    minimum_sample_count: int
    success_numerator: int
    success_denominator: int
    success_rate: float | None
    reasons: tuple[str, ...]


def evaluate_group(
    domain: str,
    cohort: Cohort,
    metrics: PopulationMetrics,
    *,
    integrity_passed: bool,
) -> GateAssessment:
    """Evaluate one A stratum or B regime without pooling cohorts."""

    if cohort is Cohort.INITIAL:
        minimum = MINIMUM_INITIAL_TRIALS
        samples = metrics.completed
        denominator = metrics.planned_executions

    elif cohort is Cohort.CONTROLLED:
        minimum = MINIMUM_ELIGIBLE_ATTEMPTS

        samples = metrics.eligible_handoffs - metrics.eligible_without_attempt

        denominator = metrics.eligible_handoffs

    else:
        raise ValueError("Historical policies cannot establish collection support")

    successes = metrics.strict_successes

    if not 0 <= successes <= denominator:
        raise ValueError("Invalid success accounting")

    if samples < 0:
        raise ValueError("Invalid eligible attempt accounting")

    rate = successes / denominator if denominator else None

    reasons = []

    complete = (
        metrics.completed == metrics.planned_executions
        and metrics.incomplete == 0
        and metrics.not_started == 0
    )

    enough_samples = samples >= minimum

    # Integer comparison avoids floating-point threshold ambiguity.
    enough_successes = (
        denominator > 0
        and successes * SUCCESS_RATE_DENOMINATOR >= denominator * SUCCESS_RATE_NUMERATOR
    )

    if not integrity_passed:
        reasons.append("runtime_integrity_gate_failed")

    if not complete:
        reasons.append("population_not_complete")

    if not enough_samples:
        reasons.append("minimum_sample_count_not_met")

    if not enough_successes:
        reasons.append("minimum_success_rate_not_met")

    if not complete:
        status = GateStatus.INCOMPLETE
    elif not integrity_passed:
        status = GateStatus.INTEGRITY_BLOCKED
    elif not enough_samples:
        status = GateStatus.INSUFFICIENT
    elif not enough_successes:
        status = GateStatus.RATE_FAILED
    else:
        status = GateStatus.SUPPORTED

    return GateAssessment(
        domain=domain,
        cohort=cohort,
        status=status,
        planned_executions=metrics.planned_executions,
        completed_executions=metrics.completed,
        sample_count=samples,
        minimum_sample_count=minimum,
        success_numerator=successes,
        success_denominator=denominator,
        success_rate=rate,
        reasons=tuple(reasons),
    )


def validate_primary_population(
    assessments: Sequence[ExecutionAssessment],
) -> None:
    """Require the frozen primary population shape before readiness decisions."""

    groups = aggregate_groups(assessments)

    expected_counts = {
        "overall": 220,
        "cohort/A": 60,
        "cohort/B": 100,
        "cohort/C": 60,
    }

    for key, expected in expected_counts.items():
        if key not in groups or groups[key].planned_executions != expected:
            raise ValueError(f"Unexpected primary population: {key}")

    for condition in INITIAL_CONDITIONS:
        key = f"cohort/A/condition/{condition}"

        if key not in groups or groups[key].planned_executions != 10:
            raise ValueError(f"Unexpected initial stratum: {key}")

    for regime in HandoffRegime:
        key = f"cohort/B/regime/{regime.value}"

        if key not in groups or groups[key].planned_executions != 20:
            raise ValueError(f"Unexpected controlled regime: {key}")

    if groups["overall"].distinct_physical_scenarios != 180:
        raise ValueError("Unexpected primary scenario identity count")

    if any(item.scenario.reserved_confirmatory for item in assessments):
        raise ValueError("Reserved scenario in primary population")


@dataclass(frozen=True)
class ReadinessAssessment:
    complete_primary_population: bool
    runtime_integrity_passed: bool
    supported_initial_strata: tuple[str, ...]
    supported_recovery_regimes: tuple[str, ...]
    unrestricted_collection_supported: bool
    restricted_collection_candidate: bool
    actual_v2_learner_validation_pending: bool
    historical_policy_diagnostic_only: bool
    gates: tuple[GateAssessment, ...]


def evaluate_readiness(
    assessments: Sequence[ExecutionAssessment],
    integrity: IntegrityAssessment,
) -> ReadinessAssessment:
    """Report support only within the evaluated A and B domains."""

    validate_primary_population(assessments)

    groups = aggregate_groups(assessments)

    complete = groups["overall"].completed == 220

    gates = []

    for condition in INITIAL_CONDITIONS:
        gates.append(
            evaluate_group(
                condition,
                Cohort.INITIAL,
                groups[f"cohort/A/condition/{condition}"],
                integrity_passed=integrity.passed,
            )
        )

    for regime in HandoffRegime:
        gates.append(
            evaluate_group(
                regime.value,
                Cohort.CONTROLLED,
                groups[f"cohort/B/regime/{regime.value}"],
                integrity_passed=integrity.passed,
            )
        )

    initial_support = tuple(
        gate.domain
        for gate in gates
        if gate.cohort is Cohort.INITIAL and gate.status is GateStatus.SUPPORTED
    )

    recovery_support = tuple(
        gate.domain
        for gate in gates
        if gate.cohort is Cohort.CONTROLLED and gate.status is GateStatus.SUPPORTED
    )

    return ReadinessAssessment(
        complete_primary_population=complete,
        runtime_integrity_passed=integrity.passed,
        supported_initial_strata=initial_support,
        supported_recovery_regimes=recovery_support,
        unrestricted_collection_supported=False,
        restricted_collection_candidate=(complete and integrity.passed and bool(initial_support)),
        actual_v2_learner_validation_pending=True,
        historical_policy_diagnostic_only=True,
        gates=tuple(gates),
    )


def _assess_recorded_primary_journal(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
) -> tuple[IntegrityAssessment, ReadinessAssessment]:
    """Evaluate gates using the verified primary journal population."""

    assessments = assess_journal(journal, scenarios)

    payloads = [
        journal.read_final(item.scenario.execution_id)
        for item in assessments
        if item.status is JournalStatus.COMPLETED
    ]

    nonfinal = sum(item.status is not JournalStatus.COMPLETED for item in assessments)

    integrity = inspect_integrity(
        payloads,
        nonfinal_executions=nonfinal,
    )

    readiness = evaluate_readiness(
        assessments,
        integrity,
    )

    return integrity, readiness


if TYPE_CHECKING:
    from robustlearn.prospective_recovery_checkpoint import (
        VerificationCheckpointStore,
    )
    from robustlearn.prospective_recovery_parallel import (
        ProgressCallback,
    )
    from robustlearn.prospective_recovery_resume import (
        ResumeCallback,
    )


def assess_primary_journal(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
    *,
    verification_mode: Literal["legacy", "parallel", "resumable"] = "legacy",
    workers: int = 1,
    repository_root: Path | None = None,
    checkpoint_store: VerificationCheckpointStore | None = None,
    force_reconstruction: bool = False,
    parallel_progress: ProgressCallback | None = None,
    resume_progress: ResumeCallback | None = None,
) -> tuple[IntegrityAssessment, ReadinessAssessment]:
    """Require independent evidence before establishing collection support.

    Incomplete or already invalid populations remain blocked without
    unnecessary reconstruction of their physical evidence.

    Independent evidence failures contribute to accounting violations,
    which must block the existing frozen readiness gates.

    Legacy verification remains the default. Parallel and resumable
    verification require explicit opt-in. Unexpected verification
    errors propagate without returning a readiness authorization.

    Resumable verification requires a trusted, quiescent journal,
    repository and runtime throughout the readiness assessment.
    """
    from dataclasses import replace

    from robustlearn.prospective_recovery_aggregation import assess_journal
    from robustlearn.prospective_recovery_evidence import (
        require_verified_population,
        verify_combined_population,
    )
    from robustlearn.prospective_recovery_integrity import EvidenceIntegrityError
    from robustlearn.prospective_recovery_parallel import (
        validate_worker_count,
        verify_combined_population_parallel,
    )
    from robustlearn.prospective_recovery_resume import (
        verify_population_resumable,
    )

    if verification_mode not in ("legacy", "parallel", "resumable"):
        raise ValueError("Unknown verification mode")

    validate_worker_count(workers)

    if verification_mode == "legacy" and workers != 1:
        raise ValueError("Legacy verification requires one worker")

    if verification_mode == "resumable":
        if repository_root is None or checkpoint_store is None:
            raise ValueError("Resumable verification requires repository and checkpoint store")

    elif repository_root is not None or checkpoint_store is not None or force_reconstruction:
        raise ValueError("Checkpoint options require resumable verification")

    if parallel_progress is not None and verification_mode != "parallel":
        raise ValueError("Parallel progress requires parallel verification")

    if resume_progress is not None and verification_mode != "resumable":
        raise ValueError("Resume progress requires resumable verification")

    integrity, readiness = _assess_recorded_primary_journal(
        journal,
        scenarios,
    )

    if not readiness.complete_primary_population or not readiness.runtime_integrity_passed:
        return integrity, readiness

    if verification_mode == "legacy":
        reports = verify_combined_population(
            journal,
            scenarios,
        )

    elif verification_mode == "parallel":
        reports = verify_combined_population_parallel(
            journal,
            scenarios,
            workers=workers,
            progress=parallel_progress,
        )

    else:
        if repository_root is None or checkpoint_store is None:
            raise ValueError("Missing resumable verification configuration")

        verification = verify_population_resumable(
            journal,
            scenarios,
            repository_root=repository_root,
            checkpoint_store=checkpoint_store,
            workers=workers,
            force_reconstruction=force_reconstruction,
            progress=resume_progress,
        )

        reports = verification.reports

    try:
        require_verified_population(
            reports,
            [scenario.execution_id for scenario in scenarios],
        )
    except EvidenceIntegrityError as error:
        failures = sum(
            not report.integrity_passed
            or not report.structural_passed
            or not report.physical_passed
            or bool(report.issues)
            for report in reports
        )

        integrity = replace(
            integrity,
            accounting_violations=(integrity.accounting_violations + max(1, failures)),
        )

        assessments = assess_journal(
            journal,
            scenarios,
        )

        readiness = evaluate_readiness(
            assessments,
            integrity,
        )

        if (
            readiness.runtime_integrity_passed
            or readiness.unrestricted_collection_supported
            or readiness.restricted_collection_candidate
            or readiness.supported_initial_strata
            or readiness.supported_recovery_regimes
        ):
            raise RuntimeError("Independent evidence failure did not block readiness") from error

    return integrity, readiness
