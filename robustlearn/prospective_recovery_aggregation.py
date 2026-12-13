"""Denominator-preserving aggregation of prospective recovery records."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from robustlearn.prospective_recovery import safe_rate
from robustlearn.prospective_recovery_journal import (
    ExecutionJournal,
    JournalStatus,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Outcome,
    Scenario,
)


@dataclass(frozen=True)
class ExecutionAssessment:
    scenario: Scenario
    status: JournalStatus
    outcome: Outcome | None = None
    has_handoff: bool = False
    screening_eligible: bool | None = None
    recovery_attempted: bool = False
    unresolved_interval: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.status, JournalStatus):
            raise ValueError("Invalid journal status")

        if self.status is JournalStatus.COMPLETED:
            if not isinstance(self.outcome, Outcome):
                raise ValueError("Completed execution requires outcome")
        elif (
            self.outcome is not None
            or self.has_handoff
            or self.screening_eligible is not None
            or self.recovery_attempted
            or self.unresolved_interval
        ):
            raise ValueError("Nonfinal execution cannot supply final evidence")

        if self.screening_eligible is not None:
            if type(self.screening_eligible) is not bool:
                raise ValueError("Invalid screening assessment")

        if not self.has_handoff and (
            self.screening_eligible is not None or self.recovery_attempted
        ):
            raise ValueError("Recovery evidence without handoff")

        if self.screening_eligible is False and self.recovery_attempted:
            raise ValueError("Excluded execution attempted recovery")

        if self.outcome is Outcome.SCREENING_EXCLUDED:
            if not self.has_handoff or self.screening_eligible is not False:
                raise ValueError("Invalid screening exclusion")

        if self.outcome is Outcome.STRICT_SUCCESS:
            if (
                not self.has_handoff
                or self.screening_eligible is not True
                or not self.recovery_attempted
                or self.unresolved_interval
            ):
                raise ValueError("Invalid strict success evidence")

        if self.outcome is Outcome.NO_HANDOFF and self.has_handoff:
            raise ValueError("No-handoff outcome contains handoff")


def assessment_from_final(
    scenario: Scenario,
    payload: dict[str, Any],
) -> ExecutionAssessment:
    """Extract final evidence without interpreting missing values as success."""

    outcome = Outcome(payload["outcome"])

    accounting = payload["recovery_accounting"]

    recovery_attempted = accounting is not None and accounting["results"] > 0

    unresolved = payload["pending_interval_start_step"] is not None

    if outcome is Outcome.STRICT_SUCCESS:
        if accounting is None:
            raise ValueError("Success without recovery accounting")

        if (
            payload["termination_reason"] != "success"
            or payload["terminated"] is not True
            or payload["truncated"] is not False
            or payload["incorrect_success_classification"]
            or accounting["errors"]
            or accounting["integrity_violations"]
            or accounting["uncaptured_physics_steps"]
            or accounting["accounting_uncertain_attempts"]
            or accounting["uncaptured_attempts"]
            or accounting["captured_steps"] <= 0
            or accounting["attempted_steps"] != accounting["observed_completed_steps"]
            or accounting["observed_completed_steps"] != accounting["captured_steps"]
        ):
            raise ValueError("Invalid stored success accounting")

    return ExecutionAssessment(
        scenario=scenario,
        status=JournalStatus.COMPLETED,
        outcome=outcome,
        has_handoff=payload["handoff"] is not None,
        screening_eligible=payload["screening_eligible"],
        recovery_attempted=recovery_attempted,
        unresolved_interval=unresolved,
    )


@dataclass(frozen=True)
class PopulationMetrics:
    planned_executions: int
    distinct_physical_scenarios: int
    completed: int
    not_started: int
    incomplete: int
    valid_handoffs: int
    finalized_without_handoff: int
    eligible_handoffs: int
    excluded_handoffs: int
    unassessed_handoffs: int
    recovery_attempts: int
    strict_successes: int
    eligible_non_successes: int
    eligible_without_attempt: int
    unresolved_intervals: int
    outcomes: dict[str, int]
    completion_rate: float | None
    handoff_coverage_planned: float | None
    handoff_coverage_finalized: float | None
    eligibility_given_handoff: float | None
    exclusion_given_handoff: float | None
    unassessed_given_handoff: float | None
    strict_success_given_eligible: float | None
    strict_success_given_attempt: float | None
    strict_success_given_planned: float | None


def aggregate(
    assessments: Sequence[ExecutionAssessment],
) -> PopulationMetrics:
    """Preserve planned identities, unknown outcomes and exclusions."""

    identities = [item.scenario.execution_id for item in assessments]

    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate execution assessment")

    planned = len(assessments)

    completed_rows = [item for item in assessments if item.status is JournalStatus.COMPLETED]

    completed = len(completed_rows)

    not_started = sum(item.status is JournalStatus.PLANNED for item in assessments)

    incomplete = sum(item.status is JournalStatus.INCOMPLETE for item in assessments)

    handoffs = [item for item in completed_rows if item.has_handoff]

    eligible = [item for item in handoffs if item.screening_eligible is True]

    excluded = sum(item.screening_eligible is False for item in handoffs)

    unassessed = sum(item.screening_eligible is None for item in handoffs)

    attempts = sum(item.recovery_attempted for item in completed_rows)

    successes = sum(item.outcome is Outcome.STRICT_SUCCESS for item in completed_rows)

    eligible_successes = sum(item.outcome is Outcome.STRICT_SUCCESS for item in eligible)

    if successes != eligible_successes:
        raise ValueError("Success and eligibility counts disagree")

    outcomes = Counter(item.outcome.value for item in completed_rows if item.outcome is not None)

    if (
        completed + not_started + incomplete != planned
        or len(eligible) + excluded + unassessed != len(handoffs)
        or sum(outcomes.values()) != completed
    ):
        raise RuntimeError("Population accounting mismatch")

    return PopulationMetrics(
        planned_executions=planned,
        distinct_physical_scenarios=len({item.scenario.scenario_id for item in assessments}),
        completed=completed,
        not_started=not_started,
        incomplete=incomplete,
        valid_handoffs=len(handoffs),
        finalized_without_handoff=completed - len(handoffs),
        eligible_handoffs=len(eligible),
        excluded_handoffs=excluded,
        unassessed_handoffs=unassessed,
        recovery_attempts=attempts,
        strict_successes=successes,
        eligible_non_successes=len(eligible) - eligible_successes,
        eligible_without_attempt=sum(not item.recovery_attempted for item in eligible),
        unresolved_intervals=sum(item.unresolved_interval for item in completed_rows),
        outcomes=dict(sorted(outcomes.items())),
        completion_rate=safe_rate(completed, planned),
        handoff_coverage_planned=safe_rate(len(handoffs), planned),
        handoff_coverage_finalized=safe_rate(len(handoffs), completed),
        eligibility_given_handoff=safe_rate(len(eligible), len(handoffs)),
        exclusion_given_handoff=safe_rate(excluded, len(handoffs)),
        unassessed_given_handoff=safe_rate(unassessed, len(handoffs)),
        strict_success_given_eligible=safe_rate(
            eligible_successes,
            len(eligible),
        ),
        strict_success_given_attempt=safe_rate(successes, attempts),
        strict_success_given_planned=safe_rate(successes, planned),
    )


def aggregate_groups(
    assessments: Sequence[ExecutionAssessment],
) -> dict[str, PopulationMetrics]:
    """Keep A, B and C separate and retain matched checkpoint identities."""

    groups: dict[str, list[ExecutionAssessment]] = {
        "overall": list(assessments),
    }

    for item in assessments:
        scenario = item.scenario
        cohort = scenario.cohort.value

        keys = [
            f"cohort/{cohort}",
            f"cohort/{cohort}/condition/{scenario.condition}",
        ]

        if scenario.handoff_regime is not None:
            keys.append(f"cohort/{cohort}/regime/{scenario.handoff_regime.value}")

        if scenario.cohort is Cohort.HISTORICAL:
            seed = scenario.checkpoint_training_seed

            keys.append(f"cohort/C/checkpoint/{seed}")
            keys.append(f"cohort/C/scenario/{scenario.scenario_id}")

            if scenario.handoff_regime is not None:
                keys.append(f"cohort/C/regime/{scenario.handoff_regime.value}/checkpoint/{seed}")

        for key in keys:
            groups.setdefault(key, []).append(item)

    return {key: aggregate(rows) for key, rows in sorted(groups.items())}


def assess_journal(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
) -> tuple[ExecutionAssessment, ...]:
    """Use the verified planned population, never discovered result files."""

    population = journal.reconcile()

    assessments = []

    for scenario in scenarios:
        status = journal.status(scenario.execution_id)

        if status.status is JournalStatus.COMPLETED:
            assessment = assessment_from_final(
                scenario,
                journal.read_final(scenario.execution_id),
            )
        else:
            assessment = ExecutionAssessment(
                scenario=scenario,
                status=status.status,
            )

        assessments.append(assessment)

    result = tuple(assessments)
    metrics = aggregate(result)

    if (
        metrics.planned_executions != population.planned_total
        or metrics.completed != population.completed
        or metrics.incomplete != population.incomplete
        or metrics.not_started != population.not_started
        or metrics.outcomes != population.outcomes
    ):
        raise ValueError("Journal and assessment populations disagree")

    return result
