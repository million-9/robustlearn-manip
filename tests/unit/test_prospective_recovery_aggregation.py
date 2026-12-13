"""Regression tests for denominator-preserving study aggregation."""

from pathlib import Path

import pytest

from robustlearn.prospective_recovery import HandoffRegime
from robustlearn.prospective_recovery_aggregation import (
    ExecutionAssessment,
    aggregate,
    aggregate_groups,
    assess_journal,
)
from robustlearn.prospective_recovery_journal import (
    ExecutionJournal,
    JournalStatus,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    EpisodeRecord,
    Outcome,
    Scenario,
)


def scenario(
    identity: str,
    cohort: Cohort = Cohort.CONTROLLED,
    seed: int | None = None,
) -> Scenario:
    return Scenario(
        scenario_id=identity,
        cohort=cohort,
        condition="synthetic",
        environment_seed=140001,
        x_m=0.0001,
        y_m=-0.0002,
        yaw_rad=0.01,
        handoff_regime=(None if cohort is Cohort.INITIAL else HandoffRegime.LOADED_INTERMEDIATE),
        checkpoint_training_seed=seed,
    )


def completed(
    identity: str,
    outcome: Outcome,
    *,
    handoff: bool = False,
    eligible: bool | None = None,
    attempted: bool = False,
) -> ExecutionAssessment:
    return ExecutionAssessment(
        scenario=scenario(identity),
        status=JournalStatus.COMPLETED,
        outcome=outcome,
        has_handoff=handoff,
        screening_eligible=eligible,
        recovery_attempted=attempted,
    )


def test_empty_population_rates_undefined() -> None:
    result = aggregate([])

    assert result.planned_executions == 0
    assert result.completion_rate is None
    assert result.eligibility_given_handoff is None
    assert result.strict_success_given_eligible is None
    assert result.strict_success_given_planned is None


def test_planned_population_not_discarded() -> None:
    rows = [
        ExecutionAssessment(
            scenario("not-started"),
            JournalStatus.PLANNED,
        ),
        ExecutionAssessment(
            scenario("incomplete"),
            JournalStatus.INCOMPLETE,
        ),
        completed("finished", Outcome.NO_HANDOFF),
    ]

    result = aggregate(rows)

    assert result.planned_executions == 3
    assert result.completed == 1
    assert result.not_started == 1
    assert result.incomplete == 1
    assert result.completion_rate == pytest.approx(1 / 3)
    assert result.finalized_without_handoff == 1


def test_eligible_abstention_remains_in_denominator() -> None:
    result = aggregate(
        [
            completed(
                "success",
                Outcome.STRICT_SUCCESS,
                handoff=True,
                eligible=True,
                attempted=True,
            ),
            completed(
                "abstain",
                Outcome.INITIAL_EXPERT_ABSTENTION,
                handoff=True,
                eligible=True,
            ),
        ]
    )

    assert result.eligible_handoffs == 2
    assert result.strict_success_given_eligible == 0.5
    assert result.strict_success_given_attempt == 1.0
    assert result.eligible_without_attempt == 1


def test_exclusion_not_counted_as_recovery_failure() -> None:
    result = aggregate(
        [
            completed(
                "excluded",
                Outcome.SCREENING_EXCLUDED,
                handoff=True,
                eligible=False,
            )
        ]
    )

    assert result.excluded_handoffs == 1
    assert result.exclusion_given_handoff == 1.0
    assert result.strict_success_given_eligible is None
    assert result.eligible_non_successes == 0
    assert result.strict_success_given_planned == 0.0


def test_unassessed_screening_preserved() -> None:
    result = aggregate(
        [
            completed(
                "unknown",
                Outcome.EXECUTION_ERROR,
                handoff=True,
            )
        ]
    )

    assert result.unassessed_handoffs == 1
    assert result.unassessed_given_handoff == 1.0
    assert result.eligible_handoffs == 0
    assert result.excluded_handoffs == 0


def test_generation_rejection_retained() -> None:
    result = aggregate(
        [
            completed(
                "rejected",
                Outcome.GENERATOR_COMMAND_REJECTED,
            )
        ]
    )

    assert result.finalized_without_handoff == 1
    assert result.outcomes == {"generator_command_rejected": 1}


def test_historical_integration_denominators() -> None:
    rows = [
        completed(
            f"timeout-{index}",
            Outcome.TIMEOUT,
            handoff=True,
            eligible=True,
            attempted=True,
        )
        for index in range(2)
    ]

    rows.extend(completed(f"missing-{index}", Outcome.NO_HANDOFF) for index in range(2))

    rows.extend(
        completed(
            f"excluded-{index}",
            Outcome.SCREENING_EXCLUDED,
            handoff=True,
            eligible=False,
        )
        for index in range(2)
    )

    result = aggregate(rows)

    assert result.planned_executions == 6
    assert result.valid_handoffs == 4
    assert result.eligible_handoffs == 2
    assert result.excluded_handoffs == 2
    assert result.handoff_coverage_planned == pytest.approx(4 / 6)
    assert result.eligibility_given_handoff == 0.5
    assert result.strict_success_given_eligible == 0.0
    assert result.strict_success_given_attempt == 0.0


def test_duplicate_identity_rejected() -> None:
    row = completed("duplicate", Outcome.NO_HANDOFF)

    with pytest.raises(ValueError, match="Duplicate"):
        aggregate([row, row])


def test_nonfinal_outcome_rejected() -> None:
    with pytest.raises(ValueError, match="Nonfinal"):
        ExecutionAssessment(
            scenario("unfinished"),
            JournalStatus.INCOMPLETE,
            outcome=Outcome.STRICT_SUCCESS,
        )


def test_completed_without_outcome_rejected() -> None:
    with pytest.raises(ValueError, match="requires outcome"):
        ExecutionAssessment(
            scenario("invalid"),
            JournalStatus.COMPLETED,
        )


def test_success_without_handoff_rejected() -> None:
    with pytest.raises(ValueError, match="strict success"):
        completed("invalid", Outcome.STRICT_SUCCESS)


def test_success_without_attempt_rejected() -> None:
    with pytest.raises(ValueError, match="strict success"):
        completed(
            "invalid",
            Outcome.STRICT_SUCCESS,
            handoff=True,
            eligible=True,
        )


def test_excluded_attempt_rejected() -> None:
    with pytest.raises(ValueError, match="Excluded"):
        completed(
            "invalid",
            Outcome.SCREENING_EXCLUDED,
            handoff=True,
            eligible=False,
            attempted=True,
        )


def test_screening_without_handoff_rejected() -> None:
    with pytest.raises(ValueError, match="without handoff"):
        completed(
            "invalid",
            Outcome.NO_HANDOFF,
            eligible=True,
        )


def test_no_handoff_with_handoff_rejected() -> None:
    with pytest.raises(ValueError, match="contains handoff"):
        completed(
            "invalid",
            Outcome.NO_HANDOFF,
            handoff=True,
        )


def test_unresolved_success_rejected() -> None:
    with pytest.raises(ValueError, match="strict success"):
        ExecutionAssessment(
            scenario("invalid"),
            JournalStatus.COMPLETED,
            outcome=Outcome.STRICT_SUCCESS,
            has_handoff=True,
            screening_eligible=True,
            recovery_attempted=True,
            unresolved_interval=True,
        )


def test_unresolved_interruption_retained() -> None:
    result = aggregate(
        [
            ExecutionAssessment(
                scenario("interrupted"),
                JournalStatus.COMPLETED,
                outcome=Outcome.INTERRUPTED,
                unresolved_interval=True,
            )
        ]
    )

    assert result.unresolved_intervals == 1
    assert result.outcomes == {"interrupted": 1}


def test_matched_checkpoints_not_independent_scenarios() -> None:
    rows = [
        ExecutionAssessment(
            scenario("shared", Cohort.HISTORICAL, seed),
            JournalStatus.PLANNED,
        )
        for seed in (42, 43, 44)
    ]

    result = aggregate(rows)

    assert result.planned_executions == 3
    assert result.distinct_physical_scenarios == 1

    groups = aggregate_groups(rows)

    assert groups["cohort/C"].planned_executions == 3
    assert groups["cohort/C/checkpoint/42"].planned_executions == 1
    assert groups["cohort/C/scenario/shared"].planned_executions == 3


def test_cohort_regimes_not_pooled() -> None:
    rows = [
        ExecutionAssessment(
            scenario("controlled"),
            JournalStatus.PLANNED,
        ),
        ExecutionAssessment(
            scenario("historical", Cohort.HISTORICAL, 42),
            JournalStatus.PLANNED,
        ),
    ]

    groups = aggregate_groups(rows)

    assert groups["cohort/B/regime/loaded_intermediate"].planned_executions == 1

    assert groups["cohort/C/regime/loaded_intermediate"].planned_executions == 1


def test_journal_preserves_incomplete_population(
    tmp_path: Path,
) -> None:
    scenarios = [
        scenario("completed"),
        scenario("incomplete"),
        scenario("planned"),
    ]

    journal = ExecutionJournal(
        tmp_path / "study",
        protocol_sha256="synthetic-protocol",
        supplement_sha256="synthetic-supplement",
        scenarios=scenarios,
    )

    journal.initialize()
    journal.start(scenarios[0])
    journal.start(scenarios[1])

    record = EpisodeRecord(scenarios[0])
    record.finish(Outcome.NO_HANDOFF, "synthetic")

    journal.finalize(record)

    result = aggregate(assess_journal(journal, scenarios))

    assert result.planned_executions == 3
    assert result.completed == 1
    assert result.incomplete == 1
    assert result.not_started == 1
    assert result.outcomes == {"no_handoff": 1}
