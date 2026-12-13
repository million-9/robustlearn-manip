"""Regression tests for frozen prospective collection-readiness gates."""

from dataclasses import asdict
from typing import Any

import pytest

from robustlearn.prospective_recovery import HandoffRegime
from robustlearn.prospective_recovery_aggregation import (
    ExecutionAssessment,
    aggregate,
)
from robustlearn.prospective_recovery_gates import (
    GateStatus,
    IntegrityAssessment,
    evaluate_group,
    evaluate_readiness,
    inspect_integrity,
)
from robustlearn.prospective_recovery_journal import JournalStatus
from robustlearn.prospective_recovery_runner import (
    Cohort,
    EpisodeRecord,
    Outcome,
    Scenario,
)


def scenario(
    identity: str,
    cohort: Cohort = Cohort.CONTROLLED,
) -> Scenario:
    return Scenario(
        scenario_id=identity,
        cohort=cohort,
        condition="moderate_translation",
        environment_seed=140001,
        x_m=0.0001,
        y_m=-0.0002,
        yaw_rad=0.0,
        handoff_regime=(None if cohort is Cohort.INITIAL else HandoffRegime.LOADED_INTERMEDIATE),
        checkpoint_training_seed=(42 if cohort is Cohort.HISTORICAL else None),
    )


def population(
    *,
    cohort: Cohort,
    planned: int,
    eligible: int,
    attempts: int,
    successes: int,
) -> list[ExecutionAssessment]:
    rows = []

    for index in range(planned):
        current = scenario(
            f"regression-{index:03d}",
            cohort,
        )

        if index < successes:
            outcome = Outcome.STRICT_SUCCESS
        elif index < attempts:
            outcome = Outcome.TIMEOUT
        elif index < eligible:
            outcome = Outcome.INITIAL_EXPERT_ABSTENTION
        else:
            outcome = Outcome.NO_HANDOFF

        rows.append(
            ExecutionAssessment(
                scenario=current,
                status=JournalStatus.COMPLETED,
                outcome=outcome,
                has_handoff=index < eligible,
                screening_eligible=(True if index < eligible else None),
                recovery_attempted=index < attempts,
            )
        )

    return rows


@pytest.mark.parametrize(
    ("successes", "expected"),
    [
        (10, GateStatus.SUPPORTED),
        (9, GateStatus.SUPPORTED),
        (8, GateStatus.RATE_FAILED),
        (0, GateStatus.RATE_FAILED),
    ],
)
def test_initial_success_threshold(
    successes: int,
    expected: GateStatus,
) -> None:
    metrics = aggregate(
        population(
            cohort=Cohort.INITIAL,
            planned=10,
            eligible=10,
            attempts=10,
            successes=successes,
        )
    )

    gate = evaluate_group(
        "moderate_translation",
        Cohort.INITIAL,
        metrics,
        integrity_passed=True,
    )

    assert gate.status is expected
    assert gate.success_denominator == 10


@pytest.mark.parametrize(
    ("eligible", "attempts", "successes", "expected"),
    [
        (20, 20, 20, GateStatus.SUPPORTED),
        (20, 20, 18, GateStatus.SUPPORTED),
        (20, 20, 17, GateStatus.RATE_FAILED),
        (19, 19, 19, GateStatus.INSUFFICIENT),
        (20, 19, 19, GateStatus.INSUFFICIENT),
        (20, 19, 18, GateStatus.INSUFFICIENT),
        (0, 0, 0, GateStatus.INSUFFICIENT),
    ],
)
def test_controlled_sample_and_rate_gates(
    eligible: int,
    attempts: int,
    successes: int,
    expected: GateStatus,
) -> None:
    metrics = aggregate(
        population(
            cohort=Cohort.CONTROLLED,
            planned=20,
            eligible=eligible,
            attempts=attempts,
            successes=successes,
        )
    )

    gate = evaluate_group(
        "loaded_intermediate",
        Cohort.CONTROLLED,
        metrics,
        integrity_passed=True,
    )

    assert gate.status is expected
    assert gate.sample_count == attempts
    assert gate.success_denominator == eligible
    assert gate.success_numerator == successes


def test_incomplete_population_cannot_pass() -> None:
    rows = population(
        cohort=Cohort.CONTROLLED,
        planned=20,
        eligible=20,
        attempts=20,
        successes=20,
    )

    rows[-1] = ExecutionAssessment(
        scenario=rows[-1].scenario,
        status=JournalStatus.INCOMPLETE,
    )

    gate = evaluate_group(
        "loaded_intermediate",
        Cohort.CONTROLLED,
        aggregate(rows),
        integrity_passed=True,
    )

    assert gate.status is GateStatus.INCOMPLETE


def test_integrity_violation_blocks_perfect_success() -> None:
    metrics = aggregate(
        population(
            cohort=Cohort.CONTROLLED,
            planned=20,
            eligible=20,
            attempts=20,
            successes=20,
        )
    )

    gate = evaluate_group(
        "loaded_intermediate",
        Cohort.CONTROLLED,
        metrics,
        integrity_passed=False,
    )

    assert gate.status is GateStatus.INTEGRITY_BLOCKED


def test_historical_cohort_cannot_supply_support() -> None:
    metrics = aggregate(
        population(
            cohort=Cohort.HISTORICAL,
            planned=20,
            eligible=20,
            attempts=20,
            successes=20,
        )
    )

    with pytest.raises(ValueError, match="Historical"):
        evaluate_group(
            "historical",
            Cohort.HISTORICAL,
            metrics,
            integrity_passed=True,
        )


def test_regression_population_cannot_claim_readiness() -> None:
    with pytest.raises(ValueError, match="primary population"):
        evaluate_readiness(
            population(
                cohort=Cohort.INITIAL,
                planned=10,
                eligible=10,
                attempts=10,
                successes=10,
            ),
            IntegrityAssessment(),
        )


def payload() -> dict[str, Any]:
    record = EpisodeRecord(scenario("integrity-regression"))

    record.finish(
        Outcome.NO_HANDOFF,
        "synthetic generation failure",
    )

    return asdict(record)


def test_clean_generation_failure_not_integrity_failure() -> None:
    assert inspect_integrity([payload()]).passed


@pytest.mark.parametrize(
    "outcome",
    [
        Outcome.EXECUTION_ERROR,
        Outcome.INTEGRITY_FAILURE,
        Outcome.INTERRUPTED,
    ],
)
def test_integrity_outcomes_block_readiness(
    outcome: Outcome,
) -> None:
    data = payload()
    data["outcome"] = outcome.value

    assert not inspect_integrity([data]).passed


def test_unresolved_interval_blocks_readiness() -> None:
    data = payload()
    data["pending_interval_start_step"] = 80

    result = inspect_integrity([data])

    assert result.unresolved_intervals == 1
    assert not result.passed


def test_incorrect_success_classification_blocks() -> None:
    data = payload()
    data["incorrect_success_classification"] = True

    result = inspect_integrity([data])

    assert result.incorrect_success_classifications == 1
    assert not result.passed


def test_expert_mutation_blocks_readiness() -> None:
    data = payload()

    data["expert_queries"] = [
        {
            "nonmutating": False,
            "accepted_for_training": False,
        }
    ]

    result = inspect_integrity([data])

    assert result.expert_query_mutations == 1
    assert not result.passed


def test_unapproved_training_label_blocks_readiness() -> None:
    data = payload()

    data["expert_queries"] = [
        {
            "nonmutating": True,
            "accepted_for_training": True,
        }
    ]

    result = inspect_integrity([data])

    assert result.invalid_accepted_training_labels == 1
    assert not result.passed


def test_generator_mutation_blocks_readiness() -> None:
    data = payload()
    data["generator_mutations"] = 1

    result = inspect_integrity([data])

    assert result.generator_mutations == 1
    assert not result.passed


@pytest.mark.parametrize(
    "field",
    [
        "uncaptured_physics_steps",
        "accounting_uncertain_attempts",
        "uncaptured_attempts",
    ],
)
def test_accounting_defects_block_readiness(
    field: str,
) -> None:
    data = payload()
    data["generation_accounting"][field] = 1

    result = inspect_integrity([data])

    assert getattr(result, field) == 1
    assert not result.passed


def test_inconsistent_accounting_blocks_readiness() -> None:
    data = payload()

    data["generation_accounting"]["attempted_steps"] = 80
    data["generation_accounting"]["observed_completed_steps"] = 80
    data["generation_accounting"]["captured_steps"] = 79

    result = inspect_integrity([data])

    assert result.accounting_violations == 1
    assert not result.passed


def test_nonfinal_execution_blocks_readiness() -> None:
    result = inspect_integrity(
        [],
        nonfinal_executions=1,
    )

    assert not result.passed


def test_negative_integrity_counter_rejected() -> None:
    data = payload()
    data["generator_mutations"] = -1

    with pytest.raises(ValueError, match="Invalid integrity"):
        inspect_integrity([data])


def test_insufficient_initial_trials_cannot_pass() -> None:
    metrics = aggregate(
        population(
            cohort=Cohort.INITIAL,
            planned=9,
            eligible=9,
            attempts=9,
            successes=9,
        )
    )

    gate = evaluate_group(
        "moderate_translation",
        Cohort.INITIAL,
        metrics,
        integrity_passed=True,
    )

    assert gate.status is GateStatus.INSUFFICIENT


def test_integrity_reasons_preserved_together() -> None:
    metrics = aggregate(
        population(
            cohort=Cohort.CONTROLLED,
            planned=20,
            eligible=19,
            attempts=19,
            successes=19,
        )
    )

    gate = evaluate_group(
        "loaded_intermediate",
        Cohort.CONTROLLED,
        metrics,
        integrity_passed=False,
    )

    assert gate.status is GateStatus.INTEGRITY_BLOCKED
    assert "minimum_sample_count_not_met" in gate.reasons
    assert "runtime_integrity_gate_failed" in gate.reasons


def test_screening_exclusion_is_not_runtime_error() -> None:
    data = payload()
    data["outcome"] = Outcome.SCREENING_EXCLUDED.value

    assert inspect_integrity([data]).passed


def test_runtime_accounting_error_is_retained() -> None:
    data = payload()
    data["generation_accounting"]["errors"] = ["synthetic"]

    result = inspect_integrity([data])

    assert result.runtime_accounting_errors == 1
    assert not result.passed
