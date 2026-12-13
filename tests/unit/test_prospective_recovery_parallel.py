"""Parallel verification orchestration regressions."""

from dataclasses import replace
from pathlib import Path

import pytest

from robustlearn.prospective_recovery_evidence import (
    require_verified_population,
    verify_combined_population,
)
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)
from robustlearn.prospective_recovery_journal import ExecutionJournal
from robustlearn.prospective_recovery_parallel import (
    THREAD_VARIABLES,
    VerificationProgress,
    validate_worker_count,
    validate_worker_environment,
    verify_combined_population_parallel,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Scenario,
)


@pytest.fixture
def population(
    tmp_path: Path,
) -> tuple[ExecutionJournal, tuple[Scenario, ...]]:
    scenarios = tuple(
        Scenario(
            scenario_id=f"parallel-{index}",
            cohort=Cohort.INITIAL,
            condition="near_nominal_translation",
            environment_seed=145000 + index,
            x_m=0.0,
            y_m=0.0,
            yaw_rad=0.0,
        )
        for index in range(3)
    )

    journal = ExecutionJournal(
        tmp_path / "journal",
        protocol_sha256="a" * 64,
        supplement_sha256="b" * 64,
        scenarios=scenarios,
    )

    journal.initialize()

    return journal, scenarios


@pytest.fixture
def bounded_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")


@pytest.mark.parametrize(
    "workers",
    [0, -1, 100000],
)
def test_invalid_worker_count(workers: int) -> None:
    with pytest.raises(ValueError):
        validate_worker_count(workers)


def test_thread_environment_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")

    validate_worker_environment()

    monkeypatch.setenv("OMP_NUM_THREADS", "2")

    with pytest.raises(
        ValueError,
        match="OMP_NUM_THREADS",
    ):
        validate_worker_environment()


@pytest.mark.parametrize("workers", [1, 2])
def test_failed_report_equivalence(
    population: tuple[ExecutionJournal, tuple[Scenario, ...]],
    bounded_threads: None,
    workers: int,
) -> None:
    journal, scenarios = population

    expected = verify_combined_population(
        journal,
        scenarios,
    )

    observed = verify_combined_population_parallel(
        journal,
        scenarios,
        workers=workers,
    )

    assert observed == expected

    assert [report.execution_id for report in observed] == [
        scenario.execution_id for scenario in scenarios
    ]

    assert len(observed) == 3

    assert all(not report.integrity_passed for report in observed)

    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            observed,
            [scenario.execution_id for scenario in scenarios],
        )


def test_progress_preserves_failed_reports(
    population: tuple[ExecutionJournal, tuple[Scenario, ...]],
    bounded_threads: None,
) -> None:
    journal, scenarios = population

    events: list[VerificationProgress] = []

    verify_combined_population_parallel(
        journal,
        scenarios,
        workers=2,
        progress=events.append,
    )

    assert len(events) == 3

    assert [event.completed for event in events] == [1, 2, 3]

    assert {event.execution_id for event in events} == {
        scenario.execution_id for scenario in scenarios
    }

    assert events[-1].fraction == 1.0

    assert events[-1].failed_reports == 3
    assert events[-1].verified_boundaries == 0
    assert events[-1].estimated_remaining_seconds == 0.0


def test_changed_scenario_rejected(
    population: tuple[ExecutionJournal, tuple[Scenario, ...]],
) -> None:
    journal, scenarios = population

    changed = (
        replace(
            scenarios[0],
            environment_seed=999999,
        ),
        *scenarios[1:],
    )

    with pytest.raises(
        ValueError,
        match="scenario definitions differ",
    ):
        verify_combined_population_parallel(
            journal,
            changed,
        )


def test_duplicate_identity_rejected(
    population: tuple[ExecutionJournal, tuple[Scenario, ...]],
) -> None:
    journal, scenarios = population

    duplicated = (
        scenarios[0],
        scenarios[0],
        scenarios[2],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        verify_combined_population_parallel(
            journal,
            duplicated,
        )


def test_partial_population_rejected(
    population: tuple[ExecutionJournal, tuple[Scenario, ...]],
) -> None:
    journal, scenarios = population

    with pytest.raises(
        ValueError,
        match="population size mismatch",
    ):
        verify_combined_population_parallel(
            journal,
            scenarios[:2],
        )


def test_callback_failure_propagates(
    population: tuple[ExecutionJournal, tuple[Scenario, ...]],
) -> None:
    journal, scenarios = population

    def failing_callback(
        progress: VerificationProgress,
    ) -> None:
        raise RuntimeError(f"Progress failure: {progress.execution_id}")

    with pytest.raises(
        RuntimeError,
        match="Progress failure",
    ):
        verify_combined_population_parallel(
            journal,
            scenarios,
            progress=failing_callback,
        )
