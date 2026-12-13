"""Regression tests for durable prospective experiment records."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from robustlearn.prospective_recovery_journal import (
    ExecutionJournal,
    JournalStatus,
    validate_identity,
    write_json_atomic,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    EpisodeRecord,
    Outcome,
    Scenario,
)


def scenario(identity: str = "regression-01") -> Scenario:
    return Scenario(
        scenario_id=identity,
        cohort=Cohort.INITIAL,
        condition="synthetic",
        environment_seed=140001,
        x_m=0.0001,
        y_m=-0.0002,
        yaw_rad=0.01,
    )


def journal(tmp_path: Path) -> ExecutionJournal:
    result = ExecutionJournal(
        tmp_path / "study",
        protocol_sha256="synthetic-protocol",
        supplement_sha256="synthetic-supplement",
        scenarios=[
            scenario("regression-01"),
            scenario("regression-02"),
            scenario("regression-03"),
        ],
    )

    result.initialize()

    return result


@pytest.mark.parametrize(
    "identity",
    ["", "../escape", "/absolute", "a/b", ".", "..", "a b"],
)
def test_invalid_identity(identity: str) -> None:
    with pytest.raises(ValueError):
        validate_identity(identity)


def test_atomic_record_creation(tmp_path: Path) -> None:
    path = tmp_path / "record.json"

    write_json_atomic(path, {"value": 1})

    assert json.loads(path.read_text()) == {"value": 1}


def test_immutable_record_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "record.json"

    write_json_atomic(path, {"value": 1})

    with pytest.raises(FileExistsError):
        write_json_atomic(path, {"value": 2})

    assert json.loads(path.read_text()) == {"value": 1}


def test_atomic_progress_replacement(tmp_path: Path) -> None:
    path = tmp_path / "record.json"

    write_json_atomic(path, {"step": 80})

    write_json_atomic(
        path,
        {"step": 160},
        replace=True,
    )

    assert json.loads(path.read_text()) == {"step": 160}


def test_nonfinite_data_preserves_old_record(tmp_path: Path) -> None:
    path = tmp_path / "record.json"

    write_json_atomic(path, {"value": 1.0})

    with pytest.raises(ValueError):
        write_json_atomic(
            path,
            {"value": float("nan")},
            replace=True,
        )

    assert json.loads(path.read_text()) == {"value": 1.0}


def test_failed_publication_preserves_old_record(
    tmp_path: Path,
) -> None:
    path = tmp_path / "record.json"

    write_json_atomic(path, {"step": 80})

    with patch(
        "robustlearn.prospective_recovery_journal.os.replace",
        side_effect=OSError("simulated publication failure"),
    ):
        with pytest.raises(OSError):
            write_json_atomic(
                path,
                {"step": 160},
                replace=True,
            )

    assert json.loads(path.read_text()) == {"step": 80}

    assert list(tmp_path.iterdir()) == [path]


def test_empty_population_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Empty"):
        ExecutionJournal(
            tmp_path / "study",
            protocol_sha256="p",
            supplement_sha256="s",
            scenarios=[],
        )


def test_duplicate_identity_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        ExecutionJournal(
            tmp_path / "study",
            protocol_sha256="p",
            supplement_sha256="s",
            scenarios=[scenario(), scenario()],
        )


def test_reserved_population_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Reserved"):
        ExecutionJournal(
            tmp_path / "study",
            protocol_sha256="p",
            supplement_sha256="s",
            scenarios=[
                replace(
                    scenario(),
                    reserved_confirmatory=True,
                )
            ],
        )


def test_initial_population(tmp_path: Path) -> None:
    study = journal(tmp_path)

    status = study.reconcile()

    assert status.planned_total == 3
    assert status.not_started == 3
    assert status.incomplete == 0
    assert status.completed == 0
    assert status.outcomes == {}


def test_existing_journal_not_reinitialized(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    with pytest.raises(FileExistsError):
        study.initialize()


def test_started_execution_is_incomplete(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    study.start(scenario())

    status = study.status("regression-01")

    assert status.status is JournalStatus.INCOMPLETE
    assert not status.has_progress
    assert status.outcome is None


def test_duplicate_start_rejected(tmp_path: Path) -> None:
    study = journal(tmp_path)

    study.start(scenario())

    with pytest.raises(FileExistsError):
        study.start(scenario())


def test_unplanned_execution_rejected(tmp_path: Path) -> None:
    study = journal(tmp_path)

    with pytest.raises(ValueError, match="absent"):
        study.start(scenario("not-planned"))


def test_changed_scenario_rejected(tmp_path: Path) -> None:
    study = journal(tmp_path)

    with pytest.raises(ValueError, match="scenario mismatch"):
        study.start(
            replace(
                scenario(),
                environment_seed=999,
            )
        )


def test_progress_without_start_rejected(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    with pytest.raises(ValueError, match="start record"):
        study.checkpoint(EpisodeRecord(scenario()))


def test_progress_is_preserved(tmp_path: Path) -> None:
    study = journal(tmp_path)

    study.start(scenario())

    record = EpisodeRecord(scenario())

    record.generator_nonmutation_checks = 1
    study.checkpoint(record)

    record.generator_nonmutation_checks = 2
    study.checkpoint(record)

    path = study.executions_root / "regression-01" / "progress.json"

    payload = json.loads(path.read_text())["payload"]

    assert payload["generator_nonmutation_checks"] == 2

    status = study.status("regression-01")

    assert status.status is JournalStatus.INCOMPLETE
    assert status.has_progress


def test_final_requires_outcome(tmp_path: Path) -> None:
    study = journal(tmp_path)

    study.start(scenario())

    with pytest.raises(ValueError, match="without an outcome"):
        study.finalize(EpisodeRecord(scenario()))


@pytest.mark.parametrize(
    "outcome",
    [
        Outcome.STRICT_SUCCESS,
        Outcome.SCREENING_EXCLUDED,
        Outcome.INITIAL_EXPERT_ABSTENTION,
        Outcome.PHYSICAL_TERMINATION_FAILURE,
        Outcome.TIMEOUT,
        Outcome.EXECUTION_ERROR,
        Outcome.INTERRUPTED,
    ],
)
def test_all_final_outcomes_retained(
    tmp_path: Path,
    outcome: Outcome,
) -> None:
    study = journal(tmp_path)

    study.start(scenario())

    record = EpisodeRecord(scenario())
    record.finish(outcome, "synthetic outcome")

    study.finalize(record)

    status = study.status("regression-01")

    assert status.status is JournalStatus.COMPLETED
    assert status.outcome == outcome.value

    assert study.read_final("regression-01")["outcome"] == outcome.value


def test_final_record_cannot_be_overwritten(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    study.start(scenario())

    record = EpisodeRecord(scenario())
    record.finish(Outcome.TIMEOUT, "original outcome")

    study.finalize(record)

    record.finish(
        Outcome.STRICT_SUCCESS,
        "replacement outcome",
    )

    with pytest.raises(FileExistsError):
        study.finalize(record)

    with pytest.raises(FileExistsError):
        study.checkpoint(record)

    assert study.read_final("regression-01")["outcome"] == Outcome.TIMEOUT.value


def test_population_denominator_preserved(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    first = scenario("regression-01")
    second = scenario("regression-02")

    study.start(first)
    study.start(second)

    record = EpisodeRecord(first)
    record.finish(Outcome.TIMEOUT, "test timeout")

    study.finalize(record)

    study.checkpoint(EpisodeRecord(second))

    status = study.reconcile()

    assert status.planned_total == 3
    assert status.not_started == 1
    assert status.incomplete == 1
    assert status.completed == 1
    assert status.outcomes == {"timeout": 1}


def test_partial_start_retained_as_incomplete(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    directory = study.executions_root / "regression-01"

    directory.mkdir()

    assert study.status("regression-01").status is JournalStatus.INCOMPLETE

    with pytest.raises(FileExistsError):
        study.start(scenario())


def test_plan_tampering_detected(tmp_path: Path) -> None:
    study = journal(tmp_path)

    path = study.root / "planned-executions.json"

    payload = json.loads(path.read_text())

    payload["planned_count"] = 2

    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="population"):
        study.reconcile()


def test_unknown_execution_directory_detected(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    (study.executions_root / "unplanned-execution").mkdir()

    with pytest.raises(ValueError, match="Unexpected"):
        study.reconcile()


def test_final_identity_tampering_detected(
    tmp_path: Path,
) -> None:
    study = journal(tmp_path)

    study.start(scenario())

    record = EpisodeRecord(scenario())
    record.finish(Outcome.TIMEOUT, "test")

    study.finalize(record)

    path = study.executions_root / "regression-01" / "final.json"

    payload = json.loads(path.read_text())

    payload["execution_id"] = "regression-02"

    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="envelope mismatch"):
        study.reconcile()
