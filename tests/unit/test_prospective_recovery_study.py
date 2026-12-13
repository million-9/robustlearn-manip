"""Tests for the journal-backed study execution entry point."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from robustlearn.prospective_recovery_journal import JournalStatus
from robustlearn.prospective_recovery_protocol import FrozenStudy
from robustlearn.prospective_recovery_runner import (
    Cohort,
    EpisodeRecord,
    Outcome,
    PersistenceFailure,
    Scenario,
    persist_progress,
)
from robustlearn.prospective_recovery_study import StudyExecutor


def scenario(identity: str = "journal-regression") -> Scenario:
    return Scenario(
        scenario_id=identity,
        cohort=Cohort.INITIAL,
        condition="synthetic",
        environment_seed=140001,
        x_m=0.0001,
        y_m=-0.0002,
        yaw_rad=0.01,
    )


def executor(tmp_path: Path) -> StudyExecutor:
    study = FrozenStudy(
        protocol_sha256="synthetic-protocol",
        supplement_sha256="synthetic-supplement",
        executions=(scenario(),),
        reset_references={},
        checkpoints={},
        dataset_sha256="synthetic-dataset",
    )

    result = StudyExecutor(study, tmp_path / "study")

    result.initialize()

    return result


def test_persistence_callback_receives_record() -> None:
    record = EpisodeRecord(scenario())

    callback = Mock()

    persist_progress(record, callback)

    callback.assert_called_once_with(record, None)


def test_persistence_failure_propagates() -> None:
    callback = Mock(side_effect=OSError("disk unavailable"))

    with pytest.raises(
        PersistenceFailure,
        match="disk unavailable",
    ):
        persist_progress(
            EpisodeRecord(scenario()),
            callback,
        )


def test_study_enforces_reset_and_progress_callbacks(
    tmp_path: Path,
) -> None:
    study = executor(tmp_path)

    record = EpisodeRecord(scenario())
    record.finish(Outcome.TIMEOUT, "synthetic timeout")

    with patch(
        "robustlearn.prospective_recovery_study.run_episode",
        return_value=record,
    ) as runner:
        actual = study.execute(scenario())

    assert actual is record

    runner.assert_called_once_with(
        scenario(),
        historical_policy=None,
        reset_validator=study.study.verify_reset,
        progress_callback=study._persist,
    )

    assert study.journal.read_final(scenario().execution_id)["outcome"] == "timeout"


def test_unplanned_execution_is_rejected(
    tmp_path: Path,
) -> None:
    study = executor(tmp_path)

    with pytest.raises(ValueError, match="absent"):
        study.execute(scenario("unplanned"))


def test_completed_execution_cannot_repeat(
    tmp_path: Path,
) -> None:
    study = executor(tmp_path)

    record = EpisodeRecord(scenario())
    record.finish(Outcome.TIMEOUT, "synthetic timeout")

    with patch(
        "robustlearn.prospective_recovery_study.run_episode",
        return_value=record,
    ) as runner:
        study.execute(scenario())

        with pytest.raises(FileExistsError):
            study.execute(scenario())

    runner.assert_called_once()


def test_persistence_failure_leaves_incomplete_execution(
    tmp_path: Path,
) -> None:
    study = executor(tmp_path)

    with patch(
        "robustlearn.prospective_recovery_study.run_episode",
        side_effect=PersistenceFailure("storage unavailable"),
    ):
        with pytest.raises(PersistenceFailure):
            study.execute(scenario())

    status = study.journal.status(scenario().execution_id)

    assert status.status is JournalStatus.INCOMPLETE

    with pytest.raises(FileExistsError):
        study.execute(scenario())


def test_pending_interval_survives_checkpoint(
    tmp_path: Path,
) -> None:
    study = executor(tmp_path)

    current = scenario()

    study.journal.start(current)

    record = EpisodeRecord(current)

    record.pending_interval_start_step = 80
    record.pending_interval_phase = "generation"
    record.pending_absolute_target_rad = (0.0,) * 7

    study._persist(record, None)

    path = study.journal.executions_root / current.execution_id / "progress.json"

    payload = json.loads(path.read_text())["payload"]

    assert payload["pending_interval_start_step"] == 80
    assert payload["pending_interval_phase"] == "generation"
    assert payload["pending_absolute_target_rad"] == [0.0] * 7


def test_interrupted_interval_is_not_reported_as_success(
    tmp_path: Path,
) -> None:
    study = executor(tmp_path)

    record = EpisodeRecord(scenario())

    record.pending_interval_start_step = 80
    record.pending_interval_phase = "recovery"

    record.finish(
        Outcome.INTERRUPTED,
        "keyboard_interrupt",
    )

    with patch(
        "robustlearn.prospective_recovery_study.run_episode",
        return_value=record,
    ):
        study.execute(scenario())

    payload = study.journal.read_final(scenario().execution_id)

    assert payload["outcome"] == "interrupted"
    assert payload["pending_interval_start_step"] == 80


def test_unresolved_success_reclassified_as_integrity_failure(
    tmp_path: Path,
) -> None:
    study = executor(tmp_path)

    record = EpisodeRecord(scenario())

    record.pending_interval_start_step = 80
    record.pending_interval_phase = "recovery"

    record.finish(
        Outcome.STRICT_SUCCESS,
        "invalid synthetic success",
    )

    with patch(
        "robustlearn.prospective_recovery_study.run_episode",
        return_value=record,
    ):
        study.execute(scenario())

    payload = study.journal.read_final(scenario().execution_id)

    assert payload["outcome"] == "integrity_failure"
    assert payload["reason"] == "unresolved_execution_interval"
