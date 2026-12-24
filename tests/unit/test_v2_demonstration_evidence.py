"""Atomic evidence persistence regression tests."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from robustlearn.prospective_recovery_runner import (
    Cohort,
    CommandRecord,
    EpisodeRecord,
    Outcome,
    Scenario,
)
from robustlearn.v2_demonstration_collection import (
    CollectionEpisodeReport,
)
from robustlearn.v2_demonstration_evidence import (
    CollectionEvidenceError,
    FilesystemCollectionSink,
    collection_evidence_status,
    write_gzip_json_atomic,
)
from robustlearn.v2_execution import ExecutionResult
from robustlearn.v2_termination import (
    EpisodePhase,
    TerminationDecision,
)


@pytest.fixture
def record() -> EpisodeRecord:
    return EpisodeRecord(
        scenario=Scenario(
            scenario_id="pilot-001",
            cohort=Cohort.INITIAL,
            condition="near_nominal_translation",
            environment_seed=14110000,
            x_m=0.0001,
            y_m=0.0001,
            yaw_rad=0.0,
        )
    )


@pytest.fixture
def sink(tmp_path: Path) -> FilesystemCollectionSink:
    return FilesystemCollectionSink(
        tmp_path,
        scenario_id="pilot-001",
        plan_sha256="a" * 64,
    )


def test_compressed_evidence_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "interval.json.gz"

    payload = {
        "step": 80,
        "commands": [[0.1] * 8],
        "status": "recorded",
    }

    write_gzip_json_atomic(path, payload)

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        assert json.load(stream) == payload


def test_compressed_evidence_cannot_be_overwritten(
    tmp_path: Path,
) -> None:
    path = tmp_path / "interval.json.gz"

    write_gzip_json_atomic(path, {"original": True})
    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        write_gzip_json_atomic(path, {"replacement": True})

    assert path.read_bytes() == original


def test_nonfinite_payload_not_published(tmp_path: Path) -> None:
    path = tmp_path / "interval.json.gz"

    with pytest.raises(ValueError):
        write_gzip_json_atomic(
            path,
            {"invalid": float("nan")},
        )

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_compression_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first.json.gz"
    second = tmp_path / "second.json.gz"

    write_gzip_json_atomic(first, {"b": 2, "a": 1})
    write_gzip_json_atomic(second, {"a": 1, "b": 2})

    assert first.read_bytes() == second.read_bytes()


def test_attempt_start(
    sink: FilesystemCollectionSink,
    record: EpisodeRecord,
) -> None:
    assert collection_evidence_status(sink.episode_root) == "not_started"

    sink.start(record)

    assert collection_evidence_status(sink.episode_root) == "incomplete"

    assert (sink.episode_root / "start.json").is_file()


def test_duplicate_attempt_rejected(
    sink: FilesystemCollectionSink,
    record: EpisodeRecord,
) -> None:
    sink.start(record)

    duplicate = FilesystemCollectionSink(
        sink.root,
        scenario_id=sink.scenario_id,
        plan_sha256=sink.plan_sha256,
    )

    with pytest.raises(FileExistsError):
        duplicate.start(record)


def test_progress_checkpoint_can_be_updated(
    sink: FilesystemCollectionSink,
    record: EpisodeRecord,
) -> None:
    sink.start(record)
    sink.checkpoint(record, None)

    record.pending_interval_start_step = 0

    sink.checkpoint(record, None)

    progress = json.loads((sink.episode_root / "progress.json").read_text())

    assert progress["record"]["pending_interval_start_step"] == 0


def test_failed_execution_result_persisted(
    sink: FilesystemCollectionSink,
    record: EpisodeRecord,
) -> None:
    sink.start(record)

    decision = TerminationDecision(
        physics_step=0,
        phase=next(iter(EpisodePhase)),
        terminated=False,
        truncated=False,
        reason=None,
        qualified_arrival=False,
        velocity_qualified=False,
        arrival_step=None,
        dwell_elapsed_steps=0,
        hold_elapsed_steps=0,
    )

    result = ExecutionResult(
        start_step=0,
        requested_action_rad=None,
        requested_absolute_target_rad=None,
        requested_action_mode=None,
        planned_steps=0,
        attempted_steps=0,
        observed_completed_physics_steps=0,
        accounting_uncertain_attempts=0,
        transitions=(),
        decision=decision,
        error="synthetic execution error",
    )

    record.commands.append(
        CommandRecord(
            phase="recovery",
            start_step=0,
            requested_absolute_target_rad=None,
            observed_completed_steps=0,
            captured_steps=0,
            accounting_uncertain_attempts=0,
            error=result.error,
        )
    )

    sink.checkpoint(record, result)

    path = sink.episode_root / "intervals" / "000000.json.gz"

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)

    assert payload["execution_result"]["error"] == ("synthetic execution error")

    assert payload["accepted_for_training"] is False


def test_finalize_failed_attempt_and_verify_manifest(
    sink: FilesystemCollectionSink,
    record: EpisodeRecord,
) -> None:
    sink.start(record)

    record.finish(
        Outcome.EXECUTION_ERROR,
        "synthetic failure",
    )

    sink.finalize(
        CollectionEpisodeReport(
            record=record,
            reset_verified=False,
            candidates=(),
            execution_verified_candidate_sha256=(),
        )
    )

    final = json.loads((sink.episode_root / "final.json").read_text())

    manifest = json.loads((sink.episode_root / "integrity-manifest.json").read_text())

    assert final["dataset_accepted"] is False

    assert collection_evidence_status(sink.episode_root) == "finalized_unverified"

    for item in manifest["files"]:
        path = sink.episode_root / item["relative_path"]
        data = path.read_bytes()

        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        assert len(data) == item["size_bytes"]


def test_unresolved_interval_remains_auditable(
    sink: FilesystemCollectionSink,
    record: EpisodeRecord,
) -> None:
    sink.start(record)

    record.pending_interval_start_step = 0
    record.pending_interval_phase = "recovery"

    record.finish(
        Outcome.INTERRUPTED,
        "synthetic interruption",
    )

    sink.finalize(
        CollectionEpisodeReport(
            record=record,
            reset_verified=True,
            candidates=(),
            execution_verified_candidate_sha256=(),
        )
    )

    final = json.loads((sink.episode_root / "final.json").read_text())

    assert final["unresolved_interval"] is True
    assert final["evidence_complete"] is False
    assert final["dataset_accepted"] is False


def test_cannot_finalize_without_outcome(
    sink: FilesystemCollectionSink,
    record: EpisodeRecord,
) -> None:
    sink.start(record)

    with pytest.raises(CollectionEvidenceError):
        sink.finalize(
            CollectionEpisodeReport(
                record=record,
                reset_verified=False,
                candidates=(),
                execution_verified_candidate_sha256=(),
            )
        )
