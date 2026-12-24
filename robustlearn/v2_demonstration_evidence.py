"""Atomic evidence persistence for V2 demonstration attempts."""

from __future__ import annotations

import gzip
import io
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from robustlearn.prospective_recovery_fingerprint import fingerprint_file
from robustlearn.prospective_recovery_journal import (
    sync_directory,
    validate_identity,
    write_json_atomic,
)
from robustlearn.prospective_recovery_runner import EpisodeRecord
from robustlearn.v2_demonstration_collection import (
    CollectionEpisodeReport,
    ExpectedCollectionReset,
)
from robustlearn.v2_demonstration_contract import (
    V2DemonstrationCandidate,
    demonstration_contract_sha256,
    require_sha256,
)
from robustlearn.v2_execution import (
    ExecutionBoundary,
    ExecutionResult,
)
from robustlearn.v2_expert import V2ExpertLabel

EVIDENCE_SCHEMA_VERSION = "v2_demonstration_evidence_1"


class CollectionEvidenceError(ValueError):
    """Invalid or inconsistent collection evidence operation."""


def write_gzip_json_atomic(
    path: Path,
    payload: object,
) -> None:
    """Persist compressed JSON atomically without replacing evidence."""

    if path.exists() or path.is_symlink():
        raise FileExistsError(path)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".pending",
        dir=path.parent,
    )

    temporary = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "wb") as raw:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                compresslevel=3,
                mtime=0,
            ) as compressed:
                with io.TextIOWrapper(
                    compressed,
                    encoding="utf-8",
                ) as stream:
                    json.dump(
                        payload,
                        stream,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )

            raw.flush()
            os.fsync(raw.fileno())

        # Atomic publication without replacing an existing destination.
        os.link(temporary, path)

        sync_directory(path.parent)

    finally:
        temporary.unlink(missing_ok=True)
        sync_directory(path.parent)


class FilesystemCollectionSink:
    """One append-only evidence sink for one collection attempt."""

    def __init__(
        self,
        root: Path,
        *,
        scenario_id: str,
        plan_sha256: str,
    ) -> None:
        validate_identity(scenario_id)

        self.root = root
        self.scenario_id = scenario_id
        self.plan_sha256 = require_sha256(
            plan_sha256,
            "collection plan",
        )

        self.episode_root = root / scenario_id

        self._started = False
        self._finalized = False

        self._query_count = 0
        self._candidate_count = 0
        self._interval_count = 0

    def _require_active(self, record: EpisodeRecord) -> None:
        if not self._started or self._finalized:
            raise CollectionEvidenceError("Collection evidence sink is not active")

        if record.scenario.scenario_id != self.scenario_id:
            raise CollectionEvidenceError("Evidence scenario identity mismatch")

    def _envelope(self) -> dict[str, object]:
        return {
            "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
            "scenario_id": self.scenario_id,
            "plan_sha256": self.plan_sha256,
            "demonstration_contract_sha256": (demonstration_contract_sha256()),
        }

    def start(self, record: EpisodeRecord) -> None:
        if self._started:
            raise CollectionEvidenceError("Collection attempt already started")

        if record.scenario.scenario_id != self.scenario_id:
            raise CollectionEvidenceError("Collection start identity mismatch")

        if record.scenario.reserved_confirmatory:
            raise CollectionEvidenceError("Reserved scenario cannot be collected")

        if not self.root.is_dir():
            raise CollectionEvidenceError("Collection evidence root does not exist")

        # Refuse to overwrite or restart an existing physical attempt.
        self.episode_root.mkdir(exist_ok=False)

        for name in ("queries", "candidates", "intervals"):
            (self.episode_root / name).mkdir()

        write_json_atomic(
            self.episode_root / "start.json",
            {
                **self._envelope(),
                "scenario": asdict(record.scenario),
                "accepted_for_training": False,
            },
        )

        sync_directory(self.root)

        self._started = True

    def reset(
        self,
        record: EpisodeRecord,
        boundary: ExecutionBoundary,
        integration: tuple[float, ...],
        actual: ExpectedCollectionReset,
    ) -> None:
        self._require_active(record)

        write_json_atomic(
            self.episode_root / "reset.json",
            {
                **self._envelope(),
                "boundary": asdict(boundary),
                "integration_state": integration,
                "actual_reset": asdict(actual),
            },
        )

    def query(
        self,
        record: EpisodeRecord,
        boundary: ExecutionBoundary,
        label: V2ExpertLabel,
        nonmutating: bool,
    ) -> None:
        self._require_active(record)

        index = self._query_count

        if len(record.expert_queries) != index + 1:
            raise CollectionEvidenceError("Expert query sequence mismatch")

        write_json_atomic(
            self.episode_root / "queries" / f"{index:06d}.json",
            {
                **self._envelope(),
                "query_index": index,
                "physics_step": boundary.telemetry.physics_step,
                "boundary": asdict(boundary),
                "label": asdict(label),
                "has_candidate": label.has_candidate,
                "expert_accepted_for_training": (label.accepted_for_training),
                "nonmutating": nonmutating,
                "accepted_for_training": False,
            },
        )

        self._query_count += 1

    def candidate(
        self,
        record: EpisodeRecord,
        sample: V2DemonstrationCandidate,
    ) -> None:
        self._require_active(record)

        if sample.episode_id != self.scenario_id:
            raise CollectionEvidenceError("Candidate episode identity mismatch")

        if sample.interval_index != len(record.commands):
            raise CollectionEvidenceError("Candidate interval identity mismatch")

        if self._query_count == 0:
            raise CollectionEvidenceError("Candidate has no recorded expert query")

        write_json_atomic(
            self.episode_root / "candidates" / f"{self._candidate_count:06d}.json",
            {
                **self._envelope(),
                "candidate_index": self._candidate_count,
                "query_index": self._query_count - 1,
                "interval_index": sample.interval_index,
                "candidate_sha256": sample.sha256(),
                "candidate": sample.to_dict(),
                "accepted_for_training": False,
            },
        )

        self._candidate_count += 1

    def checkpoint(
        self,
        record: EpisodeRecord,
        result: ExecutionResult | None,
    ) -> None:
        self._require_active(record)

        if result is not None:
            index = self._interval_count

            if len(record.commands) != index + 1:
                raise CollectionEvidenceError("Execution interval sequence mismatch")

            command = record.commands[-1]

            if command.start_step != result.start_step:
                raise CollectionEvidenceError("Execution interval start mismatch")

            write_gzip_json_atomic(
                self.episode_root / "intervals" / f"{index:06d}.json.gz",
                {
                    **self._envelope(),
                    "interval_index": index,
                    "phase": command.phase,
                    "command_record": asdict(command),
                    "execution_result": asdict(result),
                    "captured_steps": result.captured_steps,
                    "physics_accounting_complete": (result.physics_accounting_complete),
                    "schedule_completed": (result.schedule_completed),
                    "uncaptured_attempts": (result.uncaptured_attempts),
                    "accepted_for_training": False,
                },
            )

            self._interval_count += 1

        # This is the only mutable evidence file.
        write_json_atomic(
            self.episode_root / "progress.json",
            {
                **self._envelope(),
                "record": asdict(record),
                "persisted_queries": self._query_count,
                "persisted_candidates": self._candidate_count,
                "persisted_intervals": self._interval_count,
            },
            replace=True,
        )

    def finalize(self, report: CollectionEpisodeReport) -> None:
        record = report.record
        self._require_active(record)

        if record.outcome is None:
            raise CollectionEvidenceError("Cannot finalize without episode outcome")

        candidate_digests = tuple(candidate.sha256() for candidate in report.candidates)

        verified_digests = report.execution_verified_candidate_sha256

        if len(set(verified_digests)) != len(verified_digests):
            raise CollectionEvidenceError("Duplicate verified candidate fingerprint")

        if not set(verified_digests).issubset(candidate_digests):
            raise CollectionEvidenceError("Verified candidate missing from captured candidates")

        unresolved_interval = (
            record.pending_interval_start_step is not None
            or record.pending_interval_phase is not None
            or record.pending_absolute_target_rad is not None
        )

        evidence_complete = (
            self._query_count == len(record.expert_queries)
            and self._candidate_count == len(report.candidates)
            and self._interval_count == len(record.commands)
            and not unresolved_interval
        )

        write_json_atomic(
            self.episode_root / "final.json",
            {
                **self._envelope(),
                "record": asdict(record),
                "reset_verified": report.reset_verified,
                "candidate_sha256": candidate_digests,
                "execution_verified_candidate_sha256": (verified_digests),
                "query_count": self._query_count,
                "candidate_count": self._candidate_count,
                "interval_count": self._interval_count,
                "unresolved_interval": unresolved_interval,
                "evidence_complete": evidence_complete,
                "dataset_accepted": False,
            },
        )

        files = []

        for path in sorted(self.episode_root.rglob("*")):
            if path.is_symlink():
                raise CollectionEvidenceError("Symlink inside episode evidence")

            if path.is_file():
                files.append(
                    asdict(
                        fingerprint_file(
                            path,
                            relative_to=self.episode_root,
                        )
                    )
                )

        # A final record without this manifest remains incomplete.
        write_json_atomic(
            self.episode_root / "integrity-manifest.json",
            {
                **self._envelope(),
                "files": files,
                "file_count": len(files),
                "dataset_accepted": False,
            },
        )

        self._finalized = True


def collection_evidence_status(path: Path) -> str:
    """Classify persistence status without claiming verified integrity."""

    if not path.exists():
        return "not_started"

    if (path / "final.json").is_file() and (path / "integrity-manifest.json").is_file():
        return "finalized_unverified"

    return "incomplete"
