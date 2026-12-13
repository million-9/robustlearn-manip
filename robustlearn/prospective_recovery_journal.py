"""Durable per-execution records for prospective recovery studies."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery import measure_boundary
from robustlearn.prospective_recovery_runner import (
    EpisodeRecord,
    Scenario,
)
from robustlearn.v2_execution import ExecutionResult

SCHEMA_VERSION = 1

IDENTITY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def validate_identity(identity: str) -> None:
    if (
        not isinstance(identity, str)
        or IDENTITY_PATTERN.fullmatch(identity) is None
        or len(identity) > 180
    ):
        raise ValueError("Invalid execution identity")


def sync_directory(path: Path) -> None:
    """Persist directory metadata on the local Linux filesystem."""

    descriptor = os.open(
        path,
        os.O_RDONLY | os.O_DIRECTORY,
    )

    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json_atomic(
    path: Path,
    payload: object,
    *,
    replace: bool = False,
) -> None:
    """Publish a complete JSON record or leave the previous record intact."""

    encoded = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")

    temporary: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)

            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())

        if replace:
            os.replace(temporary, path)
        else:
            # Linking publishes the complete file without
            # overwriting an existing immutable record.
            os.link(temporary, path)

        sync_directory(path.parent)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
            sync_directory(path.parent)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


class JournalStatus(StrEnum):
    PLANNED = "planned"
    INCOMPLETE = "incomplete"
    COMPLETED = "completed"


@dataclass(frozen=True)
class ExecutionStatus:
    execution_id: str
    status: JournalStatus
    has_progress: bool
    outcome: str | None


@dataclass(frozen=True)
class PopulationStatus:
    planned_total: int
    not_started: int
    incomplete: int
    completed: int
    outcomes: dict[str, int]


class ExecutionJournal:
    """Single-writer journal over an immutable planned population."""

    def __init__(
        self,
        root: Path,
        *,
        protocol_sha256: str,
        supplement_sha256: str,
        scenarios: Sequence[Scenario],
    ) -> None:
        self.root = root

        self.protocol_sha256 = protocol_sha256
        self.supplement_sha256 = supplement_sha256

        self._scenarios = {scenario.execution_id: scenario for scenario in scenarios}

        if not self._scenarios:
            raise ValueError("Empty planned population")

        if len(self._scenarios) != len(scenarios):
            raise ValueError("Duplicate execution identity")

        for identity, scenario in self._scenarios.items():
            validate_identity(identity)

            if scenario.reserved_confirmatory:
                raise ValueError("Reserved scenario forbidden in primary journal")

        self.executions_root = root / "executions"

    def _plan(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": self.protocol_sha256,
            "supplement_sha256": self.supplement_sha256,
            "planned_count": len(self._scenarios),
            "executions": [
                {
                    "execution_id": identity,
                    "scenario": asdict(scenario),
                }
                for identity, scenario in self._scenarios.items()
            ],
        }

    def initialize(self) -> None:
        """Create a new study journal without overwriting existing data."""

        self.root.mkdir(
            parents=False,
            exist_ok=False,
        )

        sync_directory(self.root.parent)

        self.executions_root.mkdir()

        sync_directory(self.root)

        write_json_atomic(
            self.root / "planned-executions.json",
            self._plan(),
        )

    def verify_plan(self) -> None:
        actual = read_json(self.root / "planned-executions.json")

        expected = json.loads(
            json.dumps(
                self._plan(),
                allow_nan=False,
            )
        )

        if actual != expected:
            raise ValueError("Journal population or protocol mismatch")

        if not self.executions_root.is_dir():
            raise ValueError("Missing execution directory")

        unexpected = {
            path.name
            for path in self.executions_root.iterdir()
            if (not path.is_dir() or path.name not in self._scenarios)
        }

        if unexpected:
            raise ValueError(f"Unexpected execution entries: {sorted(unexpected)}")

    def _scenario(
        self,
        identity: str,
    ) -> Scenario:
        validate_identity(identity)

        if identity not in self._scenarios:
            raise ValueError("Execution is absent from planned population")

        return self._scenarios[identity]

    def _directory(
        self,
        identity: str,
    ) -> Path:
        self._scenario(identity)

        return self.executions_root / identity

    def _envelope(
        self,
        identity: str,
        payload: object,
    ) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "protocol_sha256": self.protocol_sha256,
            "supplement_sha256": self.supplement_sha256,
            "execution_id": identity,
            "payload": payload,
        }

    def _read_envelope(
        self,
        path: Path,
        identity: str,
    ) -> Any:
        envelope = read_json(path)

        expected = self._envelope(
            identity,
            envelope["payload"],
        )

        if envelope != expected:
            raise ValueError(f"Execution envelope mismatch: {path}")

        return envelope["payload"]

    def start(
        self,
        scenario: Scenario,
    ) -> None:
        identity = scenario.execution_id

        if scenario != self._scenario(identity):
            raise ValueError("Execution scenario mismatch")

        directory = self._directory(identity)

        # Exclusive directory creation prevents a second start
        # of the same execution identity.
        directory.mkdir(exist_ok=False)

        sync_directory(self.executions_root)

        write_json_atomic(
            directory / "started.json",
            self._envelope(
                identity,
                {
                    "scenario": asdict(scenario),
                    "status": "started",
                },
            ),
        )

    def _validate_started(
        self,
        identity: str,
    ) -> Path:
        directory = self._directory(identity)

        if not (directory / "started.json").is_file():
            raise ValueError("Execution has no valid start record")

        payload = self._read_envelope(
            directory / "started.json",
            identity,
        )

        expected = {
            "scenario": asdict(self._scenario(identity)),
            "status": "started",
        }

        if payload != json.loads(json.dumps(expected)):
            raise ValueError("Started scenario mismatch")

        return directory

    def _validate_record(
        self,
        record: EpisodeRecord,
    ) -> tuple[str, Path]:
        identity = record.scenario.execution_id

        if record.scenario != self._scenario(identity):
            raise ValueError("Record scenario mismatch")

        directory = self._validate_started(identity)

        if (directory / "final.json").exists():
            raise FileExistsError(f"Execution already finalized: {identity}")

        return identity, directory

    def checkpoint(
        self,
        record: EpisodeRecord,
    ) -> None:
        identity, directory = self._validate_record(record)

        write_json_atomic(
            directory / "progress.json",
            self._envelope(
                identity,
                asdict(record),
            ),
            replace=True,
        )

    def record_interval(
        self,
        record: EpisodeRecord,
        result: ExecutionResult,
    ) -> None:
        """Publish immutable evidence for one returned execution interval."""

        identity, directory = self._validate_record(record)

        if not record.commands:
            raise ValueError("Missing interval command record")

        command = record.commands[-1]

        if command.start_step != result.start_step:
            raise ValueError("Interval start correspondence mismatch")

        interval_number = len(record.commands)

        interval_root = directory / "intervals"

        if not interval_root.exists():
            interval_root.mkdir()
            sync_directory(directory)

        payload = {
            "interval_number": interval_number,
            "phase": command.phase,
            "start_step": result.start_step,
            "requested_action_rad": result.requested_action_rad,
            "requested_absolute_target_rad": (result.requested_absolute_target_rad),
            "requested_action_mode": result.requested_action_mode,
            "planned_steps": result.planned_steps,
            "attempted_steps": result.attempted_steps,
            "observed_completed_physics_steps": (result.observed_completed_physics_steps),
            "captured_steps": result.captured_steps,
            "uncaptured_physics_steps": (result.uncaptured_physics_steps),
            "accounting_uncertain_attempts": (result.accounting_uncertain_attempts),
            "error": result.error,
            "final_decision": asdict(result.decision),
            "transitions": [
                {
                    "physics_step": (transition.boundary.telemetry.physics_step),
                    "applied_command": transition.command,
                    "boundary": asdict(transition.boundary),
                    "measurement": asdict(measure_boundary(transition.boundary)),
                }
                for transition in result.transitions
            ],
        }

        write_json_atomic(
            interval_root / f"interval-{interval_number:04d}.json",
            self._envelope(identity, payload),
        )

    def finalize(
        self,
        record: EpisodeRecord,
    ) -> None:
        identity, directory = self._validate_record(record)

        if record.outcome is None or record.reason is None:
            raise ValueError("Cannot finalize record without an outcome")

        write_json_atomic(
            directory / "final.json",
            self._envelope(
                identity,
                asdict(record),
            ),
        )

    def _validate_payload(
        self,
        payload: dict[str, Any],
        identity: str,
    ) -> None:
        expected = json.loads(json.dumps(asdict(self._scenario(identity))))

        if payload["scenario"] != expected:
            raise ValueError("Stored scenario mismatch")

    def read_final(
        self,
        identity: str,
    ) -> dict[str, Any]:
        directory = self._validate_started(identity)

        payload = self._read_envelope(
            directory / "final.json",
            identity,
        )

        self._validate_payload(payload, identity)

        if (
            not isinstance(payload["outcome"], str)
            or not payload["outcome"]
            or not isinstance(payload["reason"], str)
        ):
            raise ValueError("Invalid final outcome record")

        if not isinstance(payload, dict):
            raise ValueError("Invalid final payload")

        return payload

    def status(
        self,
        identity: str,
    ) -> ExecutionStatus:
        directory = self._directory(identity)

        if not directory.exists():
            return ExecutionStatus(
                execution_id=identity,
                status=JournalStatus.PLANNED,
                has_progress=False,
                outcome=None,
            )

        if not directory.is_dir():
            raise ValueError("Invalid execution directory")

        has_progress = (directory / "progress.json").is_file()

        if has_progress:
            payload = self._read_envelope(
                directory / "progress.json",
                identity,
            )

            self._validate_payload(payload, identity)

        if (directory / "final.json").exists():
            final = self.read_final(identity)

            return ExecutionStatus(
                execution_id=identity,
                status=JournalStatus.COMPLETED,
                has_progress=has_progress,
                outcome=final["outcome"],
            )

        # A directory without a valid start record may reflect
        # interruption during journal initialization.
        if (directory / "started.json").exists():
            self._validate_started(identity)

        elif has_progress:
            raise ValueError("Progress exists without a start record")

        return ExecutionStatus(
            execution_id=identity,
            status=JournalStatus.INCOMPLETE,
            has_progress=has_progress,
            outcome=None,
        )

    def reconcile(self) -> PopulationStatus:
        self.verify_plan()

        not_started = 0
        incomplete = 0
        completed = 0

        outcomes: dict[str, int] = {}

        for identity in self._scenarios:
            status = self.status(identity)

            if status.status is JournalStatus.PLANNED:
                not_started += 1

            elif status.status is JournalStatus.INCOMPLETE:
                incomplete += 1

            else:
                completed += 1

                if status.outcome is None:
                    raise ValueError("Completed outcome unavailable")

                outcomes[status.outcome] = outcomes.get(status.outcome, 0) + 1

        total = len(self._scenarios)

        if not_started + incomplete + completed != total:
            raise RuntimeError("Population reconciliation mismatch")

        return PopulationStatus(
            planned_total=total,
            not_started=not_started,
            incomplete=incomplete,
            completed=completed,
            outcomes=outcomes,
        )
