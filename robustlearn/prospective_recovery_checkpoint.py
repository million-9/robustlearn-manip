"""Fingerprint-bound persistent verification checkpoint storage.

This storage layer does not independently establish evidence validity.
Callers must supply fingerprints derived from the current evidence
and complete verification implementation.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery_evidence import (
    CombinedEvidenceReport,
)
from robustlearn.prospective_recovery_journal import (
    validate_identity,
    write_json_atomic,
)

CHECKPOINT_SCHEMA_VERSION = 1

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

REPORT_COUNTER_FIELDS = (
    "interval_files",
    "reconstructed_boundaries",
    "timing_checks",
    "actuator_checks",
    "frozen_hold_checks",
)

REPORT_BOOLEAN_FIELDS = (
    "structural_passed",
    "physical_passed",
    "integrity_passed",
    "handoff_boundary_verified",
    "recovery_peaks_verified",
    "reset_telemetry_independently_verified",
)


class CheckpointError(ValueError):
    """Malformed or invalid verification checkpoint."""


def canonical_digest(value: Any) -> str:
    """Hash a canonical JSON representation."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def validate_digest(value: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise CheckpointError("Invalid SHA256 fingerprint")


@dataclass(frozen=True)
class VerificationBinding:
    """Identity and provenance required for checkpoint reuse."""

    execution_id: str
    evidence_sha256: str
    verifier_sha256: str
    protocol_sha256: str
    supplement_sha256: str

    def __post_init__(self) -> None:
        validate_identity(self.execution_id)

        for value in (
            self.evidence_sha256,
            self.verifier_sha256,
            self.protocol_sha256,
            self.supplement_sha256,
        ):
            validate_digest(value)


def validate_reusable_report(
    report: CombinedEvidenceReport,
    execution_id: str,
) -> None:
    """Reject reports that cannot establish verified execution."""

    if report.execution_id != execution_id:
        raise CheckpointError("Report identity mismatch")

    if not isinstance(report.outcome, str) or not report.outcome:
        raise CheckpointError("Invalid report outcome")

    for name in REPORT_BOOLEAN_FIELDS:
        if type(getattr(report, name)) is not bool:
            raise CheckpointError(f"Invalid report boolean: {name}")

    if not (
        report.structural_passed
        and report.physical_passed
        and report.integrity_passed
        and report.issues == ()
    ):
        raise CheckpointError("Only fully verified reports may be reused")

    for name in REPORT_COUNTER_FIELDS:
        value = getattr(report, name)

        if type(value) is not int or value < 0:
            raise CheckpointError(f"Invalid report counter: {name}")

    if not (report.reconstructed_boundaries == report.timing_checks == report.actuator_checks):
        raise CheckpointError("Report boundary accounting mismatch")

    if report.frozen_hold_checks > report.reconstructed_boundaries:
        raise CheckpointError("Invalid frozen hold count")


def decode_report(
    payload: Any,
    execution_id: str,
) -> CombinedEvidenceReport:
    """Reconstruct a strictly validated report from JSON."""

    if not isinstance(payload, dict):
        raise CheckpointError("Invalid report payload")

    expected = {field.name for field in fields(CombinedEvidenceReport)}

    if set(payload) != expected:
        raise CheckpointError("Unexpected report schema")

    issues = payload["issues"]

    if not isinstance(issues, list) or not all(isinstance(value, str) for value in issues):
        raise CheckpointError("Invalid report issues")

    values = dict(payload)
    values["issues"] = tuple(issues)

    report = CombinedEvidenceReport(**values)

    validate_reusable_report(report, execution_id)

    return report


class VerificationCheckpointStore:
    """Persist verified reports without modifying the source journal.

    Checkpoints are local trusted-process records, not signed proof
    against a malicious writer with access to the checkpoint directory.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def checkpoint_path(self, execution_id: str) -> Path:
        validate_identity(execution_id)

        return self.root / f"{execution_id}.json"

    def invalidate(self, execution_id: str) -> bool:
        """Remove an obsolete checkpoint before fresh verification."""
        if self.root.is_symlink():
            raise CheckpointError("Symlink checkpoint directory")

        path = self.checkpoint_path(execution_id)

        if path.is_symlink():
            raise CheckpointError("Symlink checkpoint file")

        if not path.exists():
            return False

        if not path.is_file():
            raise CheckpointError("Invalid checkpoint file")

        path.unlink()

        return True

    def save(
        self,
        binding: VerificationBinding,
        report: CombinedEvidenceReport,
    ) -> Path:
        """Atomically publish a complete verified report."""

        validate_reusable_report(
            report,
            binding.execution_id,
        )

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

        if self.root.is_symlink():
            raise CheckpointError("Symlink checkpoint directory")

        path = self.checkpoint_path(binding.execution_id)

        if path.is_symlink():
            raise CheckpointError("Symlink checkpoint file")

        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "binding": asdict(binding),
            "report": asdict(report),
        }

        envelope = {
            "payload": payload,
            "payload_sha256": canonical_digest(payload),
        }

        write_json_atomic(
            path,
            envelope,
            replace=True,
        )

        return path

    def load(
        self,
        binding: VerificationBinding,
    ) -> CombinedEvidenceReport | None:
        """Return a valid matching report or a cache miss.

        Stale provenance is a miss. Malformed or corrupted
        records raise an explicit checkpoint error.
        """

        if self.root.is_symlink():
            raise CheckpointError("Symlink checkpoint directory")

        path = self.checkpoint_path(binding.execution_id)

        if path.is_symlink():
            raise CheckpointError("Symlink checkpoint file")

        if not path.exists():
            return None

        if not path.is_file():
            raise CheckpointError("Invalid checkpoint file")

        try:
            envelope = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise CheckpointError("Unreadable checkpoint") from error

        if not isinstance(envelope, dict) or set(envelope) != {
            "payload",
            "payload_sha256",
        }:
            raise CheckpointError("Unexpected checkpoint envelope")

        payload = envelope["payload"]
        checksum = envelope["payload_sha256"]

        validate_digest(checksum)

        if not isinstance(payload, dict) or set(payload) != {
            "schema_version",
            "binding",
            "report",
        }:
            raise CheckpointError("Unexpected checkpoint payload")

        try:
            observed_checksum = canonical_digest(payload)
        except (ValueError, TypeError) as error:
            raise CheckpointError("Invalid checkpoint encoding") from error

        if observed_checksum != checksum:
            raise CheckpointError("Checkpoint payload checksum mismatch")

        version = payload["schema_version"]

        if type(version) is not int or version != CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointError("Unsupported checkpoint schema version")

        stored_binding = payload["binding"]

        if not isinstance(stored_binding, dict):
            raise CheckpointError("Invalid checkpoint binding")

        expected_fields = {field.name for field in fields(VerificationBinding)}

        if set(stored_binding) != expected_fields:
            raise CheckpointError("Unexpected checkpoint binding schema")

        try:
            original = VerificationBinding(**stored_binding)
        except (TypeError, ValueError) as error:
            raise CheckpointError("Invalid checkpoint provenance") from error

        if original.execution_id != binding.execution_id:
            raise CheckpointError("Checkpoint execution identity mismatch")

        report = decode_report(
            payload["report"],
            binding.execution_id,
        )

        if original != binding:
            return None

        return report
