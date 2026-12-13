"""Verification checkpoint persistence and validation tests."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from robustlearn.prospective_recovery_checkpoint import (
    CheckpointError,
    VerificationBinding,
    VerificationCheckpointStore,
    canonical_digest,
)
from robustlearn.prospective_recovery_evidence import (
    CombinedEvidenceReport,
)


@pytest.fixture
def binding() -> VerificationBinding:
    return VerificationBinding(
        execution_id="145-case-001",
        evidence_sha256="a" * 64,
        verifier_sha256="b" * 64,
        protocol_sha256="c" * 64,
        supplement_sha256="d" * 64,
    )


@pytest.fixture
def report(
    binding: VerificationBinding,
) -> CombinedEvidenceReport:
    return CombinedEvidenceReport(
        execution_id=binding.execution_id,
        outcome="strict_success",
        structural_passed=True,
        physical_passed=True,
        integrity_passed=True,
        interval_files=65,
        reconstructed_boundaries=5208,
        timing_checks=5208,
        actuator_checks=5208,
        frozen_hold_checks=80,
        handoff_boundary_verified=True,
        recovery_peaks_verified=True,
        reset_telemetry_independently_verified=False,
        issues=(),
    )


@pytest.fixture
def store(
    tmp_path: Path,
) -> VerificationCheckpointStore:
    return VerificationCheckpointStore(tmp_path / "checkpoints")


def test_canonical_checksum() -> None:
    assert canonical_digest({"a": 1, "b": 2}) == canonical_digest({"b": 2, "a": 1})


def test_missing_checkpoint(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
) -> None:
    assert store.load(binding) is None


def test_checkpoint_survives_new_store_instance(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    path = store.save(binding, report)

    assert path.is_file()

    restarted = VerificationCheckpointStore(store.root)

    assert restarted.load(binding) == report


def test_valid_checkpoint_can_be_replaced(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    store.save(binding, report)

    changed = replace(
        binding,
        evidence_sha256="e" * 64,
    )

    store.save(changed, report)

    assert store.load(changed) == report
    assert store.load(binding) is None


@pytest.mark.parametrize(
    "field",
    [
        "evidence_sha256",
        "verifier_sha256",
        "protocol_sha256",
        "supplement_sha256",
    ],
)
def test_stale_checkpoint_is_miss(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
    field: str,
) -> None:
    store.save(binding, report)

    changed = replace(
        binding,
        **{field: "f" * 64},
    )

    assert store.load(changed) is None


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 63,
        "a" * 65,
        "z" * 64,
        "A" * 64,
    ],
)
def test_invalid_fingerprint_rejected(
    binding: VerificationBinding,
    value: str,
) -> None:
    with pytest.raises(CheckpointError):
        replace(binding, evidence_sha256=value)


@pytest.mark.parametrize(
    "field",
    [
        "structural_passed",
        "physical_passed",
        "integrity_passed",
    ],
)
def test_failed_report_cannot_be_cached(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
    field: str,
) -> None:
    if field == "structural_passed":
        failed = replace(report, structural_passed=False)
    elif field == "physical_passed":
        failed = replace(report, physical_passed=False)
    elif field == "integrity_passed":
        failed = replace(report, integrity_passed=False)
    else:
        raise AssertionError(f"Unexpected test field: {field}")

    with pytest.raises(
        CheckpointError,
        match="fully verified",
    ):
        store.save(binding, failed)

    assert store.load(binding) is None


def test_report_issues_block_checkpoint(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    failed = replace(
        report,
        issues=("unresolved_interval",),
    )

    with pytest.raises(CheckpointError):
        store.save(binding, failed)


def test_wrong_report_identity_rejected(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    wrong = replace(
        report,
        execution_id="different-execution",
    )

    with pytest.raises(
        CheckpointError,
        match="identity",
    ):
        store.save(binding, wrong)


def test_truncated_checkpoint_rejected(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    path = store.save(binding, report)

    path.write_text('{"payload":')

    with pytest.raises(
        CheckpointError,
        match="Unreadable",
    ):
        store.load(binding)


def test_payload_corruption_detected(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    path = store.save(binding, report)

    envelope = json.loads(path.read_text())

    envelope["payload"]["report"]["reconstructed_boundaries"] = 9999

    path.write_text(json.dumps(envelope))

    with pytest.raises(
        CheckpointError,
        match="checksum mismatch",
    ):
        store.load(binding)


def rewrite_checksum(
    path: Path,
    envelope: dict[str, Any],
) -> None:
    envelope["payload_sha256"] = canonical_digest(envelope["payload"])

    path.write_text(json.dumps(envelope))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("interval_files", -1),
        ("interval_files", True),
        ("integrity_passed", 1),
        ("physical_passed", False),
        ("timing_checks", 999),
        ("actuator_checks", 999),
        ("frozen_hold_checks", 6000),
        ("issues", ["failure"]),
        ("outcome", None),
        ("execution_id", "other-case"),
    ],
)
def test_invalid_report_schema_rejected_even_with_checksum(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
    field: str,
    value: Any,
) -> None:
    path = store.save(binding, report)

    envelope = json.loads(path.read_text())

    envelope["payload"]["report"][field] = value

    rewrite_checksum(path, envelope)

    with pytest.raises(CheckpointError):
        store.load(binding)


def test_unknown_report_field_rejected(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    path = store.save(binding, report)

    envelope = json.loads(path.read_text())

    envelope["payload"]["report"]["unknown"] = True

    rewrite_checksum(path, envelope)

    with pytest.raises(
        CheckpointError,
        match="report schema",
    ):
        store.load(binding)


@pytest.mark.parametrize("version", [True, 0, 2])
def test_incompatible_checkpoint_version(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
    version: Any,
) -> None:
    path = store.save(binding, report)

    envelope = json.loads(path.read_text())

    envelope["payload"]["schema_version"] = version

    rewrite_checksum(path, envelope)

    with pytest.raises(
        CheckpointError,
        match="schema version",
    ):
        store.load(binding)


def test_failed_publication_preserves_previous_checkpoint(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = store.save(binding, report)

    before = path.read_bytes()

    def fail_replace(
        *args: Any,
        **kwargs: Any,
    ) -> None:
        raise OSError("Injected publication failure")

    monkeypatch.setattr(
        "os.replace",
        fail_replace,
    )

    with pytest.raises(OSError):
        store.save(binding, report)

    assert path.read_bytes() == before
    assert store.load(binding) == report


def test_symlink_checkpoint_rejected(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
    tmp_path: Path,
) -> None:
    path = store.save(binding, report)

    target = tmp_path / "external.json"

    path.rename(target)
    path.symlink_to(target)

    with pytest.raises(
        CheckpointError,
        match="Symlink",
    ):
        store.load(binding)

    with pytest.raises(
        CheckpointError,
        match="Symlink",
    ):
        store.save(binding, report)


def test_invalid_identity_rejected(
    store: VerificationCheckpointStore,
) -> None:
    with pytest.raises(ValueError):
        store.checkpoint_path("../outside")


def test_explicit_checkpoint_invalidation(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
) -> None:
    assert not store.invalidate(binding.execution_id)

    path = store.save(binding, report)

    assert store.invalidate(binding.execution_id)
    assert not path.exists()
    assert store.load(binding) is None
    assert not store.invalidate(binding.execution_id)


def test_invalidation_rejects_symlink(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
    report: CombinedEvidenceReport,
    tmp_path: Path,
) -> None:
    path = store.save(binding, report)

    target = tmp_path / "external-checkpoint.json"

    path.rename(target)
    path.symlink_to(target)

    before = target.read_bytes()

    with pytest.raises(CheckpointError, match="Symlink"):
        store.invalidate(binding.execution_id)

    assert target.read_bytes() == before
    assert path.is_symlink()


def test_invalidation_rejects_directory(
    store: VerificationCheckpointStore,
    binding: VerificationBinding,
) -> None:
    path = store.checkpoint_path(binding.execution_id)

    path.mkdir(parents=True)

    with pytest.raises(
        CheckpointError,
        match="Invalid checkpoint file",
    ):
        store.invalidate(binding.execution_id)

    assert path.is_dir()
