"""Regression tests for independent demonstration verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)
from robustlearn.v2_demonstration_validation import (
    read_evidence,
    verify_manifest,
    verify_residual_target,
)


def make_manifest(root: Path) -> Path:
    evidence = root / "sample.json"
    payload = b'{"value": 1}\n'

    evidence.write_bytes(payload)

    manifest = {
        "file_count": 1,
        "files": [
            {
                "relative_path": evidence.name,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }

    path = root / "integrity-manifest.json"
    path.write_text(json.dumps(manifest))

    return evidence


def test_manifest_valid(tmp_path: Path) -> None:
    make_manifest(tmp_path)

    assert verify_manifest(tmp_path)["file_count"] == 1


def test_manifest_checksum_mutation(
    tmp_path: Path,
) -> None:
    evidence = make_manifest(tmp_path)

    evidence.write_bytes(b'{"value": 2}\n')

    with pytest.raises(
        EvidenceIntegrityError,
        match="checksum mismatch",
    ):
        verify_manifest(tmp_path)


def test_manifest_size_mutation(
    tmp_path: Path,
) -> None:
    evidence = make_manifest(tmp_path)

    evidence.write_bytes(b"{}")

    with pytest.raises(
        EvidenceIntegrityError,
        match="size mismatch",
    ):
        verify_manifest(tmp_path)


def test_manifest_extra_file(tmp_path: Path) -> None:
    make_manifest(tmp_path)

    (tmp_path / "extra.json").write_text("{}")

    with pytest.raises(
        EvidenceIntegrityError,
        match="Unlisted",
    ):
        verify_manifest(tmp_path)


def test_manifest_missing_file(tmp_path: Path) -> None:
    evidence = make_manifest(tmp_path)

    evidence.unlink()

    with pytest.raises(EvidenceIntegrityError):
        verify_manifest(tmp_path)


def test_manifest_symlink(tmp_path: Path) -> None:
    evidence = make_manifest(tmp_path)

    (tmp_path / "alias.json").symlink_to(evidence)

    with pytest.raises(
        EvidenceIntegrityError,
        match="Symlink",
    ):
        verify_manifest(tmp_path)


def test_manifest_duplicate_entry(
    tmp_path: Path,
) -> None:
    make_manifest(tmp_path)

    path = tmp_path / "integrity-manifest.json"
    manifest = json.loads(path.read_text())

    manifest["files"].append(manifest["files"][0])
    manifest["file_count"] = 2

    path.write_text(json.dumps(manifest))

    with pytest.raises(
        EvidenceIntegrityError,
        match="Duplicate",
    ):
        verify_manifest(tmp_path)


def test_manifest_path_escape(tmp_path: Path) -> None:
    make_manifest(tmp_path)

    path = tmp_path / "integrity-manifest.json"
    manifest = json.loads(path.read_text())

    manifest["files"][0]["relative_path"] = "../sample.json"

    path.write_text(json.dumps(manifest))

    with pytest.raises(
        EvidenceIntegrityError,
        match="Unexpected manifest path",
    ):
        verify_manifest(tmp_path)


def test_json_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"

    path.write_text('{"value": 1, "value": 2}')

    with pytest.raises(
        EvidenceIntegrityError,
        match="Duplicate JSON key",
    ):
        read_evidence(path)


@pytest.mark.parametrize(
    "constant",
    ["NaN", "Infinity", "-Infinity"],
)
def test_json_nonfinite_constants(
    tmp_path: Path,
    constant: str,
) -> None:
    path = tmp_path / "invalid.json"

    path.write_text('{"value": ' + constant + "}")

    with pytest.raises(
        EvidenceIntegrityError,
        match="Invalid JSON constant",
    ):
        read_evidence(path)


def test_measured_position_residual() -> None:
    observation = np.arange(
        33,
        dtype=np.float64,
    )

    target = observation[:7] + 0.25
    residual = target - observation[:7]

    verify_residual_target(
        observation,
        residual,
        target,
    )


def test_wrong_residual_reference() -> None:
    observation = np.arange(
        33,
        dtype=np.float64,
    )

    target = observation[:7] + 0.25

    incorrect = target - observation[26:33]

    with pytest.raises(
        EvidenceIntegrityError,
        match="measured joints",
    ):
        verify_residual_target(
            observation,
            incorrect,
            target,
        )


def test_nonfinite_residual() -> None:
    observation = np.zeros(33)
    target = np.zeros(7)

    residual = np.full(7, np.nan)

    with pytest.raises(EvidenceIntegrityError):
        verify_residual_target(
            observation,
            residual,
            target,
        )


def test_wrong_observation_dimension() -> None:
    with pytest.raises(EvidenceIntegrityError):
        verify_residual_target(
            np.zeros(23),
            np.zeros(7),
            np.zeros(7),
        )
