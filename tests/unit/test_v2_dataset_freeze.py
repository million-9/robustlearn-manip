"""Regression tests for final V2 release packaging."""

from pathlib import Path

import pytest

from robustlearn.v2_dataset_freeze import (
    V2ReleaseError,
    _manifest_payload,
    _write_json,
    snapshot_release,
)
from robustlearn.v2_demonstration_contract import (
    canonical_sha256,
)


def test_deterministic_inventory(tmp_path: Path) -> None:
    content = tmp_path / "content"
    content.mkdir()

    (content / "episode.json").write_text("{}")
    (tmp_path / "normalization.json").write_text("{}")

    first = snapshot_release(tmp_path)
    second = snapshot_release(tmp_path)

    assert first == second

    assert set(first) == {
        "content/episode.json",
        "normalization.json",
    }


def test_changed_file_changes_inventory(tmp_path: Path) -> None:
    path = tmp_path / "normalization.json"
    path.write_text("{}")

    before = snapshot_release(tmp_path)

    path.write_text('{"corrupt":true}')

    assert snapshot_release(tmp_path) != before


def test_symbolic_link_rejected(tmp_path: Path) -> None:
    path = tmp_path / "original.json"
    path.write_text("{}")

    (tmp_path / "link.json").symlink_to(path)

    with pytest.raises(V2ReleaseError, match="Symbolic link"):
        snapshot_release(tmp_path)


def test_unexpected_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(V2ReleaseError, match="empty"):
        snapshot_release(tmp_path)


def test_exclusive_manifest_write(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _write_json(path, {"original": True})

    with pytest.raises(FileExistsError):
        _write_json(path, {"corrupt": True})


def test_release_hash_changes_with_content() -> None:
    kwargs = {
        "dataset_sha256": "a" * 64,
        "split_sha256": "b" * 64,
        "normalization_sha256": "c" * 64,
        "plan_sha256": "d" * 64,
    }

    first = _manifest_payload(
        {"normalization.json": "c" * 64},
        **kwargs,
    )

    second = _manifest_payload(
        {"normalization.json": "e" * 64},
        **kwargs,
    )

    assert canonical_sha256(first) != canonical_sha256(second)


def test_release_scope_remains_restricted() -> None:
    payload = _manifest_payload(
        {},
        dataset_sha256="a" * 64,
        split_sha256="b" * 64,
        normalization_sha256="c" * 64,
        plan_sha256="d" * 64,
    )

    assert payload["status"] == "FROZEN"
    assert payload["dataset_version"] == "v2.0"
    assert payload["dataset_accepted"] is True

    assert payload["model_training_authorized"] is False
    assert payload["hardware_validation_established"] is False
    assert payload["learner_generalization_established"] is False

    assert payload["supported_recovery_regime"] == "unloaded_approach"
