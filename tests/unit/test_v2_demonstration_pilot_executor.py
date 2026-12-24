"""Fail-closed controls for authorized pilot continuation."""

from pathlib import Path

import pytest

from tools.execute_v2_demonstration_pilot import (
    exclusive_collection_lock,
    require_authorization,
    snapshot_tree,
    write_new_json,
)


def test_matching_authorization() -> None:
    require_authorization(
        "a" * 64,
        "a" * 64,
    )


@pytest.mark.parametrize(
    "supplied",
    [
        "",
        "a" * 63,
        "b" * 64,
        "a" * 65,
    ],
)
def test_invalid_authorization_rejected(
    supplied: str,
) -> None:
    with pytest.raises(
        RuntimeError,
        match="authorization fingerprint mismatch",
    ):
        require_authorization(
            supplied,
            "a" * 64,
        )


def test_exclusive_collection_lock(
    tmp_path: Path,
) -> None:
    lock = tmp_path / "continuation.lock"

    with exclusive_collection_lock(lock):
        with pytest.raises(
            RuntimeError,
            match="holds the collection lock",
        ):
            with exclusive_collection_lock(lock):
                pytest.fail("Second executor acquired the active lock")

    # Reacquisition is permitted after the first holder releases.
    with exclusive_collection_lock(lock):
        assert lock.is_file()


def test_existing_journal_cannot_be_overwritten(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal.json"

    write_new_json(
        path,
        {"original": True},
    )

    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        write_new_json(
            path,
            {"original": False},
        )

    assert path.read_bytes() == original


def test_snapshot_detects_content_change(
    tmp_path: Path,
) -> None:
    path = tmp_path / "evidence.json"

    path.write_text("original")

    first = snapshot_tree(tmp_path)

    path.write_text("changed")

    assert snapshot_tree(tmp_path) != first


def test_snapshot_detects_added_file(
    tmp_path: Path,
) -> None:
    first = snapshot_tree(tmp_path)

    (tmp_path / "new.json").write_text("new")

    assert snapshot_tree(tmp_path) != first


def test_snapshot_rejects_symlink(
    tmp_path: Path,
) -> None:
    target = tmp_path / "original.json"
    target.write_text("original")

    (tmp_path / "alias.json").symlink_to(target)

    with pytest.raises(
        RuntimeError,
        match="Unexpected evidence symlink",
    ):
        snapshot_tree(tmp_path)
