"""Conservative content fingerprints for verification checkpoint reuse."""

from __future__ import annotations

import hashlib
import platform
import stat
import sys
from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path

from robustlearn.prospective_recovery_checkpoint import (
    VerificationBinding,
    canonical_digest,
)
from robustlearn.prospective_recovery_journal import (
    ExecutionJournal,
    validate_identity,
)

FINGERPRINT_SCHEMA_VERSION = 1

IGNORED_SOURCE_DIRECTORIES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

IGNORED_SOURCE_SUFFIXES = frozenset(
    {
        ".pyc",
        ".pyo",
    }
)


class FingerprintError(ValueError):
    """Evidence or source cannot be safely fingerprinted."""


@dataclass(frozen=True)
class FileFingerprint:
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class TreeFingerprint:
    sha256: str
    file_count: int
    total_bytes: int


def require_regular_file(path: Path) -> None:
    """Reject symlinks, missing files and special filesystem objects."""
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        raise FingerprintError(f"Missing or inaccessible file: {path}") from error

    if not stat.S_ISREG(mode):
        raise FingerprintError(f"Not a regular file: {path}")


def require_directory(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        raise FingerprintError(f"Missing or inaccessible directory: {path}") from error

    if not stat.S_ISDIR(mode):
        raise FingerprintError(f"Not a regular directory: {path}")


def stat_identity(path: Path) -> tuple[int, ...]:
    metadata = path.stat()

    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def fingerprint_file(
    path: Path,
    *,
    relative_to: Path,
) -> FileFingerprint:
    """Hash actual contents and detect changes during the read."""
    require_regular_file(path)

    before = stat_identity(path)

    with path.open("rb") as stream:
        digest = hashlib.file_digest(
            stream,
            "sha256",
        ).hexdigest()

    require_regular_file(path)

    after = stat_identity(path)

    if before != after:
        raise FingerprintError(f"File changed while fingerprinting: {path}")

    return FileFingerprint(
        relative_path=path.relative_to(relative_to).as_posix(),
        size_bytes=before[2],
        sha256=digest,
    )


def collect_files(
    root: Path,
    *,
    source_tree: bool = False,
) -> tuple[Path, ...]:
    """Collect deterministic file inventory without following symlinks."""
    require_directory(root)

    files: list[Path] = []

    def visit(directory: Path) -> None:
        for path in sorted(directory.iterdir()):
            if path.is_symlink():
                raise FingerprintError(f"Unexpected symlink: {path}")

            if path.is_dir():
                if source_tree and path.name in IGNORED_SOURCE_DIRECTORIES:
                    continue

                visit(path)

            else:
                require_regular_file(path)

                if source_tree and path.suffix in IGNORED_SOURCE_SUFFIXES:
                    continue

                files.append(path)

    visit(root)

    return tuple(sorted(files))


def summarize_files(
    records: tuple[FileFingerprint, ...],
) -> TreeFingerprint:
    """Bind the file inventory, relative paths and complete contents."""
    if not records:
        raise FingerprintError("Empty fingerprint inventory")

    paths = [record.relative_path for record in records]

    if len(paths) != len(set(paths)):
        raise FingerprintError("Duplicate fingerprint path")

    ordered = sorted(
        records,
        key=lambda record: record.relative_path,
    )

    payload = {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "files": [
            {
                "path": record.relative_path,
                "size_bytes": record.size_bytes,
                "sha256": record.sha256,
            }
            for record in ordered
        ],
    }

    return TreeFingerprint(
        sha256=canonical_digest(payload),
        file_count=len(ordered),
        total_bytes=sum(record.size_bytes for record in ordered),
    )


def fingerprint_tree(
    root: Path,
    *,
    source_tree: bool = False,
) -> TreeFingerprint:
    """Fingerprint a directory and reject inventory changes."""
    paths = collect_files(
        root,
        source_tree=source_tree,
    )

    records = tuple(
        fingerprint_file(
            path,
            relative_to=root,
        )
        for path in paths
    )

    if paths != collect_files(
        root,
        source_tree=source_tree,
    ):
        raise FingerprintError(f"File inventory changed: {root}")

    return summarize_files(records)


def fingerprint_execution(
    journal: ExecutionJournal,
    identity: str,
) -> TreeFingerprint:
    """Fingerprint all execution files, including required records."""
    validate_identity(identity)

    require_directory(journal.root)
    require_directory(journal.executions_root)

    root = journal.executions_root / identity

    require_directory(root)

    require_regular_file(root / "final.json")

    return fingerprint_tree(root)


def fingerprint_plan(
    journal: ExecutionJournal,
) -> str:
    """Validate and bind the complete journal plan."""
    require_directory(journal.root)
    require_directory(journal.executions_root)

    journal.verify_plan()

    record = fingerprint_file(
        journal.root / "planned-executions.json",
        relative_to=journal.root,
    )

    return record.sha256


def runtime_identity() -> dict[str, object]:
    """Describe the installed runtime conservatively."""
    packages = sorted(
        (
            distribution.metadata.get("Name", ""),
            distribution.version,
        )
        for distribution in distributions()
    )

    return {
        "python_version": sys.version,
        "python_implementation": (platform.python_implementation()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
    }


def fingerprint_verifier(
    repository_root: Path,
) -> str:
    """Bind production source, assets, configuration and runtime."""
    require_directory(repository_root)

    package_root = repository_root / "robustlearn"

    source_paths = collect_files(
        package_root,
        source_tree=True,
    )

    paths = [
        *source_paths,
        repository_root / "pyproject.toml",
        repository_root / "uv.lock",
    ]

    asset_roots = (
        repository_root / "assets",
        repository_root / "robot_description",
    )

    def asset_inventory() -> tuple[Path, ...]:
        inventory: list[Path] = []

        for root in asset_roots:
            if root.exists() or root.is_symlink():
                inventory.extend(
                    collect_files(
                        root,
                        source_tree=True,
                    )
                )

        return tuple(sorted(inventory))

    asset_paths = asset_inventory()

    paths.extend(asset_paths)

    records = tuple(
        fingerprint_file(
            path,
            relative_to=repository_root,
        )
        for path in sorted(paths)
    )

    if source_paths != collect_files(
        package_root,
        source_tree=True,
    ):
        raise FingerprintError("Production source inventory changed")

    if asset_paths != asset_inventory():
        raise FingerprintError("Asset inventory changed")

    source = summarize_files(records)

    return canonical_digest(
        {
            "schema_version": FINGERPRINT_SCHEMA_VERSION,
            "source_sha256": source.sha256,
            "runtime": runtime_identity(),
        }
    )


def build_binding(
    journal: ExecutionJournal,
    identity: str,
    *,
    verifier_sha256: str,
    plan_sha256: str,
) -> VerificationBinding:
    """Bind an execution checkpoint to evidence and population identity."""
    execution = fingerprint_execution(
        journal,
        identity,
    )

    evidence_sha256 = canonical_digest(
        {
            "schema_version": FINGERPRINT_SCHEMA_VERSION,
            "execution_sha256": execution.sha256,
            "plan_sha256": plan_sha256,
        }
    )

    return VerificationBinding(
        execution_id=identity,
        evidence_sha256=evidence_sha256,
        verifier_sha256=verifier_sha256,
        protocol_sha256=journal.protocol_sha256,
        supplement_sha256=journal.supplement_sha256,
    )
