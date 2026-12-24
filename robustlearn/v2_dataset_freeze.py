"""Immutable release packaging for the qualified V2 demonstration dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from robustlearn.v2_dataset_validation import (
    file_digest,
    read_json,
)
from robustlearn.v2_demonstration_contract import (
    canonical_sha256,
    demonstration_contract_sha256,
    require_sha256,
)
from robustlearn.v2_normalization_validation import (
    load_verified_normalization,
)

RELEASE_SCHEMA_VERSION = "v2_dataset_release_1"

EPISODE_COUNTS = {
    "train": 245,
    "validation": 53,
    "test": 52,
}

CANDIDATE_COUNTS = {
    "train": 15779,
    "validation": 3425,
    "test": 3365,
}

EVIDENCE_FILES = (
    "production-collection-report.json",
    "production-independent-audit.json",
    "production-suitability-report.json",
    "physical-proximity-audit.json",
    "issue140-domain-decision.json",
    "export-approval.json",
    "normalization-audit.json",
    "normalization-verification.json",
    "revalidated-authorization.json",
)

MANIFEST_NAME = "dataset_manifest.json"
INTEGRITY_NAME = "integrity-manifest.json"


class V2ReleaseError(ValueError):
    """Invalid final release package."""


def _write_json(path: Path, payload: object) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

        file.write("\n")


def snapshot_release(root: Path) -> dict[str, str]:
    """Inventory a regular-file tree without following symbolic links."""

    if root.is_symlink() or not root.is_dir():
        raise V2ReleaseError("Invalid release root")

    files: dict[str, str] = {}
    directories: set[str] = set()

    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()

        if path.is_symlink():
            raise V2ReleaseError(f"Symbolic link in release: {relative}")

        if path.is_dir():
            directories.add(relative)
        elif path.is_file():
            files[relative] = file_digest(path)
        else:
            raise V2ReleaseError(f"Unsupported filesystem entry: {relative}")

    expected_directories = {
        parent.as_posix()
        for filename in files
        for parent in Path(filename).parents
        if parent.as_posix() != "."
    }

    if directories != expected_directories:
        raise V2ReleaseError("Unexpected empty release directory")

    return files


def _build_admission(
    content: Path,
    dataset_sha256: str,
    split_sha256: str,
) -> dict[str, object]:
    """Record every admitted candidate without modifying source flags."""

    episode_counts = dict.fromkeys(EPISODE_COUNTS, 0)
    candidate_counts = dict.fromkeys(CANDIDATE_COUNTS, 0)

    admitted: dict[str, object] = {}
    identities: set[str] = set()

    for path in sorted((content / "episodes").glob("*.json")):
        episode: Any = read_json(path)

        scenario_id = episode["scenario_id"]
        split = episode["split"]

        if scenario_id != path.stem:
            raise V2ReleaseError("Episode identity mismatch")

        if scenario_id in admitted or split not in EPISODE_COUNTS:
            raise V2ReleaseError("Invalid episode assignment")

        if episode["source_outcome"] != "strict_success":
            raise V2ReleaseError("Unsupported episode outcome")

        candidate_hashes: list[str] = []

        for envelope in episode["candidate_payloads"]:
            if envelope["accepted_for_training"] is not False:
                raise V2ReleaseError("Source candidate acceptance flag changed")

            digest = require_sha256(
                envelope["candidate_sha256"],
                "candidate",
            )

            if digest in identities:
                raise V2ReleaseError("Duplicate admitted candidate")

            identities.add(digest)
            candidate_hashes.append(digest)

        if len(candidate_hashes) != episode["candidate_count"]:
            raise V2ReleaseError("Candidate population mismatch")

        episode_counts[split] += 1
        candidate_counts[split] += len(candidate_hashes)

        admitted[scenario_id] = {
            "split": split,
            "candidate_sha256": candidate_hashes,
        }

    if episode_counts != EPISODE_COUNTS:
        raise V2ReleaseError("Admission episode counts differ")

    if candidate_counts != CANDIDATE_COUNTS:
        raise V2ReleaseError("Admission candidate counts differ")

    return {
        "admission_version": "v2_candidate_admission_1",
        "dataset_version": "v2.0",
        "source_dataset_sha256": dataset_sha256,
        "split_sha256": split_sha256,
        "admission_scope": "qualified_simulation_demonstrations",
        "source_candidate_acceptance_flags_modified": False,
        "row_level_random_splitting": False,
        "episode_counts": episode_counts,
        "candidate_counts": candidate_counts,
        "admitted_episode_count": len(admitted),
        "admitted_candidate_count": len(identities),
        "episodes": admitted,
    }


def _manifest_payload(
    files: dict[str, str],
    *,
    dataset_sha256: str,
    split_sha256: str,
    normalization_sha256: str,
    plan_sha256: str,
) -> dict[str, object]:
    """Describe the release without a self-referential digest."""

    return {
        "release_schema_version": RELEASE_SCHEMA_VERSION,
        "dataset_version": "v2.0",
        "status": "FROZEN",
        "dataset_accepted": True,
        "acceptance_scope": "supported_simulation_domains_only",
        "content_directory": "content",
        "source_dataset_sha256": dataset_sha256,
        "frozen_split_sha256": split_sha256,
        "normalization_sha256": normalization_sha256,
        "production_plan_sha256": plan_sha256,
        "demonstration_contract_sha256": (demonstration_contract_sha256()),
        "episode_count": 350,
        "candidate_count": 22569,
        "episode_counts_by_split": EPISODE_COUNTS,
        "candidate_counts_by_split": CANDIDATE_COUNTS,
        "observation_dimension": 33,
        "action_dimension": 7,
        "observation_dtype": "float32",
        "physical_action_dtype": "float64",
        "action_mode": "residual",
        "normalization_fitted": True,
        "normalization_fit_split": "train",
        "evaluation_scope": "heldout_within_distribution",
        "supported_recovery_regime": "unloaded_approach",
        "source_candidate_acceptance_flags_modified": False,
        "model_training_authorized": False,
        "model_training_performed": False,
        "hardware_validation_established": False,
        "learner_generalization_established": False,
        "ci_validation_at_release_preparation": "pending",
        "limitations": [
            "Demonstration decisions are temporally correlated.",
            "Expert phase coverage is insertion dominated.",
            "Exact historical nominal configurations are excluded.",
            "Near-nominal configurations are represented.",
            "Held-out splits do not establish OOD generalization.",
            "Loaded-contact recovery is not supported.",
            "Learner-visited demonstrations are not included.",
            "Real-hardware safety is not established.",
        ],
        "file_sha256": files,
    }


def build_frozen_release(
    source: Path,
    normalization_path: Path,
    evidence: dict[str, Path],
    output: Path,
    *,
    expected_dataset_sha256: str,
    expected_split_sha256: str,
    expected_normalization_sha256: str,
    expected_plan_sha256: str,
) -> str:
    """Construct a staged frozen package from verified release inputs."""

    if output.exists() or output.is_symlink():
        raise V2ReleaseError("Release destination already exists")

    if set(evidence) != set(EVIDENCE_FILES):
        raise V2ReleaseError("Unexpected release evidence population")

    load_verified_normalization(
        source,
        normalization_path,
        expected_dataset_sha256=expected_dataset_sha256,
        expected_split_sha256=expected_split_sha256,
        expected_normalization_sha256=expected_normalization_sha256,
    )

    source_manifest: Any = read_json(source / MANIFEST_NAME)

    if source_manifest["production_plan_sha256"] != expected_plan_sha256:
        raise V2ReleaseError("Source production plan mismatch")

    output.mkdir(exist_ok=False)

    shutil.copytree(
        source,
        output / "content",
    )

    shutil.copyfile(
        normalization_path,
        output / "normalization.json",
    )

    evidence_root = output / "evidence"
    evidence_root.mkdir()

    for name in EVIDENCE_FILES:
        path = evidence[name]

        if not path.is_file() or path.is_symlink():
            raise V2ReleaseError(f"Invalid evidence input: {name}")

        shutil.copyfile(
            path,
            evidence_root / name,
        )

    admission = _build_admission(
        output / "content",
        expected_dataset_sha256,
        expected_split_sha256,
    )

    _write_json(
        output / "admission.json",
        admission,
    )

    files = snapshot_release(output)

    manifest = _manifest_payload(
        files,
        dataset_sha256=expected_dataset_sha256,
        split_sha256=expected_split_sha256,
        normalization_sha256=expected_normalization_sha256,
        plan_sha256=expected_plan_sha256,
    )

    release_sha256 = canonical_sha256(manifest)

    manifest["release_sha256"] = release_sha256

    _write_json(
        output / MANIFEST_NAME,
        manifest,
    )

    _write_json(
        output / INTEGRITY_NAME,
        {
            "release_schema_version": RELEASE_SCHEMA_VERSION,
            "release_sha256": release_sha256,
            "files": snapshot_release(output),
        },
    )

    return release_sha256


def validate_frozen_release(
    root: Path,
    *,
    expected_release_sha256: str,
    expected_dataset_sha256: str,
    expected_split_sha256: str,
    expected_normalization_sha256: str,
    expected_plan_sha256: str,
) -> dict[str, object]:
    """Validate a self-contained release against externally pinned digests."""

    require_sha256(
        expected_release_sha256,
        "frozen release",
    )

    if root.is_symlink() or not root.is_dir():
        raise V2ReleaseError("Invalid release root")

    manifest: Any = read_json(root / MANIFEST_NAME)

    if manifest["release_sha256"] != expected_release_sha256:
        raise V2ReleaseError("External release fingerprint mismatch")

    payload = dict(manifest)
    payload.pop("release_sha256")

    if canonical_sha256(payload) != expected_release_sha256:
        raise V2ReleaseError("Release manifest fingerprint mismatch")

    actual_files = snapshot_release(root)

    content_files = {
        filename.removeprefix("content/"): digest
        for filename, digest in actual_files.items()
        if filename.startswith("content/")
    }

    if len(content_files) != 356:
        raise V2ReleaseError("Unexpected original content inventory")

    expected_paths = {
        MANIFEST_NAME,
        INTEGRITY_NAME,
        "normalization.json",
        "admission.json",
        *(f"evidence/{name}" for name in EVIDENCE_FILES),
        *(f"content/{name}" for name in content_files),
    }

    if set(actual_files) != expected_paths:
        raise V2ReleaseError("Unexpected release file inventory")

    content_hashes = {
        name: digest
        for name, digest in actual_files.items()
        if name not in {MANIFEST_NAME, INTEGRITY_NAME}
    }

    expected_payload = _manifest_payload(
        content_hashes,
        dataset_sha256=expected_dataset_sha256,
        split_sha256=expected_split_sha256,
        normalization_sha256=expected_normalization_sha256,
        plan_sha256=expected_plan_sha256,
    )

    if canonical_sha256(expected_payload) != expected_release_sha256:
        raise V2ReleaseError("Release contents or metadata mismatch")

    expected_integrity = {
        "release_schema_version": RELEASE_SCHEMA_VERSION,
        "release_sha256": expected_release_sha256,
        "files": {name: digest for name, digest in actual_files.items() if name != INTEGRITY_NAME},
    }

    if read_json(root / INTEGRITY_NAME) != expected_integrity:
        raise V2ReleaseError("Release integrity manifest mismatch")

    content = root / "content"

    load_verified_normalization(
        content,
        root / "normalization.json",
        expected_dataset_sha256=expected_dataset_sha256,
        expected_split_sha256=expected_split_sha256,
        expected_normalization_sha256=expected_normalization_sha256,
    )

    source_manifest: Any = read_json(content / MANIFEST_NAME)

    if source_manifest["production_plan_sha256"] != expected_plan_sha256:
        raise V2ReleaseError("Source production plan mismatch")

    admission = _build_admission(
        content,
        expected_dataset_sha256,
        expected_split_sha256,
    )

    if canonical_sha256(read_json(root / "admission.json")) != canonical_sha256(admission):
        raise V2ReleaseError("Release admission record mismatch")

    evidence = root / "evidence"

    approval: Any = read_json(evidence / "export-approval.json")

    if (
        approval["export_preparation_authorized"] is not True
        or approval["loaded_contact_training_supported"] is not False
        or approval["official_episodes"] != 350
        or approval["verified_candidates"] != 22569
        or approval["production_plan_sha256"] != expected_plan_sha256
        or approval["frozen_split_sha256"] != expected_split_sha256
    ):
        raise V2ReleaseError("Scientific export approval mismatch")

    normalization_report: Any = read_json(evidence / "normalization-verification.json")

    if (
        normalization_report["normalization_artifact_verification_passed"] is not True
        or normalization_report["dataset_sha256"] != expected_dataset_sha256
        or normalization_report["split_sha256"] != expected_split_sha256
        or normalization_report["normalization_sha256"] != expected_normalization_sha256
        or normalization_report["training_samples"] != 15779
    ):
        raise V2ReleaseError("Normalization evidence mismatch")

    return {
        "release_sha256": expected_release_sha256,
        "source_dataset_sha256": expected_dataset_sha256,
        "frozen_split_sha256": expected_split_sha256,
        "normalization_sha256": expected_normalization_sha256,
        "episode_count": 350,
        "admitted_candidate_count": 22569,
        "verified_files": len(actual_files),
        "verified_original_content_files": len(content_files),
        "dataset_accepted": True,
        "acceptance_scope": "supported_simulation_domains_only",
        "model_training_authorized": False,
        "release_integrity_passed": True,
        "external_raw_simulation_files_required": False,
    }
