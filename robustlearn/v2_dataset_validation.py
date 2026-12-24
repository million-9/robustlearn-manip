"""Independent validation of a V2 dataset release candidate."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from robustlearn.v2_demonstration_contract import (
    DEMONSTRATION_DATASET_VERSION,
    DEMONSTRATION_SCHEMA_VERSION,
    V2DemonstrationCandidate,
    canonical_sha256,
    demonstration_contract,
    demonstration_contract_sha256,
    require_sha256,
)
from robustlearn.v2_demonstration_isolation import PhysicalOffsets

SPLITS = ("train", "validation", "test")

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

EXPECTED_PHASES = {
    "align": 534,
    "orient": 985,
    "insert": 21050,
}

METADATA_FILES = {
    "splits.json",
    "demonstration_contract.json",
    "provenance.json",
    "statistics.json",
}

CANDIDATE_FIELDS = {
    "accepted_for_training",
    "candidate",
    "candidate_index",
    "candidate_sha256",
    "demonstration_contract_sha256",
    "evidence_schema_version",
    "interval_index",
    "plan_sha256",
    "query_index",
    "scenario_id",
}


class V2DatasetValidationError(ValueError):
    """Invalid exported V2 dataset."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise V2DatasetValidationError(message)


def reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        require(
            key not in result,
            f"Duplicate JSON key: {key}",
        )
        result[key] = value

    return result


def reject_nonfinite(value: str) -> None:
    raise V2DatasetValidationError(f"Nonfinite JSON constant: {value}")


def read_json(path: Path) -> dict[str, Any]:
    require(
        path.is_file() and not path.is_symlink(),
        f"Invalid dataset file: {path}",
    )

    payload = json.loads(
        path.read_text(),
        object_pairs_hook=reject_duplicate_keys,
        parse_constant=reject_nonfinite,
    )

    require(
        isinstance(payload, dict),
        f"Expected JSON mapping: {path}",
    )

    return dict(payload)


def file_digest(path: Path) -> str:
    require(
        path.is_file() and not path.is_symlink(),
        f"Invalid dataset file: {path}",
    )

    with path.open("rb") as stream:
        return hashlib.file_digest(
            stream,
            "sha256",
        ).hexdigest()


def validate_inventory(
    root: Path,
    expected_files: set[str],
) -> None:
    require(
        root.is_dir() and not root.is_symlink(),
        "Invalid dataset root",
    )

    files: set[str] = set()
    directories: set[str] = set()

    for path in root.rglob("*"):
        require(
            not path.is_symlink(),
            f"Dataset symlink rejected: {path}",
        )

        relative = path.relative_to(root).as_posix()

        if path.is_file():
            files.add(relative)
        elif path.is_dir():
            directories.add(relative)
        else:
            raise V2DatasetValidationError(f"Unsupported filesystem entry: {path}")

    require(
        files == expected_files,
        "Unexpected dataset file inventory",
    )

    require(
        directories == {"episodes"},
        "Unexpected dataset directory inventory",
    )


def restore_candidate(
    payload: dict[str, Any],
) -> V2DemonstrationCandidate:
    require(
        set(payload) == set(V2DemonstrationCandidate.__dataclass_fields__),
        "Unexpected structural candidate fields",
    )

    fields = dict(payload)

    for name in (
        "observation",
        "residual_action_rad",
        "requested_absolute_target_rad",
        "screening_reasons",
    ):
        require(
            isinstance(fields[name], list),
            f"Invalid serialized candidate field: {name}",
        )

        fields[name] = tuple(fields[name])

    return V2DemonstrationCandidate(**fields)


def validate_episode_payload(
    episode: dict[str, Any],
    row: dict[str, Any],
    split: str,
    plan_sha256: str,
) -> tuple[set[str], Counter[str]]:
    """Check exported episode semantics independently of the exporter."""

    require(
        split in SPLITS,
        "Invalid split",
    )

    scenario_id = row["scenario_id"]

    require(
        isinstance(scenario_id, str)
        and bool(
            re.fullmatch(
                r"v2-production-[A-Za-z0-9_-]+",
                scenario_id,
            )
        ),
        "Invalid production episode identity",
    )

    for field in (
        "scenario_id",
        "domain",
        "condition",
        "environment_seed",
        "physical_offsets",
        "source_manifest_sha256",
        "candidate_count",
    ):
        require(
            episode[field] == row[field],
            f"Episode provenance mismatch: {field}",
        )

    require_sha256(
        episode["source_manifest_sha256"],
        "source manifest",
    )

    require_sha256(
        episode["source_final_sha256"],
        "source final record",
    )

    require(
        episode["export_schema_version"] == "v2_dataset_export_1"
        and episode["dataset_version"] == DEMONSTRATION_DATASET_VERSION
        and episode["source_candidate_schema"] == DEMONSTRATION_SCHEMA_VERSION,
        "Unsupported episode schema",
    )

    contract_sha256 = demonstration_contract_sha256()

    require(
        episode["plan_sha256"] == plan_sha256
        and episode["demonstration_contract_sha256"] == contract_sha256,
        "Episode contract or plan mismatch",
    )

    require(
        episode["split"] == split,
        "Episode split mismatch",
    )

    require(
        episode["dataset_accepted"] is False and episode["source_outcome"] == "strict_success",
        "Invalid release-candidate eligibility state",
    )

    records = episode["candidate_payloads"]

    require(
        isinstance(records, list) and len(records) > 0 and len(records) == row["candidate_count"],
        "Episode candidate count mismatch",
    )

    identities: set[str] = set()
    phases: Counter[str] = Counter()

    previous_step = -1
    previous_query = -1
    previous_interval = -1

    for index, record in enumerate(records):
        require(
            isinstance(record, dict) and set(record) == CANDIDATE_FIELDS,
            "Unexpected candidate envelope",
        )

        require(
            record["scenario_id"] == scenario_id
            and record["plan_sha256"] == plan_sha256
            and record["demonstration_contract_sha256"] == contract_sha256,
            "Candidate provenance mismatch",
        )

        require(
            type(record["candidate_index"]) is int and record["candidate_index"] == index,
            "Candidate index mismatch",
        )

        require(
            record["accepted_for_training"] is False,
            "Unexpected source acceptance flag",
        )

        candidate = restore_candidate(record["candidate"])

        candidate_sha256 = require_sha256(
            record["candidate_sha256"],
            "candidate",
        )

        require(
            canonical_sha256(record["candidate"]) == candidate_sha256 == candidate.sha256(),
            "Candidate digest mismatch",
        )

        require(
            candidate_sha256 not in identities,
            "Duplicate candidate identity",
        )

        require(
            candidate.episode_id == scenario_id,
            "Candidate episode mismatch",
        )

        require(
            type(record["interval_index"]) is int
            and record["interval_index"] == candidate.interval_index
            and candidate.interval_index > previous_interval,
            "Candidate interval mismatch",
        )

        require(
            type(record["query_index"]) is int and record["query_index"] > previous_query,
            "Candidate query ordering mismatch",
        )

        require(
            candidate.decision_physics_step > previous_step,
            "Candidate physics timestamp ordering mismatch",
        )

        require(
            candidate.expert_phase in EXPECTED_PHASES,
            "Unsupported expert phase",
        )

        identities.add(candidate_sha256)

        phases[candidate.expert_phase] += 1

        previous_step = candidate.decision_physics_step
        previous_interval = candidate.interval_index
        previous_query = record["query_index"]

    require(
        dict(phases) == episode["expert_phase_counts"],
        "Episode phase statistics mismatch",
    )

    return identities, phases


def validate_release_candidate(
    root: Path,
    *,
    expected_dataset_sha256: str,
    expected_split_sha256: str,
) -> dict[str, Any]:
    """Validate a standalone export using externally supplied fingerprints."""

    require_sha256(
        expected_dataset_sha256,
        "expected dataset",
    )

    require_sha256(
        expected_split_sha256,
        "expected split",
    )

    require(
        root.is_dir() and not root.is_symlink(),
        "Invalid dataset root",
    )

    manifest_path = root / "dataset_manifest.json"

    manifest = read_json(manifest_path)

    require(
        manifest["dataset_sha256"] == expected_dataset_sha256,
        "External dataset fingerprint mismatch",
    )

    require(
        manifest["status"] == "RELEASE_CANDIDATE"
        and manifest["dataset_accepted"] is False
        and manifest["normalization_fitted"] is False,
        "Unexpected dataset acceptance state",
    )

    require(
        manifest["dataset_version"] == DEMONSTRATION_DATASET_VERSION
        and manifest["export_schema_version"] == "v2_dataset_export_1"
        and manifest["source_candidate_schema"] == DEMONSTRATION_SCHEMA_VERSION,
        "Unsupported dataset export schema",
    )

    require(
        manifest["observation_dimension"] == 33
        and manifest["action_dimension"] == 7
        and manifest["observation_dtype"] == "float32"
        and manifest["physical_action_dtype"] == "float64"
        and manifest["action_mode"] == "residual",
        "Dataset observation or action contract mismatch",
    )

    require(
        manifest["demonstration_contract_sha256"] == demonstration_contract_sha256(),
        "Dataset demonstration contract mismatch",
    )

    require(
        manifest["episode_count"] == 350 and manifest["candidate_count"] == 22569,
        "Unexpected dataset population",
    )

    split_path = root / "splits.json"

    require(
        file_digest(split_path) == expected_split_sha256 == manifest["frozen_split_sha256"],
        "External split fingerprint mismatch",
    )

    split_manifest = read_json(split_path)

    require(
        split_manifest["split_frozen"] is True
        and split_manifest["status"] == "frozen_episode_assignment"
        and split_manifest["original_isolation_contract_passed"] is True
        and split_manifest["dataset_accepted"] is False,
        "Invalid frozen split state",
    )

    require(
        split_manifest["protected_population_overlap"] is False
        and split_manifest["pilot_population_overlap"] is False,
        "Invalid frozen split isolation declaration",
    )

    require(
        set(split_manifest["splits"]) == set(SPLITS),
        "Unexpected split population",
    )

    plan_sha256 = require_sha256(
        split_manifest["plan_sha256"],
        "production plan",
    )

    require(
        plan_sha256 == manifest["production_plan_sha256"],
        "Dataset production plan mismatch",
    )

    expected_episode_files: set[str] = set()
    scenario_ids: set[str] = set()
    seeds: set[int] = set()
    offsets: list[PhysicalOffsets] = []

    for split in SPLITS:
        rows = split_manifest["splits"][split]

        require(
            len(rows) == EPISODE_COUNTS[split],
            "Unexpected split episode count",
        )

        for row in rows:
            scenario_id = row["scenario_id"]

            require(
                isinstance(scenario_id, str)
                and bool(
                    re.fullmatch(
                        r"v2-production-[A-Za-z0-9_-]+",
                        scenario_id,
                    )
                ),
                "Invalid split scenario identity",
            )

            require(
                scenario_id not in scenario_ids,
                "Duplicate split scenario identity",
            )

            seed = row["environment_seed"]

            require(
                type(seed) is int and seed >= 0 and seed not in seeds,
                "Duplicate or invalid environment seed",
            )

            scenario_ids.add(scenario_id)
            seeds.add(seed)

            offsets.append(PhysicalOffsets(*row["physical_offsets"]))

            expected_episode_files.add(f"episodes/{scenario_id}.json")

    for left, right in itertools.combinations(offsets, 2):
        require(
            not left.overlaps(right),
            "Overlapping physical configurations",
        )

    require(
        set(manifest["episode_sha256"]) == expected_episode_files,
        "Episode checksum registry mismatch",
    )

    require(
        set(manifest["artifact_sha256"]) == METADATA_FILES,
        "Metadata checksum registry mismatch",
    )

    content_hashes = {
        **manifest["episode_sha256"],
        **manifest["artifact_sha256"],
    }

    require(
        canonical_sha256(content_hashes) == expected_dataset_sha256,
        "Reconstructed dataset fingerprint mismatch",
    )

    expected_integrity = {
        **content_hashes,
        "dataset_manifest.json": file_digest(manifest_path),
    }

    expected_files = set(expected_integrity) | {"integrity-manifest.json"}

    validate_inventory(root, expected_files)

    integrity = read_json(root / "integrity-manifest.json")

    require(
        integrity["export_schema_version"] == "v2_dataset_export_1"
        and integrity["dataset_accepted"] is False
        and integrity["files"] == expected_integrity
        and integrity["file_count"] == len(expected_integrity),
        "Integrity manifest mismatch",
    )

    for relative, expected in expected_integrity.items():
        require_sha256(expected, relative)

        require(
            file_digest(root / relative) == expected,
            f"Dataset file digest mismatch: {relative}",
        )

    require(
        read_json(root / "demonstration_contract.json") == demonstration_contract(),
        "Serialized demonstration contract mismatch",
    )

    provenance = read_json(root / "provenance.json")

    require(
        provenance["production_plan_sha256"] == plan_sha256
        and provenance["frozen_split_sha256"] == expected_split_sha256
        and provenance["source_collection_type"] == "official_production_only"
        and provenance["source_evidence_modified"] is False
        and provenance["source_candidate_acceptance_flags_modified"] is False,
        "Dataset source provenance mismatch",
    )

    require_sha256(
        provenance["export_implementation_sha256"],
        "export implementation",
    )

    require_sha256(
        provenance["export_approval_sha256"],
        "export approval",
    )

    for name, value in provenance["source_reports"].items():
        require_sha256(value, name)

    identities: set[str] = set()
    phase_counts: Counter[str] = Counter()
    candidate_counts: Counter[str] = Counter()

    for split in SPLITS:
        for row in split_manifest["splits"][split]:
            episode = read_json(root / "episodes" / f"{row['scenario_id']}.json")

            episode_hashes, phases = validate_episode_payload(
                episode,
                row,
                split,
                plan_sha256,
            )

            require(
                identities.isdisjoint(episode_hashes),
                "Duplicate candidate across dataset episodes",
            )

            identities.update(episode_hashes)
            phase_counts.update(phases)

            candidate_counts[split] += len(episode_hashes)

    require(
        len(identities) == 22569,
        "Dataset candidate identity population mismatch",
    )

    require(
        dict(candidate_counts) == CANDIDATE_COUNTS,
        "Dataset split candidate counts mismatch",
    )

    require(
        dict(phase_counts) == EXPECTED_PHASES,
        "Dataset expert phase distribution mismatch",
    )

    statistics = read_json(root / "statistics.json")

    require(
        statistics
        == {
            "episode_counts": EPISODE_COUNTS,
            "candidate_counts": dict(candidate_counts),
            "expert_phase_counts": dict(phase_counts),
            "unique_candidate_identities": 22569,
        },
        "Dataset statistics mismatch",
    )

    return {
        "dataset_sha256": expected_dataset_sha256,
        "split_sha256": expected_split_sha256,
        "verified_episodes": len(scenario_ids),
        "verified_candidates": len(identities),
        "verified_files": len(expected_files),
        "candidate_counts": dict(candidate_counts),
        "expert_phase_counts": dict(phase_counts),
        "physical_configuration_overlap": 0,
        "external_source_files_required": False,
        "dataset_accepted": False,
        "normalization_fitted": False,
    }
