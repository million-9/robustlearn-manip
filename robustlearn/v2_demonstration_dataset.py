"""Deterministic, provenance-preserving V2 demonstration export."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery_parallel import (
    validate_worker_count,
    validate_worker_environment,
)
from robustlearn.v2_demonstration_contract import (
    DEMONSTRATION_DATASET_VERSION,
    DEMONSTRATION_SCHEMA_VERSION,
    V2DemonstrationCandidate,
    canonical_sha256,
    demonstration_contract,
    demonstration_contract_sha256,
    require_sha256,
)
from robustlearn.v2_demonstration_validation import verify_manifest

EXPORT_SCHEMA_VERSION = "v2_dataset_export_1"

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

EXPECTED_EPISODES = 350
EXPECTED_CANDIDATES = 22569

ExportTask = tuple[
    Path,
    Path,
    dict[str, Any],
    str,
    str,
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def file_digest(path: Path) -> str:
    """Hash a regular file without following a file symlink."""

    require(
        path.is_file() and not path.is_symlink(),
        f"Missing or invalid file: {path}",
    )

    with path.open("rb") as stream:
        return hashlib.file_digest(
            stream,
            "sha256",
        ).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Read a required JSON mapping."""

    require(
        path.is_file() and not path.is_symlink(),
        f"Invalid JSON source: {path}",
    )

    payload = json.loads(path.read_text())

    require(
        isinstance(payload, dict),
        f"Expected JSON mapping: {path}",
    )

    return dict(payload)


def write_json(path: Path, payload: object) -> None:
    """Write deterministic JSON without replacing existing files."""

    encoded = (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    )

    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


def parse_candidate(
    payload: dict[str, Any],
) -> V2DemonstrationCandidate:
    """Restore the immutable structural candidate from JSON."""

    require(
        set(payload) == set(V2DemonstrationCandidate.__dataclass_fields__),
        "Unexpected candidate fields",
    )

    values = dict(payload)

    for name in (
        "observation",
        "residual_action_rad",
        "requested_absolute_target_rad",
        "screening_reasons",
    ):
        require(
            isinstance(values[name], list),
            f"Expected serialized list: {name}",
        )

        values[name] = tuple(values[name])

    candidate = V2DemonstrationCandidate(**values)

    require(
        candidate.sha256() == canonical_sha256(payload),
        "Candidate changed during structural reconstruction",
    )

    return candidate


def checked_scenario_id(value: object) -> str:
    require(
        isinstance(value, str),
        "Invalid scenario identity type",
    )

    if not isinstance(value, str):
        raise ValueError("Invalid scenario identity")

    require(
        bool(
            re.fullmatch(
                r"v2-production-[A-Za-z0-9_-]+",
                value,
            )
        ),
        "Nonproduction or invalid scenario identity",
    )

    return value


def export_episode(task: ExportTask) -> dict[str, Any]:
    """Verify a source episode and export its exact candidate payloads."""

    collection, output, row, split, plan_sha256 = task

    scenario_id = checked_scenario_id(row["scenario_id"])

    source = collection / "episodes" / scenario_id

    require(
        source.is_dir() and not source.is_symlink(),
        "Invalid source episode directory",
    )

    manifest_path = source / "integrity-manifest.json"

    manifest_sha256 = file_digest(manifest_path)

    require(
        manifest_sha256 == row["source_manifest_sha256"],
        "Source manifest fingerprint mismatch",
    )

    verify_manifest(source)

    final = read_json(source / "final.json")

    require(
        final["scenario_id"] == scenario_id,
        "Source final identity mismatch",
    )

    require(
        final["plan_sha256"] == plan_sha256,
        "Source final plan mismatch",
    )

    require(
        final["evidence_complete"] is True
        and final["reset_verified"] is True
        and final["dataset_accepted"] is False,
        "Source episode eligibility state mismatch",
    )

    require(
        final["record"]["outcome"] == "strict_success",
        "Source episode did not strictly succeed",
    )

    scenario = final["record"]["scenario"]

    require(
        scenario["scenario_id"] == scenario_id
        and scenario["environment_seed"] == row["environment_seed"]
        and scenario["condition"] == row["condition"],
        "Source scenario provenance mismatch",
    )

    require(
        [
            scenario["x_m"],
            scenario["y_m"],
            scenario["yaw_rad"],
        ]
        == row["physical_offsets"],
        "Source physical configuration mismatch",
    )

    candidate_root = source / "candidates"

    require(
        candidate_root.is_dir() and not candidate_root.is_symlink(),
        "Invalid candidate directory",
    )

    paths = sorted(candidate_root.iterdir())

    require(
        len(paths) == final["candidate_count"] == row["candidate_count"],
        "Source candidate count mismatch",
    )

    records: list[dict[str, Any]] = []
    hashes: list[str] = []
    phases: Counter[str] = Counter()

    previous_step = -1
    previous_query = -1
    previous_interval = -1

    contract_sha256 = demonstration_contract_sha256()

    for index, path in enumerate(paths):
        require(
            path.name == f"{index:06d}.json",
            "Source candidate order mismatch",
        )

        item = read_json(path)

        require(
            item["scenario_id"] == scenario_id
            and item["plan_sha256"] == plan_sha256
            and item["candidate_index"] == index,
            "Source candidate identity mismatch",
        )

        require(
            item["accepted_for_training"] is False,
            "Unexpected source acceptance flag",
        )

        require(
            item["demonstration_contract_sha256"] == contract_sha256,
            "Source candidate contract mismatch",
        )

        candidate = parse_candidate(item["candidate"])

        candidate_sha256 = require_sha256(
            item["candidate_sha256"],
            "candidate",
        )

        require(
            candidate.sha256() == candidate_sha256,
            "Source candidate fingerprint mismatch",
        )

        require(
            candidate.episode_id == scenario_id,
            "Candidate episode identity mismatch",
        )

        require(
            candidate.interval_index == item["interval_index"],
            "Candidate interval identity mismatch",
        )

        query_index = item["query_index"]

        require(
            type(query_index) is int and query_index > previous_query,
            "Candidate query ordering mismatch",
        )

        require(
            candidate.interval_index > previous_interval,
            "Candidate interval ordering mismatch",
        )

        require(
            candidate.decision_physics_step > previous_step,
            "Candidate physics timestamp ordering mismatch",
        )

        require(
            candidate.expert_phase
            in {
                "align",
                "orient",
                "insert",
            },
            "Unsupported expert phase",
        )

        query = read_json(source / "queries" / f"{query_index:06d}.json")

        require(
            query["scenario_id"] == scenario_id
            and query["query_index"] == query_index
            and query["physics_step"] == candidate.decision_physics_step,
            "Source query correspondence mismatch",
        )

        require(
            query["has_candidate"] is True and query["accepted_for_training"] is False,
            "Unexpected source query eligibility state",
        )

        require(
            query["label"]["expert_phase"] == candidate.expert_phase,
            "Expert phase correspondence mismatch",
        )

        hashes.append(candidate_sha256)
        records.append(item)
        phases[candidate.expert_phase] += 1

        previous_step = candidate.decision_physics_step
        previous_query = query_index
        previous_interval = candidate.interval_index

    require(
        len(hashes) == len(set(hashes)),
        "Duplicate source candidate fingerprint",
    )

    require(
        hashes == final["candidate_sha256"],
        "Final candidate registry mismatch",
    )

    require(
        set(hashes) == set(final["execution_verified_candidate_sha256"]),
        "Independent execution candidate registry mismatch",
    )

    payload = {
        "export_schema_version": EXPORT_SCHEMA_VERSION,
        "dataset_version": DEMONSTRATION_DATASET_VERSION,
        "source_candidate_schema": DEMONSTRATION_SCHEMA_VERSION,
        "demonstration_contract_sha256": contract_sha256,
        "plan_sha256": plan_sha256,
        "scenario_id": scenario_id,
        "domain": row["domain"],
        "condition": row["condition"],
        "environment_seed": row["environment_seed"],
        "physical_offsets": row["physical_offsets"],
        "source_manifest_sha256": manifest_sha256,
        "source_final_sha256": file_digest(source / "final.json"),
        "split": split,
        "candidate_count": len(records),
        "expert_phase_counts": dict(phases),
        "source_outcome": "strict_success",
        "candidate_payloads": records,
        "dataset_accepted": False,
    }

    destination = output / "episodes" / f"{scenario_id}.json"

    write_json(destination, payload)

    restored = read_json(destination)

    require(
        restored == payload,
        "Exported episode serialization changed its contents",
    )

    return {
        "scenario_id": scenario_id,
        "split": split,
        "candidate_count": len(records),
        "expert_phase_counts": dict(phases),
        "episode_sha256": file_digest(destination),
        "source_manifest_sha256": manifest_sha256,
        "candidate_hashes": hashes,
    }


def export_dataset(
    collection: Path,
    frozen_split_path: Path,
    expected_split_sha256: str,
    approval_path: Path,
    output: Path,
    *,
    workers: int = 6,
) -> dict[str, Any]:
    """Export a release candidate without accepting it for training."""

    validate_worker_count(workers)
    validate_worker_environment()

    require(
        file_digest(frozen_split_path) == expected_split_sha256,
        "Frozen split fingerprint mismatch",
    )

    split_manifest = read_json(frozen_split_path)
    approval = read_json(approval_path)

    require(
        split_manifest["status"] == "frozen_episode_assignment"
        and split_manifest["split_frozen"] is True
        and split_manifest["dataset_accepted"] is False
        and split_manifest["original_isolation_contract_passed"] is True,
        "Dataset export requires a qualified frozen split",
    )

    require(
        approval["export_preparation_authorized"] is True
        and approval["final_dataset_acceptance"] is False
        and approval["frozen_split_sha256"] == expected_split_sha256,
        "Dataset export approval mismatch",
    )

    plan_sha256 = require_sha256(
        split_manifest["plan_sha256"],
        "production plan",
    )

    require(
        approval["production_plan_sha256"] == plan_sha256,
        "Approved production plan mismatch",
    )

    require(
        approval["demonstration_contract_sha256"] == demonstration_contract_sha256(),
        "Approved demonstration contract mismatch",
    )

    require(
        set(split_manifest["splits"]) == set(SPLITS),
        "Unexpected dataset split registry",
    )

    output = output.resolve()
    collection = collection.resolve(strict=True)

    require(
        not output.is_relative_to(collection),
        "Export would enter immutable source collection",
    )

    require(
        not output.exists(),
        "Export destination already exists",
    )

    tasks: list[ExportTask] = []
    identities: set[str] = set()

    for split in SPLITS:
        rows = split_manifest["splits"][split]

        require(
            len(rows) == EPISODE_COUNTS[split],
            "Unexpected split episode count",
        )

        require(
            sum(row["candidate_count"] for row in rows) == CANDIDATE_COUNTS[split],
            "Unexpected split candidate count",
        )

        for row in sorted(
            rows,
            key=lambda value: value["scenario_id"],
        ):
            scenario_id = checked_scenario_id(row["scenario_id"])

            require(
                scenario_id not in identities,
                "Duplicate dataset episode identity",
            )

            identities.add(scenario_id)

            tasks.append(
                (
                    collection,
                    output,
                    row,
                    split,
                    plan_sha256,
                )
            )

    require(
        len(tasks) == EXPECTED_EPISODES,
        "Unexpected export population",
    )

    require(
        {path.name for path in (collection / "episodes").iterdir()} == identities,
        "Source population differs from frozen split",
    )

    output.mkdir(exist_ok=False)
    (output / "episodes").mkdir()

    results: list[dict[str, Any]] = []

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        for index, result in enumerate(
            executor.map(export_episode, tasks),
            start=1,
        ):
            results.append(result)

            print(
                f"[{index:03d}/{len(tasks)}] "
                f"{result['scenario_id']} | "
                f"{result['split']} | "
                f"candidates={result['candidate_count']}",
                flush=True,
            )

    require(
        len(results) == EXPECTED_EPISODES,
        "Incomplete export results",
    )

    candidate_hashes: set[str] = set()
    episode_sha256: dict[str, str] = {}

    candidate_counts: Counter[str] = Counter()
    phase_counts: Counter[str] = Counter()

    for result in results:
        scenario_id = result["scenario_id"]

        hashes = set(result["candidate_hashes"])

        require(
            candidate_hashes.isdisjoint(hashes),
            "Duplicate dataset candidate fingerprint",
        )

        candidate_hashes.update(hashes)

        episode_sha256[f"episodes/{scenario_id}.json"] = result["episode_sha256"]

        candidate_counts[result["split"]] += result["candidate_count"]

        phase_counts.update(result["expert_phase_counts"])

    require(
        len(candidate_hashes) == EXPECTED_CANDIDATES,
        "Incomplete dataset candidate population",
    )

    require(
        dict(candidate_counts) == CANDIDATE_COUNTS,
        "Exported split candidate count mismatch",
    )

    require(
        dict(phase_counts)
        == {
            "align": 534,
            "orient": 985,
            "insert": 21050,
        },
        "Exported phase distribution mismatch",
    )

    (output / "splits.json").write_bytes(frozen_split_path.read_bytes())

    write_json(
        output / "demonstration_contract.json",
        demonstration_contract(),
    )

    provenance = {
        "production_plan_sha256": plan_sha256,
        "frozen_split_sha256": expected_split_sha256,
        "export_approval_sha256": file_digest(approval_path),
        "source_reports": approval["source_reports"],
        "source_collection_type": "official_production_only",
        "export_implementation_sha256": file_digest(Path(__file__)),
        "evaluation_scope": "heldout_within_distribution",
        "source_evidence_modified": False,
        "source_candidate_acceptance_flags_modified": False,
    }

    write_json(output / "provenance.json", provenance)

    statistics = {
        "episode_counts": EPISODE_COUNTS,
        "candidate_counts": dict(candidate_counts),
        "expert_phase_counts": dict(phase_counts),
        "unique_candidate_identities": len(candidate_hashes),
    }

    write_json(output / "statistics.json", statistics)

    metadata_hashes = {
        name: file_digest(output / name)
        for name in (
            "splits.json",
            "demonstration_contract.json",
            "provenance.json",
            "statistics.json",
        )
    }

    content_hashes = {
        **episode_sha256,
        **metadata_hashes,
    }

    manifest = {
        "export_schema_version": EXPORT_SCHEMA_VERSION,
        "dataset_version": DEMONSTRATION_DATASET_VERSION,
        "source_candidate_schema": DEMONSTRATION_SCHEMA_VERSION,
        "status": "RELEASE_CANDIDATE",
        "dataset_sha256": canonical_sha256(content_hashes),
        "demonstration_contract_sha256": (demonstration_contract_sha256()),
        "production_plan_sha256": plan_sha256,
        "frozen_split_sha256": expected_split_sha256,
        "episode_count": EXPECTED_EPISODES,
        "candidate_count": EXPECTED_CANDIDATES,
        "observation_dimension": 33,
        "action_dimension": 7,
        "observation_dtype": "float32",
        "physical_action_dtype": "float64",
        "action_mode": "residual",
        "episode_sha256": episode_sha256,
        "artifact_sha256": metadata_hashes,
        "normalization_fitted": False,
        "dataset_accepted": False,
    }

    write_json(
        output / "dataset_manifest.json",
        manifest,
    )

    integrity = {
        **content_hashes,
        "dataset_manifest.json": file_digest(output / "dataset_manifest.json"),
    }

    write_json(
        output / "integrity-manifest.json",
        {
            "export_schema_version": EXPORT_SCHEMA_VERSION,
            "files": integrity,
            "file_count": len(integrity),
            "dataset_accepted": False,
        },
    )

    for relative, expected in integrity.items():
        require(
            file_digest(output / relative) == expected,
            f"Exported file integrity mismatch: {relative}",
        )

    actual_files = {
        path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()
    }

    require(
        actual_files == set(integrity) | {"integrity-manifest.json"},
        "Unexpected exported file inventory",
    )

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--frozen-split", type=Path, required=True)
    parser.add_argument("--split-sha256", required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)

    args = parser.parse_args()

    manifest = export_dataset(
        args.collection,
        args.frozen_split,
        args.split_sha256,
        args.approval,
        args.output,
        workers=args.workers,
    )

    print(
        json.dumps(
            {
                key: value
                for key, value in manifest.items()
                if key
                not in {
                    "episode_sha256",
                    "artifact_sha256",
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
