"""Read-only readiness validation for frozen production collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery_fingerprint import (
    fingerprint_tree,
)
from robustlearn.v2_demonstration_contract import canonical_sha256
from robustlearn.v2_demonstration_isolation import load_protected_registry
from robustlearn.v2_demonstration_protocol import (
    CollectionStage,
    generate_collection_plan,
)
from robustlearn.v2_demonstration_reset import PhysicalResetFingerprint

PINNED_PILOT_PLAN = "4c364741fb3f88402a93cb6985ad50a74321cb781e919bd39e1af5fb12f4e279"

PINNED_PRODUCTION_PLAN = "f5168c9cbc532223c0254154514b706446e0759e64c0b5a9351374799cdc85f8"

PINNED_PRODUCTION_FILE = "b2ab03db88ca00948fbdbcf3efef254c8e4d0a10394f123b44f8b134f283136d"

PINNED_SOURCE_TREE = "c605057bd38ea76b885f2c38776dc86b4b9c4210f7ffc775b1a58d8bfc8ba70e"

WORKERS = 6


class ProductionReadinessError(RuntimeError):
    """The frozen production population is not ready."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProductionReadinessError(message)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())

    if not isinstance(payload, dict):
        raise ProductionReadinessError(f"Expected JSON object: {path}")

    return payload


def file_digest(path: Path) -> str:
    result = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)

    return result.hexdigest()


def verify_artifacts(root: Path) -> str:
    manifest = root / "artifacts.sha256"

    require(
        manifest.is_file() and not manifest.is_symlink(),
        f"Missing or invalid checksum manifest: {root}",
    )

    subprocess.run(
        [
            "sha256sum",
            "--check",
            "--quiet",
            "--strict",
            "artifacts.sha256",
        ],
        cwd=root,
        check=True,
    )

    return file_digest(manifest)


def verified_reset(
    row: dict[str, Any],
    *,
    scenario_id: str,
    environment_seed: int,
    domain: str,
    condition: str,
) -> dict[str, Any]:
    require(
        row["status"] == "verified",
        f"Unverified reset: {scenario_id}",
    )

    require(
        row["scenario_id"] == scenario_id
        and row["environment_seed"] == environment_seed
        and row["domain"] == domain
        and row["condition"] == condition,
        f"Reset scenario mismatch: {scenario_id}",
    )

    repetitions = row["repetitions"]

    require(
        len(repetitions) == 2,
        f"Invalid reset repetition count: {scenario_id}",
    )

    first, second = repetitions

    require(
        first["repetition"] == 0 and second["repetition"] == 1,
        f"Invalid reset repetition identity: {scenario_id}",
    )

    left = {key: value for key, value in first.items() if key != "repetition"}

    right = {key: value for key, value in second.items() if key != "repetition"}

    require(
        left == right,
        f"Reset repetition mismatch: {scenario_id}",
    )

    PhysicalResetFingerprint(**left["fingerprints"])

    for name in (
        "boundary_sha256",
        "simulator_sha256",
    ):
        digest = left[name]

        require(
            isinstance(digest, str)
            and len(digest) == 64
            and all(char in "0123456789abcdef" for char in digest),
            f"Invalid reset digest: {scenario_id}: {name}",
        )

    return left


def prepare_production(
    *,
    repo: Path,
    experiments_root: Path,
    pilot_root: Path,
    pilot_collection_root: Path,
    plan_root: Path,
    preflight_root: Path,
    collection_root: Path,
    workers: int = WORKERS,
) -> dict[str, Any]:
    require(
        workers == WORKERS,
        "Production requires six workers",
    )

    require(
        not collection_root.exists() and not collection_root.is_symlink(),
        "Production collection already exists",
    )

    require(
        len(os.sched_getaffinity(0)) >= workers,
        "Insufficient accessible CPUs",
    )

    require(
        shutil.disk_usage(collection_root.parent).free >= 15 * 1024**3,
        "Insufficient conservative storage reserve",
    )

    manifests = {
        "pilot_preflight": verify_artifacts(pilot_root),
        "production_plan": verify_artifacts(plan_root),
        "production_preflight": verify_artifacts(preflight_root),
    }

    pilot_summary = read_json(pilot_collection_root / "continuation-v1" / "summary.json")

    require(
        pilot_summary["plan_sha256"] == PINNED_PILOT_PLAN
        and pilot_summary["total_pilot_attempts"] == 24
        and pilot_summary["completed_continuation_attempts"] == 22
        and pilot_summary["dataset_accepted"] is False,
        "Invalid pilot completion summary",
    )

    decision = read_json(plan_root / "pilot-quality-decision.json")

    require(
        decision["pilot_accepted_for_production_planning"] is True
        and decision["supported_recovery_domain"] == "unloaded_approach"
        and decision["production_authorized"] is False
        and decision["dataset_accepted"] is False,
        "Invalid pilot quality decision",
    )

    source_tree = asdict(
        fingerprint_tree(
            repo / "robustlearn",
            source_tree=True,
        )
    )

    require(
        source_tree["sha256"] == PINNED_SOURCE_TREE,
        "Audited production source tree changed",
    )

    source_bindings = {}

    for root, name in (
        (
            plan_root,
            "production-planning-provenance.json",
        ),
        (
            preflight_root,
            "source-provenance.json",
        ),
    ):
        provenance = read_json(root / name)

        require(
            provenance["source_tree"] == source_tree,
            "Production source tree disagreement",
        )

        for relative, expected in provenance["source_files"].items():
            require(
                file_digest(repo / relative) == expected,
                f"Bound source changed: {relative}",
            )

            source_bindings[relative] = expected

    registry = load_protected_registry(
        experiments_root / "week13/issue127/frozen-protocol/scenarios.json",
        experiments_root / "week14/issue140/frozen-prospective-protocol-6VlyCU",
    )

    pilot = generate_collection_plan(
        CollectionStage.PILOT,
        registry,
        development_exclusions=(),
    )

    production = generate_collection_plan(
        CollectionStage.PRODUCTION,
        registry,
        development_exclusions=(),
        prior_pilot=pilot,
    )

    require(
        pilot.sha256() == PINNED_PILOT_PLAN,
        "Pilot reconstruction mismatch",
    )

    require(
        production.sha256() == PINNED_PRODUCTION_PLAN,
        "Production reconstruction mismatch",
    )

    require(
        file_digest(plan_root / "production-plan.json") == PINNED_PRODUCTION_FILE,
        "Production plan file mismatch",
    )

    require(
        canonical_sha256(read_json(plan_root / "production-plan.json")) == PINNED_PRODUCTION_PLAN,
        "Production plan content mismatch",
    )

    summary = read_json(preflight_root / "preflight-summary.json")

    require(
        summary["plan_sha256"] == PINNED_PRODUCTION_PLAN
        and summary["preflight_passed"] is True
        and summary["verified_scenarios"] == 350
        and summary["failed_scenarios"] == 0
        and summary["completed_reset_operations"] == 700
        and summary["unique_physical_reset_fingerprints"] == 350
        and summary["pilot_physical_reset_collisions"] == 0
        and summary["policy_actions_executed"] == 0
        and summary["simulator_physics_steps_executed"] == 0
        and summary["production_authorized"] is False,
        "Production reset preflight incomplete",
    )

    pilot_hashes = set()

    for scenario in pilot.scenarios:
        identity = scenario.identity

        row = read_json(pilot_root / "reset-records" / f"{identity.scenario_id}.json")

        reference = verified_reset(
            row,
            scenario_id=identity.scenario_id,
            environment_seed=identity.environment_seed,
            domain=scenario.domain,
            condition=scenario.condition,
        )

        pilot_hashes.add(reference["fingerprints"]["physical_configuration_sha256"])

    require(
        len(pilot_hashes) == 24,
        "Pilot reset coverage mismatch",
    )

    production_hashes = set()

    rows = []

    for index, scenario in enumerate(
        production.scenarios,
        start=1,
    ):
        identity = scenario.identity

        path = preflight_root / "reset-records" / f"{identity.scenario_id}.json"

        row = read_json(path)

        require(
            row["stage"] == "production" and row["plan_sha256"] == PINNED_PRODUCTION_PLAN,
            "Production reset provenance mismatch",
        )

        reference = verified_reset(
            row,
            scenario_id=identity.scenario_id,
            environment_seed=identity.environment_seed,
            domain=scenario.domain,
            condition=scenario.condition,
        )

        physical_hash = reference["fingerprints"]["physical_configuration_sha256"]

        require(
            physical_hash not in pilot_hashes and physical_hash not in production_hashes,
            f"Physical reset collision: {identity.scenario_id}",
        )

        production_hashes.add(physical_hash)

        rows.append(
            {
                "index": index,
                "scenario_id": identity.scenario_id,
                "environment_seed": identity.environment_seed,
                "domain": scenario.domain,
                "condition": scenario.condition,
                "reset_record_sha256": file_digest(path),
                "reset_reference_sha256": canonical_sha256(reference),
                "eligible": True,
                "execution_authorized": False,
            }
        )

    require(
        len(rows) == 350 and len(production_hashes) == 350,
        "Production readiness population mismatch",
    )

    require(
        {path.stem for path in (preflight_root / "reset-records").glob("*.json")}
        == {row["scenario_id"] for row in rows},
        "Production reset inventory mismatch",
    )

    report: dict[str, Any] = {
        "mode": "production_execution_preparation",
        "plan_sha256": PINNED_PRODUCTION_PLAN,
        "pilot_plan_sha256": PINNED_PILOT_PLAN,
        "workers": workers,
        "planned_attempts": 350,
        "verified_reset_references": 350,
        "domain_counts": dict(Counter(row["domain"] for row in rows)),
        "collection_root": str(collection_root),
        "plan_root": str(plan_root),
        "preflight_root": str(preflight_root),
        "artifact_manifest_sha256": manifests,
        "source_tree": source_tree,
        "source_files": source_bindings,
        "readiness_launcher_sha256": file_digest(Path(__file__)),
        "pilot_summary_sha256": file_digest(
            pilot_collection_root / "continuation-v1" / "summary.json"
        ),
        "pilot_quality_decision_sha256": file_digest(plan_root / "pilot-quality-decision.json"),
        "scenarios": rows,
        "automatic_retry": False,
        "automatic_resume": False,
        "execution_authorized": False,
        "production_authorized": False,
        "dataset_accepted": False,
    }

    report["readiness_sha256"] = canonical_sha256(report)

    return report


def main() -> None:
    parser = argparse.ArgumentParser()

    for argument in (
        "experiments-root",
        "pilot-root",
        "pilot-collection-root",
        "plan-root",
        "preflight-root",
        "collection-root",
    ):
        parser.add_argument(
            f"--{argument}",
            type=Path,
            required=True,
        )

    parser.add_argument(
        "--workers",
        type=int,
        default=WORKERS,
    )

    args = parser.parse_args()

    report = prepare_production(
        repo=Path.cwd(),
        experiments_root=args.experiments_root,
        pilot_root=args.pilot_root,
        pilot_collection_root=args.pilot_collection_root,
        plan_root=args.plan_root,
        preflight_root=args.preflight_root,
        collection_root=args.collection_root,
        workers=args.workers,
    )

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
