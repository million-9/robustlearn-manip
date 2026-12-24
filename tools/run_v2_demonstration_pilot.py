"""Read-only readiness planner for the remaining frozen V2 pilot slots.

This implementation cannot execute collection episodes, create official
episode evidence, authorize production collection or accept a dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery_fingerprint import fingerprint_tree
from robustlearn.v2_demonstration_contract import canonical_sha256
from robustlearn.v2_demonstration_isolation import load_protected_registry
from robustlearn.v2_demonstration_launch_gate import (
    PilotEligibilityError,
    check_pilot_eligibility,
)
from robustlearn.v2_demonstration_protocol import (
    CollectionScenario,
    CollectionStage,
    generate_collection_plan,
)
from robustlearn.v2_demonstration_validation import (
    verify_collection_episode,
    verify_manifest,
)

FROZEN_PLAN_SHA256 = "4c364741fb3f88402a93cb6985ad50a74321cb781e919bd39e1af5fb12f4e279"

SMOKE_IDS = (
    "v2-pilot-near_nominal_translation-000",
    "v2-pilot-unloaded_approach-000",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())

    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return payload


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_preflight(
    repo: Path,
    preflight_root: Path,
) -> None:
    subprocess.run(
        [
            "sha256sum",
            "--check",
            "--quiet",
            "artifacts.sha256",
        ],
        cwd=preflight_root,
        check=True,
    )

    frozen = read_json(preflight_root / "pilot-plan.json")

    require(
        canonical_sha256(frozen) == FROZEN_PLAN_SHA256,
        "Frozen plan fingerprint mismatch",
    )

    summary = read_json(preflight_root / "preflight-summary.json")

    require(
        summary["plan_sha256"] == FROZEN_PLAN_SHA256
        and summary["preflight_passed"] is True
        and summary["verified_scenarios"] == 24
        and summary["failed_scenarios"] == 0
        and summary["unique_physical_reset_fingerprints"] == 24,
        "Frozen preflight not complete",
    )

    provenance = read_json(preflight_root / "source-provenance.json")

    sources = provenance["source_files"]

    require(
        isinstance(sources, dict) and bool(sources),
        "Missing preflight source bindings",
    )

    for relative, expected in sources.items():
        path = (repo / relative).resolve(strict=True)

        require(
            path.is_relative_to(repo),
            f"Source binding escapes repository: {relative}",
        )

        require(
            path.is_file() and file_digest(path) == expected,
            f"Preflight source changed: {relative}",
        )


def reset_reference(
    preflight_root: Path,
    scenario: CollectionScenario,
) -> dict[str, Any]:
    scenario_id = scenario.identity.scenario_id

    row = read_json(preflight_root / "reset-records" / f"{scenario_id}.json")

    require(
        row["status"] == "verified"
        and row["scenario_id"] == scenario_id
        and row["environment_seed"] == scenario.identity.environment_seed
        and row["domain"] == scenario.domain
        and row["condition"] == scenario.condition,
        f"Reset identity mismatch: {scenario_id}",
    )

    repetitions = row["repetitions"]

    require(
        len(repetitions) == 2,
        f"Unexpected reset repetition count: {scenario_id}",
    )

    first, second = repetitions

    require(
        first["repetition"] == 0 and second["repetition"] == 1,
        f"Reset repetition identity mismatch: {scenario_id}",
    )

    reference = {key: value for key, value in first.items() if key != "repetition"}

    require(
        reference == {key: value for key, value in second.items() if key != "repetition"},
        f"Reset repetition mismatch: {scenario_id}",
    )

    return reference


def prepare_continuation(
    *,
    repo: Path,
    preflight_root: Path,
    collection_root: Path,
) -> dict[str, Any]:
    """Validate all pilot inputs without executing an episode."""

    repo = repo.resolve(strict=True)
    preflight_root = preflight_root.resolve(strict=True)
    collection_root = collection_root.resolve(strict=True)

    require(
        preflight_root != collection_root,
        "Preflight and collection roots must differ",
    )

    verify_preflight(repo, preflight_root)

    experiments = preflight_root.parents[2]

    registry = load_protected_registry(
        experiments / "week13/issue127/frozen-protocol/scenarios.json",
        experiments / "week14/issue140" / "frozen-prospective-protocol-6VlyCU",
    )

    plan = generate_collection_plan(
        CollectionStage.PILOT,
        registry,
        development_exclusions=(),
    )

    require(
        plan.sha256() == FROZEN_PLAN_SHA256,
        "Regenerated frozen population mismatch",
    )

    scenario_ids = [scenario.identity.scenario_id for scenario in plan.scenarios]

    require(
        len(scenario_ids) == 24 and len(set(scenario_ids)) == 24,
        "Invalid frozen population",
    )

    launch_manifest = read_json(collection_root / "launch-manifest.json")

    require(
        launch_manifest["plan_sha256"] == FROZEN_PLAN_SHA256
        and launch_manifest["stage"] == "pilot_smoke"
        and launch_manifest["production_authorized"] is False
        and launch_manifest["preflight_plan_file_sha256"]
        == file_digest(preflight_root / "pilot-plan.json"),
        "Original launch manifest mismatch",
    )

    launched_population = launch_manifest["planned_pilot_scenarios"]

    require(
        len(launched_population) == 24 and set(launched_population) == set(scenario_ids),
        "Original launch population mismatch",
    )

    require(
        set(launch_manifest["smoke_scenarios"]) == set(SMOKE_IDS)
        and len(launch_manifest["smoke_scenarios"]) == 2,
        "Original smoke population mismatch",
    )

    episodes = collection_root / "episodes"

    require(
        episodes.is_dir() and not episodes.is_symlink(),
        "Invalid official episode directory",
    )

    existing_paths = tuple(episodes.iterdir())

    require(
        all(path.is_dir() and not path.is_symlink() for path in existing_paths),
        "Unexpected official episode directory entry",
    )

    existing_ids = {path.name for path in existing_paths}

    require(
        existing_ids == set(SMOKE_IDS),
        "Expected exactly the two original smoke attempts",
    )

    completed: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []

    for scenario in plan.scenarios:
        scenario_id = scenario.identity.scenario_id

        reference = reset_reference(
            preflight_root,
            scenario,
        )

        if scenario_id in existing_ids:
            try:
                check_pilot_eligibility(
                    preflight_root=preflight_root,
                    collection_root=collection_root,
                    scenario_id=scenario_id,
                )

            except PilotEligibilityError as error:
                require(
                    str(error) == "Attempt already exists",
                    f"Unexpected existing-slot failure: {error}",
                )

            else:
                raise RuntimeError(f"Existing attempt incorrectly eligible: {scenario_id}")

            episode_root = episodes / scenario_id

            verify_manifest(episode_root)

            independent = verify_collection_episode(
                episode_root,
                scenario_id=scenario_id,
                plan_sha256=FROZEN_PLAN_SHA256,
                expected_reset=reference,
            )

            require(
                independent.integrity_passed
                and independent.outcome == "strict_success"
                and independent.dataset_accepted is False
                and independent.candidates > 0
                and independent.candidates == independent.independently_verified_candidates,
                f"Existing smoke verification failed: {scenario_id}",
            )

            completed.append(
                {
                    "scenario_id": scenario_id,
                    "outcome": independent.outcome,
                    "verified_candidates": (independent.independently_verified_candidates),
                    "generation_steps": independent.generation_steps,
                    "recovery_steps": independent.recovery_steps,
                    "repeat_execution_blocked": True,
                }
            )

            continue

        eligibility = check_pilot_eligibility(
            preflight_root=preflight_root,
            collection_root=collection_root,
            scenario_id=scenario_id,
        )

        require(
            eligibility["eligible"] is True
            and eligibility["execution_authorized"] is False
            and eligibility["dataset_accepted"] is False
            and eligibility["plan_sha256"] == FROZEN_PLAN_SHA256,
            f"Invalid remaining-slot eligibility: {scenario_id}",
        )

        remaining.append(
            {
                "scenario_id": scenario_id,
                "domain": scenario.domain,
                "condition": scenario.condition,
                "environment_seed": (scenario.identity.environment_seed),
                "reset_reference_sha256": canonical_sha256(reference),
                "eligible": True,
                "execution_authorized": False,
            }
        )

    require(
        len(completed) == 2 and len(remaining) == 22,
        "Unexpected pilot continuation population",
    )

    source_paths = sorted((repo / "robustlearn").glob("v2_demonstration_*.py"))

    source_identity = {str(path.relative_to(repo)): file_digest(path) for path in source_paths}

    launcher = Path(__file__).resolve()

    require(
        launcher.is_relative_to(repo),
        "Launcher not located inside repository",
    )

    report: dict[str, Any] = {
        "mode": "read_only_pilot_continuation",
        "plan_sha256": FROZEN_PLAN_SHA256,
        "preflight_root": str(preflight_root),
        "collection_root": str(collection_root),
        "git_base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            text=True,
        ).strip(),
        "launcher_sha256": file_digest(launcher),
        "source_files": source_identity,
        "source_tree": asdict(
            fingerprint_tree(
                repo / "robustlearn",
                source_tree=True,
            )
        ),
        "frozen_population": 24,
        "completed_attempts": len(completed),
        "remaining_attempts": len(remaining),
        "verified_existing_candidates": sum(item["verified_candidates"] for item in completed),
        "completed": completed,
        "remaining": remaining,
        "official_physics_steps_executed": 0,
        "execution_authorized": False,
        "production_authorized": False,
        "dataset_accepted": False,
    }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Read-only verification of the frozen pilot continuation.")
    )

    parser.add_argument(
        "--preflight-root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--collection-root",
        required=True,
        type=Path,
    )

    arguments = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]

    report = prepare_continuation(
        repo=repo,
        preflight_root=arguments.preflight_root,
        collection_root=arguments.collection_root,
    )

    report["readiness_report_sha256"] = canonical_sha256(report)

    print(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
