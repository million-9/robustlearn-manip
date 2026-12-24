"""Explicitly authorized, sequential, simulation-only pilot continuation."""

from __future__ import annotations

import argparse
import fcntl
import hmac
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery_fingerprint import fingerprint_tree
from robustlearn.v2_demonstration_collection import (
    ExpectedCollectionReset,
    run_collection_episode,
)
from robustlearn.v2_demonstration_contract import canonical_sha256
from robustlearn.v2_demonstration_evidence import (
    FilesystemCollectionSink,
    collection_evidence_status,
)
from robustlearn.v2_demonstration_isolation import load_protected_registry
from robustlearn.v2_demonstration_launch_gate import check_pilot_eligibility
from robustlearn.v2_demonstration_protocol import (
    CollectionStage,
    generate_collection_plan,
)
from robustlearn.v2_demonstration_reset import PhysicalResetFingerprint
from robustlearn.v2_demonstration_validation import (
    CLEAN_COLLECTION_OUTCOMES,
    verify_collection_episode,
    verify_manifest,
)
from tools.run_v2_demonstration_pilot import (
    FROZEN_PLAN_SHA256,
    SMOKE_IDS,
    file_digest,
    prepare_continuation,
    read_json,
    require,
    reset_reference,
    verify_preflight,
)

CONTINUATION_DIRECTORY = "continuation-v1"

MINIMUM_FREE_BYTES = 2 * 1024**3


def snapshot_tree(root: Path) -> dict[str, str]:
    """Fingerprint file contents without following evidence symlinks."""

    require(
        root.is_dir() and not root.is_symlink(),
        f"Invalid snapshot root: {root}",
    )

    result: dict[str, str] = {}

    for path in sorted(root.rglob("*")):
        require(
            not path.is_symlink(),
            f"Unexpected evidence symlink: {path}",
        )

        if path.is_file():
            result[str(path.relative_to(root))] = file_digest(path)

        elif not path.is_dir():
            raise RuntimeError(f"Unexpected evidence filesystem entry: {path}")

    return result


def verify_protected_snapshot(
    *,
    preflight_root: Path,
    collection_root: Path,
    baseline: dict[str, dict[str, str]],
) -> None:
    require(
        snapshot_tree(preflight_root) == baseline["preflight"],
        "Protected preflight evidence changed",
    )

    for relative, expected in baseline["collection"].items():
        path = collection_root / relative

        require(
            path.is_file() and not path.is_symlink() and file_digest(path) == expected,
            f"Original collection evidence changed: {relative}",
        )

    for scenario_id in SMOKE_IDS:
        prefix = f"episodes/{scenario_id}/"

        expected_files = {
            relative[len(prefix) :]: digest
            for relative, digest in baseline["collection"].items()
            if relative.startswith(prefix)
        }

        require(
            snapshot_tree(collection_root / "episodes" / scenario_id) == expected_files,
            f"Protected smoke inventory changed: {scenario_id}",
        )


def source_bindings(repo: Path) -> dict[str, Any]:
    paths = (
        repo / "tools/run_v2_demonstration_pilot.py",
        Path(__file__).resolve(),
        repo / "pyproject.toml",
        repo / "uv.lock",
    )

    return {
        "source_tree": asdict(
            fingerprint_tree(
                repo / "robustlearn",
                source_tree=True,
            )
        ),
        "files": {str(path.relative_to(repo)): file_digest(path) for path in paths},
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            text=True,
        ).strip(),
        "python_version": sys.version,
        "python_executable": sys.executable,
    }


def require_authorization(
    supplied: str,
    expected: str,
) -> None:
    require(
        len(supplied) == 64 and hmac.compare_digest(supplied, expected),
        "Execution authorization fingerprint mismatch",
    )


@contextmanager
def exclusive_collection_lock(
    path: Path,
) -> Iterator[None]:
    """Exclude cooperating continuation executors."""

    descriptor = os.open(
        path,
        os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
        0o600,
    )

    with os.fdopen(
        descriptor,
        "a+b",
    ) as stream:
        try:
            fcntl.flock(
                stream.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError as error:
            raise RuntimeError("Another pilot executor holds the collection lock") from error

        yield

        # File closure releases the process lock.
        # The lock file is deliberately not deleted.


def write_new_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """Create a new journal entry; never replace existing evidence."""

    with path.open(
        "x",
        encoding="utf-8",
    ) as stream:
        json.dump(
            payload,
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def prepare_execution(
    *,
    repo: Path,
    preflight_root: Path,
    collection_root: Path,
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, str]],
]:
    run_root = collection_root / CONTINUATION_DIRECTORY

    require(
        not run_root.exists() and not run_root.is_symlink(),
        "Continuation journal already exists; manual review required",
    )

    planner = prepare_continuation(
        repo=repo,
        preflight_root=preflight_root,
        collection_root=collection_root,
    )

    require(
        planner["completed_attempts"] == 2
        and planner["remaining_attempts"] == 22
        and planner["execution_authorized"] is False
        and planner["dataset_accepted"] is False,
        "Unexpected initial continuation state",
    )

    protected = {
        "preflight": snapshot_tree(preflight_root),
        "collection": snapshot_tree(collection_root),
    }

    require(
        shutil.disk_usage(collection_root).free >= MINIMUM_FREE_BYTES,
        "Insufficient free disk space for pilot collection",
    )

    report: dict[str, Any] = {
        "mode": "pilot_continuation_authorization_preparation",
        "plan_sha256": FROZEN_PLAN_SHA256,
        "planner_report_sha256": canonical_sha256(planner),
        "protected_evidence_sha256": canonical_sha256(protected),
        "source_bindings": source_bindings(repo),
        "preflight_root": str(preflight_root),
        "collection_root": str(collection_root),
        "completed_attempts": 2,
        "remaining_attempts": 22,
        "remaining": planner["remaining"],
        "execution_authorized": False,
        "production_authorized": False,
        "dataset_accepted": False,
        "automatic_resume": False,
    }

    report["execution_authorization_sha256"] = canonical_sha256(report)

    return report, protected


def verify_episode_inventory(
    collection_root: Path,
    completed: list[dict[str, Any]],
) -> None:
    episodes = collection_root / "episodes"

    require(
        episodes.is_dir() and not episodes.is_symlink(),
        "Invalid continuation episode directory",
    )

    entries = tuple(episodes.iterdir())

    require(
        all(path.is_dir() and not path.is_symlink() for path in entries),
        "Unexpected continuation episode entry",
    )

    expected = set(SMOKE_IDS) | {item["scenario_id"] for item in completed}

    require(
        {entry.name for entry in entries} == expected,
        "Continuation episode inventory mismatch",
    )


def verify_completed_manifests(
    collection_root: Path,
    completed: list[dict[str, Any]],
) -> None:
    for item in completed:
        root = collection_root / "episodes" / item["scenario_id"]

        require(
            file_digest(root / "integrity-manifest.json") == item["manifest_sha256"],
            f"Previously verified manifest changed: {root.name}",
        )

        verify_manifest(root)


def execute_pilot(
    *,
    repo: Path,
    preflight_root: Path,
    collection_root: Path,
    authorization_sha256: str,
) -> None:
    """Execute the complete remaining frozen population once."""

    lock_path = collection_root.parent / f".{collection_root.name}.continuation.lock"

    with exclusive_collection_lock(lock_path):
        authorization, protected = prepare_execution(
            repo=repo,
            preflight_root=preflight_root,
            collection_root=collection_root,
        )

        require_authorization(
            authorization_sha256,
            authorization["execution_authorization_sha256"],
        )

        expected_sources = authorization["source_bindings"]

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
            "Frozen plan changed before execution",
        )

        scenarios = {scenario.identity.scenario_id: scenario for scenario in plan.scenarios}

        ordered = [
            scenario.identity.scenario_id
            for scenario in plan.scenarios
            if scenario.identity.scenario_id not in SMOKE_IDS
        ]

        authorized_ids = [item["scenario_id"] for item in authorization["remaining"]]

        require(
            ordered == authorized_ids and len(ordered) == 22 and len(set(ordered)) == 22,
            "Authorized continuation order mismatch",
        )

        reset_bindings = {
            item["scenario_id"]: item["reset_reference_sha256"]
            for item in authorization["remaining"]
        }

        run_root = collection_root / CONTINUATION_DIRECTORY

        # Refuse previous or incomplete continuation journals.
        run_root.mkdir(
            parents=False,
            exist_ok=False,
        )

        write_new_json(
            run_root / "authorization.json",
            {
                "prepared_authorization": authorization,
                "operator_authorization_supplied": True,
                "execution_authorized": True,
                "production_authorized": False,
                "dataset_accepted": False,
                "ordered_scenarios": ordered,
            },
        )

        completed: list[dict[str, Any]] = []

        current_scenario: str | None = None

        start = time.monotonic()

        try:
            for index, scenario_id in enumerate(
                ordered,
                start=1,
            ):
                current_scenario = scenario_id

                verify_episode_inventory(
                    collection_root,
                    completed,
                )

                verify_completed_manifests(
                    collection_root,
                    completed,
                )

                require(
                    source_bindings(repo) == expected_sources,
                    "Authorized implementation changed",
                )

                verify_preflight(
                    repo,
                    preflight_root,
                )

                verify_protected_snapshot(
                    preflight_root=preflight_root,
                    collection_root=collection_root,
                    baseline=protected,
                )

                require(
                    shutil.disk_usage(collection_root).free >= MINIMUM_FREE_BYTES,
                    "Insufficient disk space for next attempt",
                )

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
                    f"Pre-execution eligibility failed: {scenario_id}",
                )

                scenario = scenarios[scenario_id]

                reference = reset_reference(
                    preflight_root,
                    scenario,
                )

                require(
                    canonical_sha256(reference) == reset_bindings[scenario_id],
                    f"Authorized reset binding changed: {scenario_id}",
                )

                expected_reset = ExpectedCollectionReset(
                    fingerprints=PhysicalResetFingerprint(**reference["fingerprints"]),
                    boundary_sha256=reference["boundary_sha256"],
                    simulator_sha256=reference["simulator_sha256"],
                )

                episode_root = collection_root / "episodes" / scenario_id

                require(
                    not episode_root.exists()
                    and not episode_root.is_symlink()
                    and collection_evidence_status(episode_root) == "not_started",
                    f"Attempt already exists: {scenario_id}",
                )

                write_new_json(
                    run_root / f"attempt-{index:02d}-started.json",
                    {
                        "scenario_id": scenario_id,
                        "plan_sha256": FROZEN_PLAN_SHA256,
                        "authorization_sha256": authorization_sha256,
                        "reset_reference_sha256": (reset_bindings[scenario_id]),
                        "index": index,
                        "dataset_accepted": False,
                    },
                )

                print(
                    f"\nPILOT ATTEMPT {index}/22: {scenario_id}",
                    flush=True,
                )

                attempt_start = time.monotonic()

                sink = FilesystemCollectionSink(
                    collection_root / "episodes",
                    scenario_id=scenario_id,
                    plan_sha256=FROZEN_PLAN_SHA256,
                )

                collected = run_collection_episode(
                    scenario,
                    expected_reset=expected_reset,
                    sink=sink,
                )

                require(
                    sink.episode_root == episode_root,
                    "Evidence output identity mismatch",
                )

                require(
                    collected.reset_verified,
                    f"Reset verification failed: {scenario_id}",
                )

                require(
                    collection_evidence_status(episode_root) == "finalized_unverified",
                    f"Attempt evidence not finalized: {scenario_id}",
                )

                final = read_json(episode_root / "final.json")

                require(
                    final["evidence_complete"] is True
                    and final["unresolved_interval"] is False
                    and final["dataset_accepted"] is False,
                    f"Incomplete evidence: {scenario_id}",
                )

                outcome = collected.record.outcome

                if outcome is None:
                    raise RuntimeError(f"Missing outcome: {scenario_id}")

                require(
                    outcome.value in CLEAN_COLLECTION_OUTCOMES,
                    f"Non-clean collection outcome: {outcome.value}",
                )

                verify_manifest(episode_root)

                independent = verify_collection_episode(
                    episode_root,
                    scenario_id=scenario_id,
                    plan_sha256=FROZEN_PLAN_SHA256,
                    expected_reset=reference,
                )

                require(
                    independent.integrity_passed
                    and independent.outcome == outcome.value
                    and independent.dataset_accepted is False
                    and independent.candidates == len(collected.candidates)
                    and independent.independently_verified_candidates == independent.candidates
                    and len(collected.execution_verified_candidate_sha256)
                    == independent.candidates,
                    f"Independent verification failed: {scenario_id}",
                )

                if outcome.value == "strict_success":
                    require(
                        independent.candidates > 0,
                        "Strict success has no verified candidates",
                    )

                result: dict[str, Any] = {
                    "scenario_id": scenario_id,
                    "index": index,
                    "outcome": independent.outcome,
                    "reason": collected.record.reason,
                    "queries": independent.queries,
                    "candidates": independent.candidates,
                    "independently_verified_candidates": (
                        independent.independently_verified_candidates
                    ),
                    "generation_steps": independent.generation_steps,
                    "recovery_steps": independent.recovery_steps,
                    "manifest_sha256": file_digest(episode_root / "integrity-manifest.json"),
                    "independent_verification_passed": True,
                    "dataset_accepted": False,
                    "elapsed_s": time.monotonic() - attempt_start,
                }

                write_new_json(
                    run_root / f"attempt-{index:02d}-verified.json",
                    result,
                )

                completed.append(result)

                print(
                    json.dumps(
                        result,
                        indent=2,
                    ),
                    flush=True,
                )

            require(
                len(completed) == 22,
                "Continuation population incomplete",
            )

            verify_episode_inventory(
                collection_root,
                completed,
            )

            verify_completed_manifests(
                collection_root,
                completed,
            )

            require(
                source_bindings(repo) == expected_sources,
                "Implementation changed during collection",
            )

            verify_protected_snapshot(
                preflight_root=preflight_root,
                collection_root=collection_root,
                baseline=protected,
            )

            summary: dict[str, Any] = {
                "plan_sha256": FROZEN_PLAN_SHA256,
                "authorization_sha256": authorization_sha256,
                "completed_continuation_attempts": len(completed),
                "total_pilot_attempts": 2 + len(completed),
                "strict_successes": sum(item["outcome"] == "strict_success" for item in completed),
                "independently_verified_candidates": sum(
                    item["independently_verified_candidates"] for item in completed
                ),
                "elapsed_s": time.monotonic() - start,
                "attempts": completed,
                "production_authorized": False,
                "dataset_accepted": False,
            }

            write_new_json(
                run_root / "summary.json",
                summary,
            )

            print(
                json.dumps(summary, indent=2),
                flush=True,
            )

        except BaseException as error:
            write_new_json(
                run_root / "stopped.json",
                {
                    "scenario_id": current_scenario,
                    "error_type": type(error).__name__,
                    "reason": str(error),
                    "completed_verified_attempts": len(completed),
                    "automatic_resume": False,
                    "production_authorized": False,
                    "dataset_accepted": False,
                },
            )

            raise

        finally:
            verify_protected_snapshot(
                preflight_root=preflight_root,
                collection_root=collection_root,
                baseline=protected,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled frozen pilot continuation.")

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

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    parser.add_argument(
        "--authorization-sha256",
    )

    arguments = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]

    preflight_root = arguments.preflight_root.resolve(strict=True)

    collection_root = arguments.collection_root.resolve(strict=True)

    if arguments.execute:
        if arguments.authorization_sha256 is None:
            parser.error("--execute requires --authorization-sha256")

        execute_pilot(
            repo=repo,
            preflight_root=preflight_root,
            collection_root=collection_root,
            authorization_sha256=arguments.authorization_sha256,
        )

        return

    if arguments.authorization_sha256 is not None:
        parser.error("Authorization supplied without explicit --execute")

    report, _protected = prepare_execution(
        repo=repo,
        preflight_root=preflight_root,
        collection_root=collection_root,
    )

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
