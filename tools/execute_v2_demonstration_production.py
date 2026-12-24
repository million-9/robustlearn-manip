"""Explicitly authorized six-worker V2 simulation collection."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import resource
import shutil
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery_parallel import (
    THREAD_VARIABLES,
    validate_worker_count,
    validate_worker_environment,
)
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
from robustlearn.v2_demonstration_protocol import (
    CollectionScenario,
    CollectionStage,
    generate_collection_plan,
)
from robustlearn.v2_demonstration_reset import PhysicalResetFingerprint
from robustlearn.v2_demonstration_validation import (
    CLEAN_COLLECTION_OUTCOMES,
    verify_collection_episode,
    verify_manifest,
)
from tools.execute_v2_demonstration_pilot import (
    exclusive_collection_lock,
    require_authorization,
    snapshot_tree,
    source_bindings,
    write_new_json,
)
from tools.run_v2_demonstration_production import (
    PINNED_PILOT_PLAN,
    PINNED_PRODUCTION_PLAN,
    WORKERS,
    file_digest,
    prepare_production,
    read_json,
    require,
    verified_reset,
)

PINNED_READINESS = "62ff1d190fe5a16043d78b8f37682a7c6e65e76126f1889a36742213df60f65e"

PINNED_SCIENTIFIC = "145c930a4dd4e2d7fd3655f8331b483d35730cb32839f077aca9993352cea0e7"

PINNED_SUITABILITY = "384e7ebfdec8b844817cc8cda2ebcc9ac1b6c1d3677ccc5089f11092035cac75"


@dataclass(frozen=True)
class CollectionTask:
    index: int
    scenario: CollectionScenario
    reference: dict[str, Any]
    plan_sha256: str
    episodes_root: Path

    @property
    def scenario_id(self) -> str:
        return self.scenario.identity.scenario_id


@dataclass(frozen=True)
class ProductionPaths:
    repo: Path
    experiments_root: Path
    pilot_root: Path
    pilot_collection_root: Path
    plan_root: Path
    preflight_root: Path
    scientific_root: Path
    suitability_root: Path
    execution_audit_root: Path
    collection_root: Path


def run_worker(task: CollectionTask) -> dict[str, Any]:
    """Collect and independently verify one isolated episode."""
    validate_worker_environment()

    start = time.monotonic()

    episode_root = task.episodes_root / task.scenario_id

    require(
        not episode_root.exists() and not episode_root.is_symlink(),
        f"Episode already exists: {task.scenario_id}",
    )

    reference = task.reference

    expected_reset = ExpectedCollectionReset(
        fingerprints=PhysicalResetFingerprint(**reference["fingerprints"]),
        boundary_sha256=reference["boundary_sha256"],
        simulator_sha256=reference["simulator_sha256"],
    )

    sink = FilesystemCollectionSink(
        task.episodes_root,
        scenario_id=task.scenario_id,
        plan_sha256=task.plan_sha256,
    )

    collected = run_collection_episode(
        task.scenario,
        expected_reset=expected_reset,
        sink=sink,
    )

    require(
        sink.episode_root == episode_root and collected.reset_verified,
        "Worker reset or output identity verification failed",
    )

    require(
        collection_evidence_status(episode_root) == "finalized_unverified",
        "Worker evidence not finalized",
    )

    final = read_json(episode_root / "final.json")

    require(
        final["evidence_complete"] is True
        and final["unresolved_interval"] is False
        and final["dataset_accepted"] is False,
        "Worker evidence is incomplete",
    )

    outcome = collected.record.outcome

    if outcome is None:
        raise RuntimeError("Missing collection outcome")

    require(
        outcome.value in CLEAN_COLLECTION_OUTCOMES,
        f"Non-clean collection outcome: {outcome.value}",
    )

    verify_manifest(episode_root)

    independent = verify_collection_episode(
        episode_root,
        scenario_id=task.scenario_id,
        plan_sha256=task.plan_sha256,
        expected_reset=reference,
    )

    require(
        independent.integrity_passed
        and independent.outcome == outcome.value
        and independent.dataset_accepted is False
        and independent.candidates == len(collected.candidates)
        and independent.independently_verified_candidates == independent.candidates
        and len(collected.execution_verified_candidate_sha256) == independent.candidates,
        "Independent worker verification failed",
    )

    if outcome.value == "strict_success":
        require(
            independent.candidates > 0,
            "Strict success has no candidates",
        )

    return {
        "index": task.index,
        "scenario_id": task.scenario_id,
        "domain": task.scenario.domain,
        "condition": task.scenario.condition,
        "outcome": independent.outcome,
        "reason": collected.record.reason,
        "queries": independent.queries,
        "candidates": independent.candidates,
        "independently_verified_candidates": (independent.independently_verified_candidates),
        "generation_steps": independent.generation_steps,
        "recovery_steps": independent.recovery_steps,
        "manifest_sha256": file_digest(episode_root / "integrity-manifest.json"),
        "independent_verification_passed": True,
        "dataset_accepted": False,
        "worker_pid": os.getpid(),
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "elapsed_s": time.monotonic() - start,
    }


def validate_result(
    task: CollectionTask,
    result: dict[str, Any],
) -> None:
    require(
        result["scenario_id"] == task.scenario_id
        and result["index"] == task.index
        and result["domain"] == task.scenario.domain
        and result["condition"] == task.scenario.condition,
        "Worker report identity mismatch",
    )

    require(
        result["outcome"] in CLEAN_COLLECTION_OUTCOMES
        and result["independent_verification_passed"] is True
        and result["dataset_accepted"] is False,
        "Invalid worker report",
    )

    require(
        type(result["candidates"]) is int
        and result["candidates"] >= 0
        and result["candidates"] == result["independently_verified_candidates"],
        "Worker candidate accounting mismatch",
    )

    require(
        result["generation_steps"] >= 0
        and result["recovery_steps"] >= 0
        and result["generation_steps"] + result["recovery_steps"] <= 12000,
        "Worker physics accounting mismatch",
    )

    if result["outcome"] == "strict_success":
        require(
            result["candidates"] > 0,
            "Strict success has no candidates",
        )


def verify_worker_evidence(
    task: CollectionTask,
    result: dict[str, Any],
) -> None:
    root = task.episodes_root / task.scenario_id

    require(
        root.is_dir() and not root.is_symlink(),
        "Invalid worker evidence directory",
    )

    require(
        file_digest(root / "integrity-manifest.json") == result["manifest_sha256"],
        "Worker manifest mismatch",
    )

    verify_manifest(root)


Worker = Callable[[CollectionTask], dict[str, Any]]

WaveCheck = Callable[[list[dict[str, Any]]], None]

ResultCheck = Callable[
    [CollectionTask, dict[str, Any]],
    None,
]


def run_waves(
    tasks: Sequence[CollectionTask],
    *,
    pool: Executor,
    journal: Path,
    authorization_sha256: str,
    worker: Worker = run_worker,
    before_wave: WaveCheck | None = None,
    result_check: ResultCheck | None = None,
) -> list[dict[str, Any]]:
    """Schedule bounded groups and keep the parent as journal owner."""
    require(bool(tasks), "Empty collection population")

    require(
        len({task.scenario_id for task in tasks}) == len(tasks),
        "Duplicate collection scenario",
    )

    require(
        [task.index for task in tasks] == list(range(1, len(tasks) + 1)),
        "Collection index sequence mismatch",
    )

    completed: list[dict[str, Any]] = []

    for offset in range(0, len(tasks), WORKERS):
        if before_wave is not None:
            before_wave(completed)

        wave = tasks[offset : offset + WORKERS]

        futures = {}

        for task in wave:
            write_new_json(
                journal / f"attempt-{task.index:03d}-started.json",
                {
                    "index": task.index,
                    "scenario_id": task.scenario_id,
                    "plan_sha256": task.plan_sha256,
                    "authorization_sha256": authorization_sha256,
                    "reset_reference_sha256": canonical_sha256(task.reference),
                    "dataset_accepted": False,
                },
            )

            futures[pool.submit(worker, task)] = task

        failures = []

        for future in as_completed(futures):
            task = futures[future]

            try:
                result = future.result()

                validate_result(task, result)

                if result_check is not None:
                    result_check(task, result)

                write_new_json(
                    journal / f"attempt-{task.index:03d}-verified.json",
                    result,
                )

                completed.append(result)

                print(
                    f"[{len(completed):03d}/{len(tasks)}] "
                    f"{task.scenario_id} | "
                    f"{result['outcome']} | "
                    f"candidates={result['candidates']} | "
                    f"worker={result['worker_pid']} | "
                    f"elapsed={result['elapsed_s']:.2f}s",
                    flush=True,
                )

            except Exception as error:
                failure = {
                    "index": task.index,
                    "scenario_id": task.scenario_id,
                    "error_type": type(error).__name__,
                    "reason": str(error),
                    "dataset_accepted": False,
                }

                failures.append(failure)

                write_new_json(
                    journal / f"attempt-{task.index:03d}-failed.json",
                    failure,
                )

                print(
                    f"WORKER FAILURE: {task.scenario_id}: {error}",
                    flush=True,
                )

        # Drain the entire active group, but do not schedule
        # subsequent groups following an infrastructure failure.
        if failures:
            raise RuntimeError(f"Parallel group failed: {failures}")

    require(
        len(completed) == len(tasks),
        "Incomplete worker result population",
    )

    return sorted(
        completed,
        key=lambda row: row["index"],
    )


def executor_sources(repo: Path) -> dict[str, Any]:
    bindings = source_bindings(repo)

    for path in (
        repo / "tools/run_v2_demonstration_production.py",
        Path(__file__).resolve(),
    ):
        bindings["files"][str(path.relative_to(repo))] = file_digest(path)

    bindings["worker_count"] = WORKERS

    bindings["thread_environment"] = {name: os.environ.get(name) for name in THREAD_VARIABLES}

    return bindings


def protected_roots(
    paths: ProductionPaths,
) -> dict[str, Path]:
    return {
        "pilot_preflight": paths.pilot_root,
        "pilot_collection": paths.pilot_collection_root,
        "pilot_scientific": paths.scientific_root,
        "pilot_suitability": paths.suitability_root,
        "pilot_execution": paths.execution_audit_root,
        "production_plan": paths.plan_root,
        "production_preflight": paths.preflight_root,
    }


def protected_snapshot(
    paths: ProductionPaths,
) -> dict[str, dict[str, str]]:
    return {name: snapshot_tree(root) for name, root in protected_roots(paths).items()}


def verify_original_pilot(paths: ProductionPaths) -> None:
    scientific_path = paths.scientific_root / "pilot-scientific-audit.json"

    suitability_path = paths.suitability_root / "candidate-suitability-audit.json"

    require(
        file_digest(scientific_path) == PINNED_SCIENTIFIC,
        "Scientific audit fingerprint changed",
    )

    require(
        file_digest(suitability_path) == PINNED_SUITABILITY,
        "Suitability audit fingerprint changed",
    )

    scientific = read_json(scientific_path)

    rows = scientific["episodes"]

    require(
        scientific["official_attempts"] == 24
        and scientific["strict_successes"] == 24
        and len(rows) == 24,
        "Invalid original pilot audit",
    )

    episodes = paths.pilot_collection_root / "episodes"

    require(
        {entry.name for entry in episodes.iterdir()} == {row["scenario_id"] for row in rows},
        "Original pilot episode inventory changed",
    )

    for row in rows:
        episode = episodes / row["scenario_id"]

        require(
            file_digest(episode / "integrity-manifest.json") == row["manifest_sha256"],
            "Original pilot manifest changed",
        )

        verify_manifest(episode)


def prepare_execution(
    paths: ProductionPaths,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    validate_worker_count(WORKERS)
    validate_worker_environment()

    readiness = prepare_production(
        repo=paths.repo,
        experiments_root=paths.experiments_root,
        pilot_root=paths.pilot_root,
        pilot_collection_root=paths.pilot_collection_root,
        plan_root=paths.plan_root,
        preflight_root=paths.preflight_root,
        collection_root=paths.collection_root,
        workers=WORKERS,
    )

    require(
        readiness["readiness_sha256"] == PINNED_READINESS,
        "Previously reviewed readiness fingerprint changed",
    )

    verify_original_pilot(paths)

    decision_path = (
        paths.experiments_root
        / "week14/issue140"
        / "final-collection-readiness-OkbkwH"
        / "collection-domain-decision.json"
    )

    decision = read_json(decision_path)

    require(
        decision["supported_controlled_recovery_regimes"] == ["unloaded_approach"]
        and decision["unrestricted_collection_supported"] is False
        and decision["primary_integrity_passed"] is True,
        "Issue 140 supported domain mismatch",
    )

    protected = protected_snapshot(paths)

    authorization: dict[str, Any] = {
        "mode": "parallel_production_authorization_preparation",
        "plan_sha256": PINNED_PRODUCTION_PLAN,
        "readiness_sha256": PINNED_READINESS,
        "workers": WORKERS,
        "planned_attempts": 350,
        "protected_evidence_sha256": canonical_sha256(protected),
        "issue140_decision_sha256": file_digest(decision_path),
        "source_bindings": executor_sources(paths.repo),
        "collection_root": str(paths.collection_root),
        "paths": {name: str(root) for name, root in protected_roots(paths).items()},
        "scenarios": readiness["scenarios"],
        "execution_authorized": False,
        "production_authorized": False,
        "automatic_retry": False,
        "automatic_resume": False,
        "dataset_accepted": False,
    }

    authorization["execution_authorization_sha256"] = canonical_sha256(authorization)

    return authorization, protected


def production_tasks(
    paths: ProductionPaths,
    authorization: dict[str, Any],
) -> list[CollectionTask]:
    registry = load_protected_registry(
        paths.experiments_root / "week13/issue127/frozen-protocol/scenarios.json",
        paths.experiments_root / "week14/issue140/frozen-prospective-protocol-6VlyCU",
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
        pilot.sha256() == PINNED_PILOT_PLAN and production.sha256() == PINNED_PRODUCTION_PLAN,
        "Frozen population changed",
    )

    tasks = []

    for index, scenario in enumerate(
        production.scenarios,
        start=1,
    ):
        identity = scenario.identity

        binding = authorization["scenarios"][index - 1]

        require(
            binding["scenario_id"] == identity.scenario_id and binding["index"] == index,
            "Authorized scenario order mismatch",
        )

        path = paths.preflight_root / "reset-records" / f"{identity.scenario_id}.json"

        require(
            file_digest(path) == binding["reset_record_sha256"],
            "Authorized reset record changed",
        )

        reference = verified_reset(
            read_json(path),
            scenario_id=identity.scenario_id,
            environment_seed=identity.environment_seed,
            domain=scenario.domain,
            condition=scenario.condition,
        )

        require(
            canonical_sha256(reference) == binding["reset_reference_sha256"],
            "Authorized reset reference changed",
        )

        tasks.append(
            CollectionTask(
                index=index,
                scenario=scenario,
                reference=reference,
                plan_sha256=PINNED_PRODUCTION_PLAN,
                episodes_root=paths.collection_root / "episodes",
            )
        )

    require(len(tasks) == 350, "Invalid production population")

    return tasks


def verify_wave_input_bindings(
    *,
    preflight_root: Path,
    decision_path: Path,
    authorization: dict[str, Any],
    tasks: Sequence[CollectionTask],
    completed_count: int,
) -> None:
    """Revalidate authorized inputs immediately before each wave."""

    require(
        decision_path.is_file()
        and not decision_path.is_symlink()
        and file_digest(decision_path) == authorization["issue140_decision_sha256"],
        "Authorized Issue 140 recovery decision changed",
    )

    require(
        0 <= completed_count <= len(tasks),
        "Invalid completed population count",
    )

    for task in tasks[completed_count : completed_count + WORKERS]:
        binding = authorization["scenarios"][task.index - 1]

        require(
            binding["scenario_id"] == task.scenario_id and binding["index"] == task.index,
            "Authorized wave identity mismatch",
        )

        path = preflight_root / "reset-records" / f"{task.scenario_id}.json"

        require(
            path.is_file()
            and not path.is_symlink()
            and file_digest(path) == binding["reset_record_sha256"],
            "Authorized wave reset record changed",
        )

        require(
            canonical_sha256(task.reference) == binding["reset_reference_sha256"],
            "Authorized wave reset reference changed",
        )


def execute_production(
    paths: ProductionPaths,
    authorization_sha256: str,
) -> None:
    root = paths.collection_root

    lock = root.parent / f".{root.name}.execution.lock"

    with exclusive_collection_lock(lock):
        authorization, protected = prepare_execution(paths)

        require_authorization(
            authorization_sha256,
            authorization["execution_authorization_sha256"],
        )

        tasks = production_tasks(paths, authorization)

        root.mkdir(exist_ok=False)

        episodes = root / "episodes"
        episodes.mkdir()

        journal = root / "journal"
        journal.mkdir()

        write_new_json(
            journal / "authorization.json",
            {
                "prepared_authorization": authorization,
                "operator_authorization_supplied": True,
                "execution_authorized": True,
                "dataset_accepted": False,
            },
        )

        start = time.monotonic()

        def verify_before_wave(
            completed: list[dict[str, Any]],
        ) -> None:
            require(
                executor_sources(paths.repo) == authorization["source_bindings"],
                "Authorized implementation changed",
            )

            require(
                episodes.is_dir() and not episodes.is_symlink(),
                "Invalid production episodes directory",
            )

            entries = tuple(episodes.iterdir())

            require(
                all(entry.is_dir() and not entry.is_symlink() for entry in entries),
                "Unexpected production episode filesystem entry",
            )

            require(
                {entry.name for entry in entries} == {row["scenario_id"] for row in completed},
                "Production episode inventory mismatch",
            )

            for row in completed:
                episode = episodes / row["scenario_id"]

                require(
                    file_digest(episode / "integrity-manifest.json") == row["manifest_sha256"],
                    "Previously verified manifest changed",
                )

            verify_wave_input_bindings(
                preflight_root=paths.preflight_root,
                decision_path=(
                    paths.experiments_root
                    / "week14/issue140"
                    / "final-collection-readiness-OkbkwH"
                    / "collection-domain-decision.json"
                ),
                authorization=authorization,
                tasks=tasks,
                completed_count=len(completed),
            )

            # Periodically recheck all completed evidence and protected bytes.
            if len(completed) % 30 == 0:
                for row in completed:
                    verify_manifest(episodes / row["scenario_id"])

                require(
                    protected_snapshot(paths) == protected,
                    "Protected evidence changed",
                )

            require(
                shutil.disk_usage(root).free >= 4 * 1024**3,
                "Insufficient remaining disk capacity",
            )

        try:
            with ProcessPoolExecutor(
                max_workers=WORKERS,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                results = run_waves(
                    tasks,
                    pool=pool,
                    journal=journal,
                    authorization_sha256=authorization_sha256,
                    before_wave=verify_before_wave,
                    result_check=verify_worker_evidence,
                )

            verify_before_wave(results)

            # Full final file-integrity audit of every result.
            for task, result in zip(
                tasks,
                results,
                strict=True,
            ):
                verify_worker_evidence(task, result)

            require(
                protected_snapshot(paths) == protected,
                "Protected evidence changed during production",
            )

            successes = [row for row in results if row["outcome"] == "strict_success"]

            domain_success = Counter(row["domain"] for row in successes)

            recovery_success = Counter(
                row["condition"] for row in successes if row["domain"] == "unloaded_approach"
            )

            summary = {
                "plan_sha256": PINNED_PRODUCTION_PLAN,
                "authorization_sha256": authorization_sha256,
                "workers": WORKERS,
                "completed_attempts": len(results),
                "strict_successes": len(successes),
                "outcomes": dict(Counter(row["outcome"] for row in results)),
                "strict_successes_by_domain": dict(domain_success),
                "strict_recovery_successes_by_condition": dict(recovery_success),
                "independently_verified_candidates": sum(
                    row["independently_verified_candidates"] for row in results
                ),
                "elapsed_s": time.monotonic() - start,
                "attempts": results,
                "collection_complete": True,
                "dataset_accepted": False,
                "automatic_resume": False,
            }

            write_new_json(
                journal / "summary.json",
                summary,
            )

            print(
                json.dumps(
                    {key: value for key, value in summary.items() if key != "attempts"},
                    indent=2,
                ),
                flush=True,
            )

        except BaseException as error:
            write_new_json(
                journal / "stopped.json",
                {
                    "error_type": type(error).__name__,
                    "reason": str(error),
                    "verified_attempts": len(list(journal.glob("attempt-*-verified.json"))),
                    "automatic_resume": False,
                    "dataset_accepted": False,
                },
            )

            raise

        finally:
            require(
                protected_snapshot(paths) == protected,
                "Protected final evidence check failed",
            )


def main() -> None:
    parser = argparse.ArgumentParser()

    for argument in (
        "experiments-root",
        "pilot-root",
        "pilot-collection-root",
        "plan-root",
        "preflight-root",
        "scientific-root",
        "suitability-root",
        "execution-audit-root",
        "collection-root",
    ):
        parser.add_argument(
            f"--{argument}",
            type=Path,
            required=True,
        )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    parser.add_argument(
        "--authorization-sha256",
    )

    args = parser.parse_args()

    paths = ProductionPaths(
        repo=Path.cwd(),
        experiments_root=args.experiments_root,
        pilot_root=args.pilot_root,
        pilot_collection_root=args.pilot_collection_root,
        plan_root=args.plan_root,
        preflight_root=args.preflight_root,
        scientific_root=args.scientific_root,
        suitability_root=args.suitability_root,
        execution_audit_root=args.execution_audit_root,
        collection_root=args.collection_root,
    )

    if args.execute:
        if args.authorization_sha256 is None:
            parser.error("--execute requires --authorization-sha256")

        execute_production(
            paths,
            args.authorization_sha256,
        )

        return

    if args.authorization_sha256 is not None:
        parser.error("Authorization supplied without execute mode")

    report, _ = prepare_execution(paths)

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
