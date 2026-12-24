import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from robustlearn.prospective_recovery_parallel import THREAD_VARIABLES
from robustlearn.v2_demonstration_isolation import load_protected_registry
from robustlearn.v2_demonstration_protocol import (
    CollectionStage,
    generate_collection_plan,
)
from tools.execute_v2_demonstration_production import (
    CollectionTask,
    run_waves,
    verify_worker_evidence,
)
from tools.run_v2_demonstration_production import (
    file_digest,
    read_json,
    verified_reset,
)


def test_six_parallel_disposable_pilot_episodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    required = (
        "EXPERIMENTS_ROOT",
        "V2_PILOT_ROOT",
        "V2_COLLECTION_ROOT",
    )

    if any(name not in os.environ for name in required):
        pytest.skip("External frozen pilot evidence unavailable")

    if len(os.sched_getaffinity(0)) < 6:
        pytest.skip("Six worker CPUs unavailable")

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "1")

    experiments = Path(os.environ["EXPERIMENTS_ROOT"])
    pilot_root = Path(os.environ["V2_PILOT_ROOT"])
    official = Path(os.environ["V2_COLLECTION_ROOT"])

    registry = load_protected_registry(
        experiments / "week13/issue127/frozen-protocol/scenarios.json",
        experiments / "week14/issue140/frozen-prospective-protocol-6VlyCU",
    )

    pilot = generate_collection_plan(
        CollectionStage.PILOT,
        registry,
        development_exclusions=(),
    )

    selected = {
        "v2-pilot-near_nominal_translation-000",
        "v2-pilot-moderate_translation-000",
        "v2-pilot-rotation-000",
        "v2-pilot-moderate_combined-000",
        "v2-pilot-challenging_combined-000",
        "v2-pilot-unloaded_approach-000",
    }

    episodes = tmp_path / "episodes"
    episodes.mkdir()

    journal = tmp_path / "journal"
    journal.mkdir()

    tasks: list[CollectionTask] = []

    for scenario in pilot.scenarios:
        identity = scenario.identity

        if identity.scenario_id not in selected:
            continue

        reference = verified_reset(
            read_json(pilot_root / "reset-records" / f"{identity.scenario_id}.json"),
            scenario_id=identity.scenario_id,
            environment_seed=identity.environment_seed,
            domain=scenario.domain,
            condition=scenario.condition,
        )

        tasks.append(
            CollectionTask(
                index=len(tasks) + 1,
                scenario=scenario,
                reference=reference,
                plan_sha256=pilot.sha256(),
                episodes_root=episodes,
            )
        )

    assert len(tasks) == 6

    start = time.monotonic()

    with ProcessPoolExecutor(
        max_workers=6,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        results = run_waves(
            tasks,
            pool=pool,
            journal=journal,
            authorization_sha256="c" * 64,
            result_check=verify_worker_evidence,
        )

    elapsed = time.monotonic() - start

    pids = {row["worker_pid"] for row in results}

    assert len(results) == 6
    assert len(pids) == 6

    for row in results:
        original_manifest = official / "episodes" / row["scenario_id"] / "integrity-manifest.json"

        assert row["manifest_sha256"] == file_digest(original_manifest)

        assert row["outcome"] == "strict_success"

        assert row["dataset_accepted"] is False

    participant_peak_gib = sum(row["worker_peak_rss_kib"] for row in results) / 1024**2

    sequential_worker_seconds = sum(row["elapsed_s"] for row in results)

    print(f"Distinct worker PIDs: {len(pids)}")
    print(f"Parallel elapsed time: {elapsed:.3f}s")

    print(
        "Summed concurrent worker durations:",
        f"{sequential_worker_seconds:.3f}s",
    )

    print(
        "Sum of individual worker peak RSS:",
        f"{participant_peak_gib:.3f} GiB",
    )

    print("PASS: Six parallel results match official pilot manifest fingerprints exactly")
