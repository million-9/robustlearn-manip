"""Orchestration tests using only disposable collection directories."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robustlearn.prospective_recovery_runner import Outcome
from robustlearn.v2_demonstration_collection import ExpectedCollectionReset
from robustlearn.v2_demonstration_collection import (
    run_collection_episode as real_collection_episode,
)
from robustlearn.v2_demonstration_evidence import FilesystemCollectionSink
from robustlearn.v2_demonstration_protocol import CollectionScenario
from tools import execute_v2_demonstration_pilot as executor
from tools.run_v2_demonstration_pilot import (
    SMOKE_IDS,
    file_digest,
    read_json,
)


@pytest.fixture
def isolated_collection(
    tmp_path: Path,
) -> tuple[Path, Path, Path]:
    preflight = os.environ.get("V2_PILOT_ROOT")

    collection = os.environ.get("V2_COLLECTION_ROOT")

    if preflight is None or collection is None:
        pytest.skip("Frozen Issue 141 artifacts not configured")

    preflight_root = Path(preflight).resolve(strict=True)
    original_collection = Path(collection).resolve(strict=True)

    repo = Path(__file__).resolve().parents[2]

    copied_collection = tmp_path / "disposable-pilot-collection"

    def ignore_completed_continuation(
        directory: str,
        names: list[str],
    ) -> set[str]:
        current = Path(directory).resolve()

        if current == original_collection:
            return {name for name in names if name == executor.CONTINUATION_DIRECTORY}

        if current == original_collection / "episodes":
            return {name for name in names if name not in SMOKE_IDS}

        return set()

    shutil.copytree(
        original_collection,
        copied_collection,
        ignore=ignore_completed_continuation,
    )

    assert {entry.name for entry in (copied_collection / "episodes").iterdir()} == set(SMOKE_IDS)

    assert copied_collection.resolve() != original_collection

    assert copied_collection.is_relative_to(tmp_path)

    assert not (copied_collection / executor.CONTINUATION_DIRECTORY).exists()

    assert {item.name for item in (copied_collection / "episodes").iterdir()} == set(SMOKE_IDS)

    return (
        repo,
        preflight_root,
        copied_collection,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "complete",
        "infrastructure_failure",
        "tampered_previous_manifest",
    ],
)
def test_executor_orchestration(
    isolated_collection: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    repo, preflight_root, collection_root = isolated_collection

    authorization, protected = executor.prepare_execution(
        repo=repo,
        preflight_root=preflight_root,
        collection_root=collection_root,
    )

    expected_ids = [item["scenario_id"] for item in authorization["remaining"]]

    assert len(expected_ids) == 22

    calls: list[str] = []
    independent_checks: list[str] = []

    def synthetic_collection(
        scenario: CollectionScenario,
        *,
        expected_reset: ExpectedCollectionReset,
        sink: FilesystemCollectionSink,
    ) -> Any:
        scenario_id = scenario.identity.scenario_id

        calls.append(scenario_id)

        assert scenario_id == expected_ids[len(calls) - 1]

        root = sink.episode_root

        assert root.is_relative_to(collection_root)

        assert root.name == scenario_id

        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        if len(calls) == 1:
            outcome = Outcome.INITIAL_EXPERT_ABSTENTION
            candidate_count = 0

        elif len(calls) == 2 and mode == "infrastructure_failure":
            outcome = Outcome.EXECUTION_ERROR
            candidate_count = 0

        else:
            outcome = Outcome.STRICT_SUCCESS
            candidate_count = 1

        executor.write_new_json(
            root / "final.json",
            {
                "evidence_complete": True,
                "unresolved_interval": False,
                "dataset_accepted": False,
                "record": {
                    "outcome": outcome.value,
                },
                "candidate_count": candidate_count,
                "test_only_stub": True,
            },
        )

        executor.write_new_json(
            root / "integrity-manifest.json",
            {
                "scenario_id": scenario_id,
                "test_only_stub": True,
            },
        )

        if len(calls) == 2 and mode == "tampered_previous_manifest":
            previous = collection_root / "episodes" / calls[0] / "integrity-manifest.json"

            previous.write_text('{"test_only_deliberate_corruption":true}\n')

        return SimpleNamespace(
            reset_verified=True,
            record=SimpleNamespace(
                outcome=outcome,
                reason="synthetic_orchestration_test",
            ),
            candidates=tuple(range(candidate_count)),
            execution_verified_candidate_sha256=tuple(
                str(index) for index in range(candidate_count)
            ),
        )

    def synthetic_status(
        root: Path,
    ) -> str:
        if (root / "final.json").is_file():
            return "finalized_unverified"

        return "not_started"

    def synthetic_manifest_verification(
        root: Path,
    ) -> None:
        assert root.is_relative_to(collection_root)

        manifest = read_json(root / "integrity-manifest.json")

        assert manifest["test_only_stub"] is True

    def synthetic_independent_verification(
        root: Path,
        **kwargs: Any,
    ) -> Any:
        assert root.is_relative_to(collection_root)

        assert kwargs["scenario_id"] == root.name

        assert kwargs["plan_sha256"] == authorization["plan_sha256"]

        independent_checks.append(root.name)

        final = read_json(root / "final.json")

        assert final["test_only_stub"] is True

        count = final["candidate_count"]

        return SimpleNamespace(
            integrity_passed=True,
            outcome=final["record"]["outcome"],
            queries=1,
            candidates=count,
            independently_verified_candidates=count,
            generation_steps=0,
            recovery_steps=80 if count else 0,
            dataset_accepted=False,
        )

    monkeypatch.setattr(
        executor,
        "run_collection_episode",
        synthetic_collection,
    )

    monkeypatch.setattr(
        executor,
        "collection_evidence_status",
        synthetic_status,
    )

    monkeypatch.setattr(
        executor,
        "verify_manifest",
        synthetic_manifest_verification,
    )

    monkeypatch.setattr(
        executor,
        "verify_collection_episode",
        synthetic_independent_verification,
    )

    run_root = collection_root / executor.CONTINUATION_DIRECTORY

    def run() -> None:
        executor.execute_pilot(
            repo=repo,
            preflight_root=preflight_root,
            collection_root=collection_root,
            authorization_sha256=(authorization["execution_authorization_sha256"]),
        )

    if mode == "complete":
        run()

        assert calls == expected_ids
        assert independent_checks == expected_ids

        summary = read_json(run_root / "summary.json")

        assert summary["total_pilot_attempts"] == 24
        assert summary["completed_continuation_attempts"] == 22
        assert summary["strict_successes"] == 21
        assert summary["independently_verified_candidates"] == 21
        assert summary["dataset_accepted"] is False
        assert summary["production_authorized"] is False

        assert not (run_root / "stopped.json").exists()

        for index in range(1, 23):
            assert (run_root / f"attempt-{index:02d}-started.json").is_file()

            assert (run_root / f"attempt-{index:02d}-verified.json").is_file()

    elif mode == "infrastructure_failure":
        with pytest.raises(
            RuntimeError,
            match="Non-clean collection outcome",
        ):
            run()

        assert calls == expected_ids[:2]
        assert independent_checks == expected_ids[:1]

        stopped = read_json(run_root / "stopped.json")

        assert stopped["completed_verified_attempts"] == 1

    else:
        with pytest.raises(
            RuntimeError,
            match="Previously verified manifest changed",
        ):
            run()

        assert calls == expected_ids[:2]

        stopped = read_json(run_root / "stopped.json")

        assert stopped["automatic_resume"] is False

    if mode != "complete":
        assert not (run_root / "summary.json").exists()

        assert not (run_root / "attempt-03-started.json").exists()

        assert stopped["dataset_accepted"] is False
        assert stopped["production_authorized"] is False
        assert stopped["automatic_resume"] is False

        with pytest.raises(
            RuntimeError,
            match="Continuation journal already exists",
        ):
            run()

        # The attempted restart must not invoke the collector.
        assert calls == expected_ids[:2]

    executor.verify_protected_snapshot(
        preflight_root=preflight_root,
        collection_root=collection_root,
        baseline=protected,
    )

    print(
        f"PASS: {mode}; collector_calls={len(calls)}; independent_checks={len(independent_checks)}",
        flush=True,
    )


def test_real_episode_then_interruption(
    isolated_collection: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, preflight_root, collection_root = isolated_collection

    authorization, protected = executor.prepare_execution(
        repo=repo,
        preflight_root=preflight_root,
        collection_root=collection_root,
    )

    expected_ids = [item["scenario_id"] for item in authorization["remaining"]]

    original_run = real_collection_episode

    calls: list[str] = []

    def interrupted_collection(
        scenario: CollectionScenario,
        *,
        expected_reset: ExpectedCollectionReset,
        sink: FilesystemCollectionSink,
    ) -> Any:
        scenario_id = scenario.identity.scenario_id

        calls.append(scenario_id)

        assert sink.episode_root.is_relative_to(collection_root)

        if len(calls) == 2:
            raise KeyboardInterrupt("test-only continuation interruption")

        assert len(calls) == 1

        print(
            f"Executing one actual disposable simulation: {scenario_id}",
            flush=True,
        )

        return original_run(
            scenario,
            expected_reset=expected_reset,
            sink=sink,
        )

    monkeypatch.setattr(
        executor,
        "run_collection_episode",
        interrupted_collection,
    )

    with pytest.raises(
        KeyboardInterrupt,
        match="test-only continuation interruption",
    ):
        executor.execute_pilot(
            repo=repo,
            preflight_root=preflight_root,
            collection_root=collection_root,
            authorization_sha256=(authorization["execution_authorization_sha256"]),
        )

    assert calls == expected_ids[:2]

    run_root = collection_root / executor.CONTINUATION_DIRECTORY

    first = read_json(run_root / "attempt-01-verified.json")

    assert first["scenario_id"] == expected_ids[0]
    assert first["independent_verification_passed"] is True
    assert first["dataset_accepted"] is False

    first_episode = collection_root / "episodes" / expected_ids[0]

    assert file_digest(first_episode / "integrity-manifest.json") == first["manifest_sha256"]

    stopped = read_json(run_root / "stopped.json")

    assert stopped["error_type"] == "KeyboardInterrupt"
    assert stopped["scenario_id"] == expected_ids[1]
    assert stopped["completed_verified_attempts"] == 1
    assert stopped["automatic_resume"] is False

    assert not (run_root / "attempt-02-verified.json").exists()

    assert not (run_root / "attempt-03-started.json").exists()

    assert not (run_root / "summary.json").exists()

    executor.verify_protected_snapshot(
        preflight_root=preflight_root,
        collection_root=collection_root,
        baseline=protected,
    )

    with pytest.raises(
        RuntimeError,
        match="Continuation journal already exists",
    ):
        executor.execute_pilot(
            repo=repo,
            preflight_root=preflight_root,
            collection_root=collection_root,
            authorization_sha256=(authorization["execution_authorization_sha256"]),
        )

    assert calls == expected_ids[:2]

    print(
        "PASS: Actual disposable simulation independently verified; "
        f"outcome={first['outcome']}; "
        f"generation={first['generation_steps']}; "
        f"recovery={first['recovery_steps']}; "
        f"candidates={first['candidates']}",
        flush=True,
    )

    print(
        "PASS: Interruption stopped execution; "
        "completed evidence preserved; "
        "automatic restart rejected",
        flush=True,
    )


def test_stale_authorization_rejected(
    isolated_collection: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, preflight_root, collection_root = isolated_collection

    authorization, protected = executor.prepare_execution(
        repo=repo,
        preflight_root=preflight_root,
        collection_root=collection_root,
    )

    original = authorization["execution_authorization_sha256"]

    replacement = "0" if original[0] != "0" else "1"

    stale = replacement + original[1:]

    def forbidden_collection(
        *args: Any,
        **kwargs: Any,
    ) -> None:
        pytest.fail("Collector invoked with stale authorization")

    monkeypatch.setattr(
        executor,
        "run_collection_episode",
        forbidden_collection,
    )

    with pytest.raises(
        RuntimeError,
        match="Execution authorization fingerprint mismatch",
    ):
        executor.execute_pilot(
            repo=repo,
            preflight_root=preflight_root,
            collection_root=collection_root,
            authorization_sha256=stale,
        )

    assert not (collection_root / executor.CONTINUATION_DIRECTORY).exists()

    assert {entry.name for entry in (collection_root / "episodes").iterdir()} == set(SMOKE_IDS)

    executor.verify_protected_snapshot(
        preflight_root=preflight_root,
        collection_root=collection_root,
        baseline=protected,
    )

    print(
        "PASS: Stale authorization rejected before journal creation",
        flush=True,
    )
