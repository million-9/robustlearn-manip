from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from robustlearn.v2_demonstration_isolation import (
    PhysicalOffsets,
    ScenarioIdentity,
)
from robustlearn.v2_demonstration_protocol import (
    CollectionScenario,
    CollectionStage,
)
from tools.execute_v2_demonstration_production import (
    CollectionTask,
    run_waves,
)


def make_tasks(root: Path) -> list[CollectionTask]:
    return [
        CollectionTask(
            index=index,
            scenario=CollectionScenario(
                identity=ScenarioIdentity(
                    scenario_id=f"v2-pilot-near_nominal_translation-{index:03d}",
                    environment_seed=100 + index,
                    offsets=PhysicalOffsets(
                        index * 0.00001,
                        0.0,
                        0.0,
                    ),
                    population="pilot",
                ),
                stage=CollectionStage.PILOT,
                domain="near_nominal_translation",
                condition="near_nominal_translation",
            ),
            reference={},
            plan_sha256="a" * 64,
            episodes_root=root,
        )
        for index in range(1, 8)
    ]


def fake_worker(task: CollectionTask) -> dict[str, Any]:
    return {
        "scenario_id": task.scenario_id,
        "index": task.index,
        "domain": task.scenario.domain,
        "condition": task.scenario.condition,
        "outcome": "initial_expert_abstention",
        "candidates": 0,
        "independently_verified_candidates": 0,
        "generation_steps": 0,
        "recovery_steps": 0,
        "independent_verification_passed": True,
        "dataset_accepted": False,
        "worker_pid": 123,
        "elapsed_s": 0.0,
    }


def test_complete_ordered_population(tmp_path: Path) -> None:
    tasks = make_tasks(tmp_path)

    checkpoints: list[int] = []

    def before_wave(
        completed: list[dict[str, Any]],
    ) -> None:
        checkpoints.append(len(completed))

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = run_waves(
            tasks,
            pool=pool,
            journal=tmp_path,
            authorization_sha256="b" * 64,
            worker=fake_worker,
            before_wave=before_wave,
        )

    assert checkpoints == [0, 6]

    assert [row["index"] for row in results] == list(range(1, 8))

    assert len(list(tmp_path.glob("attempt-*-verified.json"))) == 7


def test_failure_drains_wave_without_next_submission(
    tmp_path: Path,
) -> None:
    tasks = make_tasks(tmp_path)

    def failing_worker(
        task: CollectionTask,
    ) -> dict[str, Any]:
        if task.index == 2:
            raise RuntimeError("injected infrastructure failure")

        return fake_worker(task)

    with ThreadPoolExecutor(max_workers=6) as pool:
        with pytest.raises(
            RuntimeError,
            match="Parallel group failed",
        ):
            run_waves(
                tasks,
                pool=pool,
                journal=tmp_path,
                authorization_sha256="b" * 64,
                worker=failing_worker,
            )

    assert len(list(tmp_path.glob("attempt-*-started.json"))) == 6

    assert len(list(tmp_path.glob("attempt-*-verified.json"))) == 5

    assert (tmp_path / "attempt-002-failed.json").is_file()

    assert not (tmp_path / "attempt-007-started.json").exists()


def test_wrong_worker_identity_rejected(
    tmp_path: Path,
) -> None:
    tasks = make_tasks(tmp_path)

    def bad_worker(task: CollectionTask) -> dict[str, Any]:
        result = fake_worker(task)

        if task.index == 1:
            result["scenario_id"] = "unexpected-identity"

        return result

    with ThreadPoolExecutor(max_workers=6) as pool:
        with pytest.raises(
            RuntimeError,
            match="Worker report identity mismatch",
        ):
            run_waves(
                tasks,
                pool=pool,
                journal=tmp_path,
                authorization_sha256="b" * 64,
                worker=bad_worker,
            )

    assert not (tmp_path / "attempt-007-started.json").exists()


def test_existing_journal_not_overwritten(
    tmp_path: Path,
) -> None:
    tasks = make_tasks(tmp_path)

    previous = tmp_path / "attempt-001-started.json"

    previous.write_text("protected")

    with ThreadPoolExecutor(max_workers=6) as pool:
        with pytest.raises(FileExistsError):
            run_waves(
                tasks,
                pool=pool,
                journal=tmp_path,
                authorization_sha256="b" * 64,
                worker=fake_worker,
            )

    assert previous.read_text() == "protected"


def test_interrupted_wave_boundary(tmp_path: Path) -> None:
    tasks = make_tasks(tmp_path)

    def interrupted(
        completed: list[dict[str, Any]],
    ) -> None:
        if len(completed) == 6:
            raise KeyboardInterrupt("injected interruption")

    with ThreadPoolExecutor(max_workers=6) as pool:
        with pytest.raises(
            KeyboardInterrupt,
            match="injected interruption",
        ):
            run_waves(
                tasks,
                pool=pool,
                journal=tmp_path,
                authorization_sha256="b" * 64,
                worker=fake_worker,
                before_wave=interrupted,
            )

    assert len(list(tmp_path.glob("attempt-*-started.json"))) == 6
    assert len(list(tmp_path.glob("attempt-*-verified.json"))) == 6
    assert not (tmp_path / "attempt-007-started.json").exists()


def test_parent_verification_failure_stops_next_wave(
    tmp_path: Path,
) -> None:
    tasks = make_tasks(tmp_path)

    def reject(
        task: CollectionTask,
        result: dict[str, Any],
    ) -> None:
        if task.index == 2:
            raise RuntimeError("injected manifest verification failure")

    with ThreadPoolExecutor(max_workers=6) as pool:
        with pytest.raises(
            RuntimeError,
            match="Parallel group failed",
        ):
            run_waves(
                tasks,
                pool=pool,
                journal=tmp_path,
                authorization_sha256="b" * 64,
                worker=fake_worker,
                result_check=reject,
            )

    assert len(list(tmp_path.glob("attempt-*-started.json"))) == 6
    assert len(list(tmp_path.glob("attempt-*-verified.json"))) == 5
    assert (tmp_path / "attempt-002-failed.json").is_file()
    assert not (tmp_path / "attempt-007-started.json").exists()


@pytest.mark.parametrize(
    "tamper",
    ["none", "decision", "reset", "reference", "identity", "symlink"],
)
def test_wave_input_bindings(
    tmp_path: Path,
    tamper: str,
) -> None:
    from robustlearn.v2_demonstration_contract import canonical_sha256
    from tools.execute_v2_demonstration_production import (
        verify_wave_input_bindings,
    )
    from tools.run_v2_demonstration_production import file_digest

    tasks = make_tasks(tmp_path)

    reset_root = tmp_path / "reset-records"
    reset_root.mkdir()

    decision = tmp_path / "decision.json"
    decision.write_text("original-decision")

    bindings = []

    for task in tasks:
        reset = reset_root / f"{task.scenario_id}.json"
        reset.write_text(task.scenario_id)

        bindings.append(
            {
                "scenario_id": task.scenario_id,
                "index": task.index,
                "reset_record_sha256": file_digest(reset),
                "reset_reference_sha256": canonical_sha256(task.reference),
            }
        )

    authorization = {
        "issue140_decision_sha256": file_digest(decision),
        "scenarios": bindings,
    }

    first_reset = reset_root / f"{tasks[0].scenario_id}.json"

    expected_error = {
        "decision": "recovery decision changed",
        "reset": "reset record changed",
        "reference": "reset reference changed",
        "identity": "wave identity mismatch",
        "symlink": "reset record changed",
    }

    if tamper == "decision":
        decision.write_text("tampered")

    elif tamper == "reset":
        first_reset.write_text("tampered")

    elif tamper == "reference":
        bindings[0]["reset_reference_sha256"] = "0" * 64

    elif tamper == "identity":
        bindings[0]["scenario_id"] = "unexpected-scenario"

    elif tamper == "symlink":
        target = tmp_path / "same-reset-bytes.json"
        target.write_bytes(first_reset.read_bytes())
        first_reset.unlink()
        first_reset.symlink_to(target)

    def verify() -> None:
        verify_wave_input_bindings(
            preflight_root=tmp_path,
            decision_path=decision,
            authorization=authorization,
            tasks=tasks,
            completed_count=0,
        )

    if tamper == "none":
        verify()

    else:
        with pytest.raises(
            RuntimeError,
            match=expected_error[tamper],
        ):
            verify()


def test_worker_evidence_symlink_rejected(
    tmp_path: Path,
) -> None:
    from tools.execute_v2_demonstration_production import (
        verify_worker_evidence,
    )

    task = make_tasks(tmp_path)[0]

    target = tmp_path / "unexpected-target"
    target.mkdir()

    (tmp_path / task.scenario_id).symlink_to(
        target,
        target_is_directory=True,
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid worker evidence directory",
    ):
        verify_worker_evidence(task, {})


def test_production_records_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from tools import (
        execute_v2_demonstration_production as executor,
    )

    root = tmp_path / "disposable-production"

    paths = executor.ProductionPaths(
        repo=tmp_path,
        experiments_root=tmp_path,
        pilot_root=tmp_path,
        pilot_collection_root=tmp_path,
        plan_root=tmp_path,
        preflight_root=tmp_path,
        scientific_root=tmp_path,
        suitability_root=tmp_path,
        execution_audit_root=tmp_path,
        collection_root=root,
    )

    tasks = make_tasks(tmp_path)

    monkeypatch.setattr(
        executor,
        "prepare_execution",
        lambda paths: (
            {
                "execution_authorization_sha256": "b" * 64,
            },
            {},
        ),
    )

    monkeypatch.setattr(
        executor,
        "production_tasks",
        lambda paths, authorization: tasks,
    )

    monkeypatch.setattr(
        executor,
        "protected_snapshot",
        lambda paths: {},
    )

    def interrupted(
        *args: Any,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        raise KeyboardInterrupt("injected production interruption")

    monkeypatch.setattr(executor, "run_waves", interrupted)

    with pytest.raises(
        KeyboardInterrupt,
        match="injected production interruption",
    ):
        executor.execute_production(paths, "b" * 64)

    journal = root / "journal"

    stopped = json.loads((journal / "stopped.json").read_text())

    assert stopped["error_type"] == "KeyboardInterrupt"
    assert stopped["automatic_resume"] is False
    assert stopped["dataset_accepted"] is False
    assert stopped["verified_attempts"] == 0

    assert not (journal / "summary.json").exists()
