"""Content fingerprint and cache binding regressions."""

import os
import shutil
from pathlib import Path

import pytest

from robustlearn.prospective_recovery_fingerprint import (
    FingerprintError,
    build_binding,
    fingerprint_execution,
    fingerprint_plan,
    fingerprint_tree,
    fingerprint_verifier,
)
from robustlearn.prospective_recovery_journal import (
    ExecutionJournal,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Scenario,
)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "evidence"
    root.mkdir()

    (root / "final.json").write_text('{"outcome":"strict_success"}')

    intervals = root / "intervals"
    intervals.mkdir()

    (intervals / "interval-0001.json").write_text('{"measurement":123}')

    return root


def test_identical_contents_have_identical_fingerprint(
    tree: Path,
    tmp_path: Path,
) -> None:
    copied = tmp_path / "copied"

    shutil.copytree(tree, copied)

    assert fingerprint_tree(tree) == fingerprint_tree(copied)


def test_same_size_content_change_invalidates(
    tree: Path,
) -> None:
    before = fingerprint_tree(tree)

    path = tree / "intervals" / "interval-0001.json"

    original = path.stat()

    path.write_text('{"measurement":456}')

    os.utime(
        path,
        ns=(
            original.st_atime_ns,
            original.st_mtime_ns,
        ),
    )

    after = fingerprint_tree(tree)

    assert before.total_bytes == after.total_bytes
    assert before.file_count == after.file_count
    assert before.sha256 != after.sha256


def test_timestamp_change_does_not_invalidate(
    tree: Path,
) -> None:
    before = fingerprint_tree(tree)

    path = tree / "final.json"

    metadata = path.stat()

    os.utime(
        path,
        ns=(
            metadata.st_atime_ns,
            metadata.st_mtime_ns + 1000000000,
        ),
    )

    assert fingerprint_tree(tree) == before


def test_missing_file_changes_fingerprint(
    tree: Path,
) -> None:
    before = fingerprint_tree(tree)

    (tree / "intervals" / "interval-0001.json").unlink()

    after = fingerprint_tree(tree)

    assert after.file_count == before.file_count - 1
    assert after.sha256 != before.sha256


def test_additional_file_changes_fingerprint(
    tree: Path,
) -> None:
    before = fingerprint_tree(tree)

    (tree / "unexpected.json").write_text("{}")

    after = fingerprint_tree(tree)

    assert after.file_count == before.file_count + 1
    assert after.sha256 != before.sha256


def test_renamed_file_changes_fingerprint(
    tree: Path,
) -> None:
    before = fingerprint_tree(tree)

    path = tree / "intervals" / "interval-0001.json"

    path.rename(path.with_name("interval-0002.json"))

    after = fingerprint_tree(tree)

    assert after.file_count == before.file_count
    assert after.total_bytes == before.total_bytes
    assert after.sha256 != before.sha256


def test_file_symlink_rejected(
    tree: Path,
) -> None:
    (tree / "link.json").symlink_to(tree / "final.json")

    with pytest.raises(FingerprintError, match="symlink"):
        fingerprint_tree(tree)


def test_directory_symlink_rejected(
    tree: Path,
) -> None:
    (tree / "linked-directory").symlink_to(
        tree / "intervals",
        target_is_directory=True,
    )

    with pytest.raises(FingerprintError, match="symlink"):
        fingerprint_tree(tree)


def test_root_symlink_rejected(
    tree: Path,
    tmp_path: Path,
) -> None:
    linked = tmp_path / "linked-root"

    linked.symlink_to(
        tree,
        target_is_directory=True,
    )

    with pytest.raises(FingerprintError):
        fingerprint_tree(linked)


def test_special_file_rejected(
    tree: Path,
) -> None:
    os.mkfifo(tree / "unexpected-pipe")

    with pytest.raises(
        FingerprintError,
        match="regular file",
    ):
        fingerprint_tree(tree)


def test_empty_inventory_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        FingerprintError,
        match="Empty",
    ):
        fingerprint_tree(tmp_path)


def test_source_bytecode_is_ignored(
    tree: Path,
) -> None:
    before = fingerprint_tree(
        tree,
        source_tree=True,
    )

    cache = tree / "__pycache__"
    cache.mkdir()

    (cache / "example.pyc").write_bytes(b"bytecode")

    assert (
        fingerprint_tree(
            tree,
            source_tree=True,
        )
        == before
    )


def test_evidence_bytecode_is_not_ignored(
    tree: Path,
) -> None:
    before = fingerprint_tree(tree)

    (tree / "unexpected.pyc").write_bytes(b"data")

    assert fingerprint_tree(tree) != before


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    root.mkdir()

    package = root / "robustlearn"
    package.mkdir()

    (package / "verifier.py").write_text("value = 1\n")

    (root / "pyproject.toml").write_text("[project]\n")
    (root / "uv.lock").write_text("version = 1\n")

    assets = root / "assets"
    assets.mkdir()

    (assets / "robot.xml").write_text("<mujoco/>")

    return root


@pytest.mark.parametrize(
    "relative_path",
    [
        "robustlearn/verifier.py",
        "pyproject.toml",
        "uv.lock",
        "assets/robot.xml",
    ],
)
def test_verifier_dependency_change_invalidates(
    repository: Path,
    relative_path: str,
) -> None:
    before = fingerprint_verifier(repository)

    path = repository / relative_path

    path.write_text(path.read_text() + "\nchanged\n")

    assert fingerprint_verifier(repository) != before


def test_runtime_change_invalidates(
    repository: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = fingerprint_verifier(repository)

    monkeypatch.setattr(
        "robustlearn.prospective_recovery_fingerprint.runtime_identity",
        lambda: {"python_version": "different"},
    )

    assert fingerprint_verifier(repository) != before


def test_missing_lockfile_rejected(
    repository: Path,
) -> None:
    (repository / "uv.lock").unlink()

    with pytest.raises(FingerprintError):
        fingerprint_verifier(repository)


@pytest.fixture
def journal(
    tmp_path: Path,
) -> tuple[ExecutionJournal, Scenario]:
    scenario = Scenario(
        scenario_id="145-fingerprint-case",
        cohort=Cohort.INITIAL,
        condition="near_nominal_translation",
        environment_seed=145001,
        x_m=0.0,
        y_m=0.0,
        yaw_rad=0.0,
    )

    result = ExecutionJournal(
        tmp_path / "journal",
        protocol_sha256="a" * 64,
        supplement_sha256="b" * 64,
        scenarios=(scenario,),
    )

    result.initialize()

    return result, scenario


def test_missing_execution_rejected(
    journal: tuple[ExecutionJournal, Scenario],
) -> None:
    instance, scenario = journal

    with pytest.raises(FingerprintError):
        fingerprint_execution(
            instance,
            scenario.execution_id,
        )


def test_missing_final_record_rejected(
    journal: tuple[ExecutionJournal, Scenario],
) -> None:
    instance, scenario = journal

    root = instance.executions_root / scenario.execution_id
    root.mkdir()

    with pytest.raises(FingerprintError):
        fingerprint_execution(
            instance,
            scenario.execution_id,
        )


def test_binding_changes_with_evidence(
    journal: tuple[ExecutionJournal, Scenario],
) -> None:
    instance, scenario = journal

    root = instance.executions_root / scenario.execution_id
    root.mkdir()

    path = root / "final.json"
    path.write_text("{}")

    plan = fingerprint_plan(instance)

    before = build_binding(
        instance,
        scenario.execution_id,
        verifier_sha256="c" * 64,
        plan_sha256=plan,
    )

    path.write_text('{"changed":true}')

    after = build_binding(
        instance,
        scenario.execution_id,
        verifier_sha256="c" * 64,
        plan_sha256=plan,
    )

    assert before != after
    assert before.evidence_sha256 != after.evidence_sha256


def test_binding_changes_with_plan_fingerprint(
    journal: tuple[ExecutionJournal, Scenario],
) -> None:
    instance, scenario = journal

    root = instance.executions_root / scenario.execution_id
    root.mkdir()

    (root / "final.json").write_text("{}")

    before = build_binding(
        instance,
        scenario.execution_id,
        verifier_sha256="c" * 64,
        plan_sha256="d" * 64,
    )

    after = build_binding(
        instance,
        scenario.execution_id,
        verifier_sha256="c" * 64,
        plan_sha256="e" * 64,
    )

    assert before.evidence_sha256 != after.evidence_sha256


def test_modified_journal_plan_rejected(
    journal: tuple[ExecutionJournal, Scenario],
) -> None:
    instance, _ = journal

    path = instance.root / "planned-executions.json"

    path.write_text("{}")

    with pytest.raises(ValueError):
        fingerprint_plan(instance)


def test_robot_description_assets_invalidate_verifier(
    tmp_path: Path,
) -> None:
    from robustlearn.prospective_recovery_fingerprint import (
        fingerprint_verifier,
    )

    package = tmp_path / "robustlearn"
    package.mkdir()
    (package / "verifier.py").write_text("VALUE = 1\n")

    (tmp_path / "pyproject.toml").write_text("[project]\n")
    (tmp_path / "uv.lock").write_text("version = 1\n")

    models = tmp_path / "robot_description" / "mjcf"
    models.mkdir(parents=True)

    model = models / "robot.xml"
    model.write_text('<mujoco model="original"/>')

    original = fingerprint_verifier(tmp_path)

    model.write_text('<mujoco model="modified"/>')

    modified = fingerprint_verifier(tmp_path)

    assert modified != original

    model.write_text('<mujoco model="original"/>')

    assert fingerprint_verifier(tmp_path) == original

    mesh = models / "mesh.obj"
    mesh.write_text("v 0 0 0\n")

    assert fingerprint_verifier(tmp_path) != original

    mesh.unlink()

    assert fingerprint_verifier(tmp_path) == original

    model.unlink()

    assert fingerprint_verifier(tmp_path) != original


def test_asset_inventory_mutation_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import robustlearn.prospective_recovery_fingerprint as module

    package = tmp_path / "robustlearn"
    package.mkdir()
    (package / "verifier.py").write_text("VALUE = 1\n")

    (tmp_path / "pyproject.toml").write_text("[project]\n")
    (tmp_path / "uv.lock").write_text("version = 1\n")

    assets = tmp_path / "assets"
    assets.mkdir()

    model = assets / "robot.xml"
    model.write_text("<mujoco/>")

    original = module.fingerprint_file

    def mutate(
        path: Path,
        *,
        relative_to: Path,
    ) -> module.FileFingerprint:
        result = original(
            path,
            relative_to=relative_to,
        )

        if path == model:
            (assets / "unexpected.xml").write_text("<mujoco/>")

        return result

    monkeypatch.setattr(
        module,
        "fingerprint_file",
        mutate,
    )

    with pytest.raises(
        module.FingerprintError,
        match="Asset inventory changed",
    ):
        module.fingerprint_verifier(tmp_path)
