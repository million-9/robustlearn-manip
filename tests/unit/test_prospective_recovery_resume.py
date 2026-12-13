"""Resumable verification orchestration and cache regressions."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from robustlearn import prospective_recovery_resume as resume
from robustlearn.prospective_recovery_checkpoint import (
    VerificationCheckpointStore,
)
from robustlearn.prospective_recovery_evidence import (
    CombinedEvidenceReport,
    require_verified_population,
)
from robustlearn.prospective_recovery_fingerprint import (
    FingerprintError,
)
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)


class SyntheticJournal:
    """Synthetic evidence store for orchestration-only tests."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir()

        self.completed = 3

        self.identities = (
            "145-case-001",
            "145-case-002",
            "145-case-003",
        )

        self.protocol_sha256 = "a" * 64
        self.supplement_sha256 = "b" * 64

        self.executions_root = root / "executions"
        self.executions_root.mkdir()

        for identity in self.identities:
            directory = self.executions_root / identity
            directory.mkdir()

            (directory / "final.json").write_text("{}")

    def reconcile(self) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(completed=self.completed)


def successful_report(
    identity: str,
) -> CombinedEvidenceReport:
    return CombinedEvidenceReport(
        execution_id=identity,
        outcome="strict_success",
        structural_passed=True,
        physical_passed=True,
        integrity_passed=True,
        interval_files=1,
        reconstructed_boundaries=80,
        timing_checks=80,
        actuator_checks=80,
        frozen_hold_checks=0,
        handoff_boundary_verified=False,
        recovery_peaks_verified=True,
        reset_telemetry_independently_verified=False,
        issues=(),
    )


@pytest.fixture
def setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    journal = SyntheticJournal(tmp_path / "journal")

    repository = tmp_path / "repository"
    repository.mkdir()

    store = VerificationCheckpointStore(tmp_path / "checkpoints")

    verifier = {"value": "c" * 64}
    plan = {"value": "d" * 64}

    calls: list[str] = []

    def verify(
        journal: Any,
        identity: str,
    ) -> CombinedEvidenceReport:
        calls.append(identity)

        return successful_report(identity)

    monkeypatch.setattr(
        resume,
        "validate_population",
        lambda journal, scenarios: journal.identities,
    )

    monkeypatch.setattr(
        resume,
        "fingerprint_verifier",
        lambda root: verifier["value"],
    )

    monkeypatch.setattr(
        resume,
        "fingerprint_plan",
        lambda journal: plan["value"],
    )

    monkeypatch.setattr(
        resume,
        "verify_one_execution",
        verify,
    )

    return {
        "journal": journal,
        "repository": repository,
        "store": store,
        "verifier": verifier,
        "plan": plan,
        "calls": calls,
    }


def execute(
    setup: dict[str, Any],
    **kwargs: Any,
) -> resume.ResumeResult:
    return resume.verify_population_resumable(
        setup["journal"],
        (),
        repository_root=setup["repository"],
        checkpoint_store=setup["store"],
        **kwargs,
    )


def test_cold_then_warm_verification(
    setup: dict[str, Any],
) -> None:
    cold = execute(setup)

    assert cold.cache_hits == 0
    assert cold.reconstructed_executions == 3
    assert cold.reconstructed_boundaries == 240
    assert cold.verified_boundaries == 240
    assert cold.failed_reports == 0

    setup["calls"].clear()

    warm = execute(setup)

    assert warm.cache_hits == 3
    assert warm.reconstructed_executions == 0
    assert warm.reconstructed_boundaries == 0
    assert warm.verified_boundaries == 240
    assert warm.reports == cold.reports
    assert setup["calls"] == []


def test_force_reconstruction(
    setup: dict[str, Any],
) -> None:
    cold = execute(setup)

    setup["calls"].clear()

    fresh = execute(
        setup,
        force_reconstruction=True,
    )

    assert fresh.cache_hits == 0
    assert fresh.reconstructed_executions == 3
    assert fresh.reports == cold.reports
    assert len(setup["calls"]) == 3


def test_resume_after_interruption(
    setup: dict[str, Any],
) -> None:
    def interrupt(
        event: resume.ResumeProgress,
    ) -> None:
        if event.completed == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execute(setup, progress=interrupt)

    setup["calls"].clear()

    result = execute(setup)

    assert result.cache_hits == 2
    assert result.reconstructed_executions == 1

    assert setup["calls"] == ["145-case-003"]

    assert len(result.reports) == 3

    assert [report.execution_id for report in result.reports] == list(setup["journal"].identities)


def test_changed_evidence_reconstructed(
    setup: dict[str, Any],
) -> None:
    execute(setup)

    identity = "145-case-002"

    path = setup["journal"].executions_root / identity / "final.json"

    path.write_text('{"modified":true}')

    setup["calls"].clear()

    result = execute(setup)

    assert result.cache_hits == 2
    assert result.reconstructed_executions == 1
    assert setup["calls"] == [identity]


def test_verifier_change_invalidates_all(
    setup: dict[str, Any],
) -> None:
    execute(setup)

    setup["verifier"]["value"] = "e" * 64

    result = execute(setup)

    assert result.cache_hits == 0
    assert result.reconstructed_executions == 3


def test_plan_change_invalidates_all(
    setup: dict[str, Any],
) -> None:
    execute(setup)

    setup["plan"]["value"] = "e" * 64

    result = execute(setup)

    assert result.cache_hits == 0
    assert result.reconstructed_executions == 3


def test_missing_evidence_blocks_cache_reuse(
    setup: dict[str, Any],
) -> None:
    execute(setup)

    path = setup["journal"].executions_root / "145-case-002" / "final.json"

    path.unlink()

    with pytest.raises(FingerprintError):
        execute(setup)


def test_corrupt_checkpoint_blocks_result(
    setup: dict[str, Any],
) -> None:
    execute(setup)

    path = setup["store"].checkpoint_path("145-case-002")

    path.write_text('{"payload":')

    with pytest.raises(ValueError):
        execute(setup)


def test_change_during_reconstruction_rejected(
    setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mutate(
        journal: Any,
        identity: str,
    ) -> CombinedEvidenceReport:
        path = journal.executions_root / identity / "final.json"

        path.write_text('{"changed":true}')

        return successful_report(identity)

    monkeypatch.setattr(
        resume,
        "verify_one_execution",
        mutate,
    )

    with pytest.raises(
        FingerprintError,
        match="changed during verification",
    ):
        execute(setup)

    assert not list(setup["store"].root.glob("*.json"))


def test_earlier_evidence_mutation_blocks_final_result(
    setup: dict[str, Any],
) -> None:
    def mutate(
        event: resume.ResumeProgress,
    ) -> None:
        if event.completed != 3:
            return

        path = setup["journal"].executions_root / "145-case-001" / "final.json"

        path.write_text('{"changed":true}')

    with pytest.raises(
        FingerprintError,
        match="final aggregation",
    ):
        execute(setup, progress=mutate)


def test_source_change_blocks_result(
    setup: dict[str, Any],
) -> None:
    def mutate(
        event: resume.ResumeProgress,
    ) -> None:
        setup["verifier"]["value"] = "f" * 64

    with pytest.raises(
        FingerprintError,
        match="Verifier changed",
    ):
        execute(setup, progress=mutate)


def test_failed_report_never_cached(
    setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def verify(
        journal: Any,
        identity: str,
    ) -> CombinedEvidenceReport:
        report = successful_report(identity)

        if identity == "145-case-002":
            return replace(
                report,
                physical_passed=False,
                integrity_passed=False,
                issues=("verification_failure",),
            )

        return report

    monkeypatch.setattr(
        resume,
        "verify_one_execution",
        verify,
    )

    result = execute(setup)

    assert result.failed_reports == 1

    assert not setup["store"].checkpoint_path("145-case-002").exists()

    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            result.reports,
            setup["journal"].identities,
        )

    repeated = execute(setup)

    assert repeated.cache_hits == 2
    assert repeated.reconstructed_executions == 1
    assert repeated.failed_reports == 1


def test_incomplete_population_rejected(
    setup: dict[str, Any],
) -> None:
    setup["journal"].completed = 2

    with pytest.raises(
        ValueError,
        match="finalized",
    ):
        execute(setup)


@pytest.mark.parametrize(
    "location",
    ["journal", "repository"],
)
def test_checkpoint_location_protected(
    setup: dict[str, Any],
    location: str,
) -> None:
    root = setup["journal"].root if location == "journal" else setup["repository"]

    setup["store"] = VerificationCheckpointStore(root / "checkpoints")

    with pytest.raises(
        ValueError,
        match="overlaps protected input",
    ):
        execute(setup)


def test_progress_distinguishes_cache_and_reconstruction(
    setup: dict[str, Any],
) -> None:
    execute(setup)

    setup["store"].checkpoint_path("145-case-002").unlink()

    events: list[resume.ResumeProgress] = []

    result = execute(
        setup,
        progress=events.append,
    )

    assert [event.source for event in events] == [
        "CACHE",
        "CACHE",
        "RECONSTRUCTED",
    ]

    assert events[-1].completed == 3
    assert events[-1].fraction == 1.0
    assert events[-1].cache_hits == 2
    assert events[-1].reconstructed_executions == 1
    assert events[-1].verified_boundaries == 240
    assert events[-1].reconstructed_boundaries == 80
    assert result.failed_reports == 0


def test_failed_forced_reconstruction_invalidates_old_report(
    setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute(setup)

    identity = "145-case-002"

    assert setup["store"].checkpoint_path(identity).exists()

    def verify(
        journal: Any,
        execution_id: str,
    ) -> CombinedEvidenceReport:
        report = successful_report(execution_id)

        if execution_id == identity:
            return replace(
                report,
                physical_passed=False,
                integrity_passed=False,
                issues=("forced_verification_failure",),
            )

        return report

    monkeypatch.setattr(
        resume,
        "verify_one_execution",
        verify,
    )

    forced = execute(
        setup,
        force_reconstruction=True,
    )

    assert forced.failed_reports == 1

    assert not setup["store"].checkpoint_path(identity).exists()

    with pytest.raises(EvidenceIntegrityError):
        require_verified_population(
            forced.reports,
            setup["journal"].identities,
        )

    repeated = execute(setup)

    assert repeated.cache_hits == 2
    assert repeated.reconstructed_executions == 1
    assert repeated.failed_reports == 1


def test_unexpected_forced_failure_cannot_reuse_old_report(
    setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute(setup)

    def fail(
        journal: Any,
        identity: str,
    ) -> CombinedEvidenceReport:
        raise RuntimeError("Injected unexpected failure")

    monkeypatch.setattr(
        resume,
        "verify_one_execution",
        fail,
    )

    with pytest.raises(
        RuntimeError,
        match="Injected unexpected failure",
    ):
        execute(
            setup,
            force_reconstruction=True,
        )

    assert not list(setup["store"].root.glob("*.json"))


def test_stale_checkpoint_removed_before_failed_reconstruction(
    setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute(setup)

    identity = "145-case-002"

    path = setup["journal"].executions_root / identity / "final.json"

    original = path.read_bytes()

    path.write_text('{"modified":true}')

    def fail(
        journal: Any,
        execution_id: str,
    ) -> CombinedEvidenceReport:
        raise RuntimeError("Injected stale evidence failure")

    with monkeypatch.context() as context:
        context.setattr(
            resume,
            "verify_one_execution",
            fail,
        )

        with pytest.raises(
            RuntimeError,
            match="stale evidence failure",
        ):
            execute(setup)

    assert not setup["store"].checkpoint_path(identity).exists()

    path.write_bytes(original)

    result = execute(setup)

    assert result.cache_hits == 2
    assert result.reconstructed_executions == 1
    assert result.failed_reports == 0


@pytest.mark.parametrize(
    "changed_context",
    ["verifier", "plan"],
)
def test_context_change_prevents_checkpoint_publication(
    setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    changed_context: str,
) -> None:
    def mutate(
        journal: Any,
        identity: str,
    ) -> CombinedEvidenceReport:
        setup[changed_context]["value"] = "f" * 64

        return successful_report(identity)

    monkeypatch.setattr(
        resume,
        "verify_one_execution",
        mutate,
    )

    with pytest.raises(
        FingerprintError,
        match="changed during verification",
    ):
        execute(setup)

    assert not list(setup["store"].root.glob("*.json"))


def test_interrupted_forced_run_retains_only_fresh_reports(
    setup: dict[str, Any],
) -> None:
    execute(setup)

    def interrupt(
        event: resume.ResumeProgress,
    ) -> None:
        if event.completed == 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        execute(
            setup,
            force_reconstruction=True,
            progress=interrupt,
        )

    published = {path.stem for path in setup["store"].root.glob("*.json")}

    assert published == {"145-case-001"}

    result = execute(setup)

    assert result.cache_hits == 1
    assert result.reconstructed_executions == 2
    assert result.failed_reports == 0
