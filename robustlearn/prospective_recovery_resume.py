"""Resumable, fingerprint-bound execution evidence verification."""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from robustlearn.prospective_recovery_checkpoint import (
    VerificationBinding,
    VerificationCheckpointStore,
)
from robustlearn.prospective_recovery_evidence import (
    CombinedEvidenceReport,
)
from robustlearn.prospective_recovery_fingerprint import (
    FingerprintError,
    build_binding,
    fingerprint_plan,
    fingerprint_verifier,
)
from robustlearn.prospective_recovery_journal import ExecutionJournal
from robustlearn.prospective_recovery_parallel import (
    validate_population,
    validate_worker_count,
    validate_worker_environment,
    verify_one_execution,
)
from robustlearn.prospective_recovery_runner import Scenario


@dataclass(frozen=True)
class ResumeProgress:
    execution_id: str
    outcome: str | None
    integrity_passed: bool
    source: str
    completed: int
    total: int
    cache_hits: int
    reconstructed_executions: int
    failed_reports: int
    verified_boundaries: int
    reconstructed_boundaries: int
    elapsed_seconds: float
    estimated_remaining_seconds: float

    @property
    def fraction(self) -> float:
        return self.completed / self.total


@dataclass(frozen=True)
class ResumeResult:
    reports: tuple[CombinedEvidenceReport, ...]
    cache_hits: int
    reconstructed_executions: int
    failed_reports: int
    verified_boundaries: int
    reconstructed_boundaries: int
    elapsed_seconds: float


ResumeCallback = Callable[[ResumeProgress], None]


def print_resume_progress(event: ResumeProgress) -> None:
    status = "PASS" if event.integrity_passed else "FAIL"

    rate = event.reconstructed_boundaries / max(event.elapsed_seconds, 1e-12)

    print(
        f"[{event.completed}/{event.total}] "
        f"{event.execution_id} | {event.source} | "
        f"{status} | {event.outcome or 'unknown'} | "
        f"{event.fraction:.1%} | "
        f"cached={event.cache_hits} | "
        f"reconstructed={event.reconstructed_executions} | "
        f"failed={event.failed_reports} | "
        f"verified={event.verified_boundaries:,} boundaries | "
        f"reconstructed={rate:,.0f}/s | "
        f"elapsed={event.elapsed_seconds:.1f}s | "
        f"ETA~{event.estimated_remaining_seconds:.1f}s",
        flush=True,
    )


def validate_checkpoint_location(
    journal: ExecutionJournal,
    store: VerificationCheckpointStore,
    repository_root: Path,
) -> None:
    """Keep checkpoint writes outside evidence and production source."""
    cache = store.root.resolve()

    protected = (
        journal.root.resolve(),
        repository_root.resolve(),
    )

    for root in protected:
        if cache == root or root in cache.parents or cache in root.parents:
            raise ValueError("Checkpoint directory overlaps protected input")


def verify_population_resumable(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
    *,
    repository_root: Path,
    checkpoint_store: VerificationCheckpointStore,
    workers: int = 1,
    force_reconstruction: bool = False,
    progress: ResumeCallback | None = None,
) -> ResumeResult:
    """Verify a complete finalized population with safe checkpoint reuse.

    The journal, production source and runtime must remain quiescent
    throughout verification. This is not an immutable snapshot system.

    No successful result is returned after an unexpected worker,
    checkpoint, fingerprint or callback error.
    """
    validate_worker_count(workers)

    if workers > 1:
        validate_worker_environment()

    validate_checkpoint_location(
        journal,
        checkpoint_store,
        repository_root,
    )

    start = time.perf_counter()

    identities = validate_population(journal, scenarios)
    population = journal.reconcile()

    if population.completed != len(identities):
        raise ValueError("Resumable verification requires finalized executions")

    verifier = fingerprint_verifier(repository_root)
    plan = fingerprint_plan(journal)

    bindings: dict[str, VerificationBinding] = {}
    reports: dict[str, CombinedEvidenceReport] = {}

    cache_hits = 0
    reconstructed_executions = 0
    failed_reports = 0
    verified_boundaries = 0
    reconstructed_boundaries = 0

    def current_binding(identity: str) -> VerificationBinding:
        return build_binding(
            journal,
            identity,
            verifier_sha256=verifier,
            plan_sha256=plan,
        )

    def assert_context_unchanged() -> None:
        if fingerprint_plan(journal) != plan:
            raise FingerprintError("Journal plan changed during verification")

        if fingerprint_verifier(repository_root) != verifier:
            raise FingerprintError("Verifier changed during verification")

    def accept(
        identity: str,
        report: CombinedEvidenceReport,
        *,
        cached: bool,
    ) -> None:
        nonlocal cache_hits, reconstructed_executions
        nonlocal failed_reports, verified_boundaries
        nonlocal reconstructed_boundaries

        if identity != report.execution_id:
            raise RuntimeError("Report identity mismatch")

        if identity in reports:
            raise RuntimeError("Duplicate verification report")

        if current_binding(identity) != bindings[identity]:
            raise FingerprintError(f"Evidence changed during verification: {identity}")

        successful = (
            report.structural_passed
            and report.physical_passed
            and report.integrity_passed
            and not report.issues
        )

        if cached:
            if not successful:
                raise RuntimeError("Invalid cached verification result")

            cache_hits += 1

        else:
            reconstructed_executions += 1

            if successful:
                assert_context_unchanged()

                checkpoint_store.save(
                    bindings[identity],
                    report,
                )

                reconstructed_boundaries += report.reconstructed_boundaries

        if successful:
            verified_boundaries += report.reconstructed_boundaries
        else:
            failed_reports += 1

        reports[identity] = report

        elapsed = time.perf_counter() - start
        completed = len(reports)

        if progress is not None:
            progress(
                ResumeProgress(
                    execution_id=identity,
                    outcome=report.outcome,
                    integrity_passed=successful,
                    source=("CACHE" if cached else "RECONSTRUCTED"),
                    completed=completed,
                    total=len(identities),
                    cache_hits=cache_hits,
                    reconstructed_executions=(reconstructed_executions),
                    failed_reports=failed_reports,
                    verified_boundaries=verified_boundaries,
                    reconstructed_boundaries=(reconstructed_boundaries),
                    elapsed_seconds=elapsed,
                    estimated_remaining_seconds=(
                        elapsed / completed * (len(identities) - completed)
                    ),
                )
            )

    pending: list[str] = []

    for identity in identities:
        binding = current_binding(identity)
        bindings[identity] = binding

        cached_report = None if force_reconstruction else checkpoint_store.load(binding)

        if cached_report is None:
            checkpoint_store.invalidate(identity)
            pending.append(identity)
        else:
            accept(
                identity,
                cached_report,
                cached=True,
            )

    assert_context_unchanged()

    if workers == 1:
        for identity in pending:
            accept(
                identity,
                verify_one_execution(journal, identity),
                cached=False,
            )

    elif pending:
        executor = ProcessPoolExecutor(
            max_workers=min(workers, len(pending)),
            mp_context=multiprocessing.get_context("spawn"),
        )

        try:
            futures = {
                executor.submit(
                    verify_one_execution,
                    journal,
                    identity,
                ): identity
                for identity in pending
            }

            for future in as_completed(futures):
                accept(
                    futures[future],
                    future.result(),
                    cached=False,
                )

        except BaseException:
            executor.shutdown(
                wait=True,
                cancel_futures=True,
            )
            raise

        else:
            executor.shutdown(wait=True)

    assert_context_unchanged()

    for identity in identities:
        if current_binding(identity) != bindings[identity]:
            raise FingerprintError(f"Evidence changed before final aggregation: {identity}")

    assert_context_unchanged()

    if set(reports) != set(identities):
        raise RuntimeError("Incomplete resumable verification population")

    if cache_hits + reconstructed_executions != len(identities):
        raise RuntimeError("Verification source accounting mismatch")

    return ResumeResult(
        reports=tuple(reports[identity] for identity in identities),
        cache_hits=cache_hits,
        reconstructed_executions=reconstructed_executions,
        failed_reports=failed_reports,
        verified_boundaries=verified_boundaries,
        reconstructed_boundaries=reconstructed_boundaries,
        elapsed_seconds=time.perf_counter() - start,
    )
