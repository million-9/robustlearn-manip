"""Execution-level parallel evidence verification.

This module changes orchestration, not physical verification semantics.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass

from robustlearn.prospective_recovery_evidence import (
    CombinedEvidenceReport,
    verify_combined_report,
)
from robustlearn.prospective_recovery_integrity import (
    verify_execution_report,
)
from robustlearn.prospective_recovery_journal import ExecutionJournal
from robustlearn.prospective_recovery_runner import Scenario

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True)
class VerificationProgress:
    """Parent-process progress for completed verification tasks."""

    execution_id: str
    outcome: str | None
    integrity_passed: bool
    completed: int
    total: int
    execution_boundaries: int
    verified_boundaries: int
    elapsed_seconds: float
    boundaries_per_second: float
    estimated_remaining_seconds: float
    failed_reports: int

    @property
    def fraction(self) -> float:
        return self.completed / self.total


ProgressCallback = Callable[[VerificationProgress], None]


def validate_worker_count(workers: int) -> None:
    """Reject invalid or excessive worker configurations."""
    if type(workers) is not int or workers < 1:
        raise ValueError("Worker count must be a positive integer")

    available = len(os.sched_getaffinity(0))

    if workers > available:
        raise ValueError(f"Requested {workers} workers; only {available} CPUs available")


def validate_worker_environment() -> None:
    """Require bounded numerical-library threads before spawning."""
    invalid = [name for name in THREAD_VARIABLES if os.environ.get(name) != "1"]

    if invalid:
        raise ValueError(
            "Parallel verification requires single-threaded "
            "numerical libraries: " + ", ".join(invalid)
        )


def validate_population(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
) -> tuple[str, ...]:
    """Bind the requested population to the exact journal plan."""
    population = journal.reconcile()

    identities = tuple(scenario.execution_id for scenario in scenarios)

    if not identities:
        raise ValueError("Empty verification population")

    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate verification identity")

    if len(identities) != population.planned_total:
        raise ValueError("Verification population size mismatch")

    plan = json.loads((journal.root / "planned-executions.json").read_text())

    expected = {entry["execution_id"]: entry["scenario"] for entry in plan["executions"]}

    requested = {
        scenario.execution_id: json.loads(json.dumps(asdict(scenario), allow_nan=False))
        for scenario in scenarios
    }

    if requested != expected:
        raise ValueError("Verification scenario definitions differ")

    return identities


def verify_one_execution(
    journal: ExecutionJournal,
    identity: str,
) -> CombinedEvidenceReport:
    """Execute the existing structural and physical verification."""
    structural = verify_execution_report(
        journal,
        identity,
    )

    return verify_combined_report(
        journal,
        structural,
    )


def print_verification_progress(
    progress: VerificationProgress,
) -> None:
    """Display concise verification progress in the parent process."""
    status = "PASS" if progress.integrity_passed else "FAIL"

    print(
        f"[{progress.completed}/{progress.total}] "
        f"{progress.execution_id} | {status} | "
        f"{progress.outcome or 'unknown'} | "
        f"{progress.execution_boundaries:,} boundaries | "
        f"{progress.fraction:.1%} complete | "
        f"{progress.boundaries_per_second:,.0f}/s | "
        f"elapsed={progress.elapsed_seconds:.1f}s | "
        f"ETA~{progress.estimated_remaining_seconds:.1f}s",
        flush=True,
    )


def verify_combined_population_parallel(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
    *,
    workers: int = 1,
    progress: ProgressCallback | None = None,
) -> tuple[CombinedEvidenceReport, ...]:
    """Verify all planned executions with deterministic report ordering.

    Expected evidence validation errors remain failed reports.
    Unexpected worker or callback errors propagate to the caller.
    An incomplete report population is never returned as success.
    """
    validate_worker_count(workers)

    if workers > 1:
        validate_worker_environment()

    identities = validate_population(
        journal,
        scenarios,
    )

    reports: dict[str, CombinedEvidenceReport] = {}

    verified_boundaries = 0
    failed_reports = 0

    start = time.perf_counter()

    def accept(
        identity: str,
        report: CombinedEvidenceReport,
    ) -> None:
        nonlocal verified_boundaries, failed_reports

        if report.execution_id != identity:
            raise RuntimeError("Worker report identity mismatch")

        if identity in reports:
            raise RuntimeError("Duplicate worker report")

        reports[identity] = report

        if report.integrity_passed:
            verified_boundaries += report.reconstructed_boundaries
        else:
            failed_reports += 1

        elapsed = max(
            time.perf_counter() - start,
            1e-12,
        )

        completed = len(reports)

        if progress is not None:
            progress(
                VerificationProgress(
                    execution_id=identity,
                    outcome=report.outcome,
                    integrity_passed=report.integrity_passed,
                    completed=completed,
                    total=len(identities),
                    execution_boundaries=(report.reconstructed_boundaries),
                    verified_boundaries=verified_boundaries,
                    elapsed_seconds=elapsed,
                    boundaries_per_second=(verified_boundaries / elapsed),
                    estimated_remaining_seconds=(
                        elapsed / completed * (len(identities) - completed)
                    ),
                    failed_reports=failed_reports,
                )
            )

    if workers == 1:
        for identity in identities:
            accept(
                identity,
                verify_one_execution(journal, identity),
            )

    else:
        executor = ProcessPoolExecutor(
            max_workers=min(workers, len(identities)),
            mp_context=multiprocessing.get_context("spawn"),
        )

        try:
            futures = {
                executor.submit(
                    verify_one_execution,
                    journal,
                    identity,
                ): identity
                for identity in identities
            }

            for future in as_completed(futures):
                accept(
                    futures[future],
                    future.result(),
                )

        except BaseException:
            executor.shutdown(
                wait=True,
                cancel_futures=True,
            )
            raise

        else:
            executor.shutdown(wait=True)

    if set(reports) != set(identities):
        raise RuntimeError("Incomplete verification population")

    return tuple(reports[identity] for identity in identities)
