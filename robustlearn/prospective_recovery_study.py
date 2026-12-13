"""Journal-backed execution of the frozen prospective study."""

from __future__ import annotations

from pathlib import Path

from robustlearn.bc_represented_inference import BCRepresentedInference
from robustlearn.prospective_recovery_journal import (
    ExecutionJournal,
    JournalStatus,
)
from robustlearn.prospective_recovery_protocol import (
    FrozenStudy,
    verify_file,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    EpisodeRecord,
    Outcome,
    Scenario,
    run_episode,
)
from robustlearn.v2_execution import ExecutionResult


class StudyExecutor:
    """Single-writer execution entry point with mandatory reset validation."""

    def __init__(
        self,
        study: FrozenStudy,
        journal_root: Path,
    ) -> None:
        self.study = study

        self.journal = ExecutionJournal(
            journal_root,
            protocol_sha256=study.protocol_sha256,
            supplement_sha256=study.supplement_sha256,
            scenarios=study.executions,
        )

        self._policies: dict[int, BCRepresentedInference] = {}

    def initialize(self) -> None:
        self.journal.initialize()

    def _policy(
        self,
        scenario: Scenario,
    ) -> BCRepresentedInference | None:
        if scenario.cohort is not Cohort.HISTORICAL:
            return None

        seed = scenario.checkpoint_training_seed

        if seed is None:
            raise ValueError("Missing historical checkpoint seed")

        path, expected = self.study.checkpoints[seed]

        verify_file(path, expected)

        if seed not in self._policies:
            self._policies[seed] = BCRepresentedInference(
                path,
                expected_dataset_sha256=self.study.dataset_sha256,
            )

        return self._policies[seed]

    def _persist(
        self,
        record: EpisodeRecord,
        result: ExecutionResult | None,
    ) -> None:
        if result is not None:
            self.journal.record_interval(record, result)

        self.journal.checkpoint(record)

    def execute(
        self,
        scenario: Scenario,
    ) -> EpisodeRecord:
        """Execute one planned identity exactly once."""

        self.journal.verify_plan()

        if scenario not in self.study.executions:
            raise ValueError("Execution absent from frozen study")

        if scenario.reserved_confirmatory:
            raise ValueError("Reserved execution forbidden")

        status = self.journal.status(scenario.execution_id)

        if status.status is not JournalStatus.PLANNED:
            raise FileExistsError("Execution already started or completed")

        self.journal.start(scenario)

        try:
            policy = self._policy(scenario)
        except Exception as error:
            record = EpisodeRecord(scenario)

            record.finish(
                Outcome.EXECUTION_ERROR,
                f"checkpoint_loading_failed:{type(error).__name__}:{error}",
            )

            self.journal.finalize(record)

            return record

        record = run_episode(
            scenario,
            historical_policy=policy,
            reset_validator=self.study.verify_reset,
            progress_callback=self._persist,
        )

        # A caught interruption may have occurred inside an active
        # physics interval. Do not invent completed-step accounting.
        if record.pending_interval_start_step is not None:
            if record.outcome not in (
                Outcome.INTERRUPTED,
                Outcome.EXECUTION_ERROR,
            ):
                record.finish(
                    Outcome.INTEGRITY_FAILURE,
                    "unresolved_execution_interval",
                )

        self.journal.finalize(record)

        return record
