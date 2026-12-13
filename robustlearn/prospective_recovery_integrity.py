"""Read-only reconciliation of persisted prospective execution evidence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robustlearn.prospective_recovery_journal import (
    SCHEMA_VERSION,
    ExecutionJournal,
    JournalStatus,
    read_json,
    validate_identity,
)
from robustlearn.prospective_recovery_runner import (
    Outcome,
    Scenario,
)

MAXIMUM_EPISODE_STEPS = 12000


class EvidenceIntegrityError(ValueError):
    """Persisted execution evidence is internally inconsistent."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceIntegrityError(message)


def count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise EvidenceIntegrityError("Invalid nonnegative counter")

    return value


def vector(
    value: Any,
    dimension: int,
) -> tuple[float, ...]:
    require(
        isinstance(value, list),
        "Expected serialized vector",
    )

    require(
        len(value) == dimension,
        "Incorrect vector dimension",
    )

    result = []

    for element in value:
        require(
            type(element) in (int, float),
            "Invalid vector element",
        )

        number = float(element)

        require(
            math.isfinite(number),
            "Nonfinite vector element",
        )

        result.append(number)

    return tuple(result)


@dataclass
class ReconstructedAccounting:
    results: int = 0
    planned_steps: int = 0
    attempted_steps: int = 0
    observed_completed_steps: int = 0
    captured_steps: int = 0
    uncaptured_physics_steps: int = 0
    accounting_uncertain_attempts: int = 0
    errors: list[str] = field(default_factory=list)

    def verify_against(
        self,
        stored: dict[str, Any],
    ) -> None:
        for name in (
            "results",
            "planned_steps",
            "attempted_steps",
            "observed_completed_steps",
            "captured_steps",
            "uncaptured_physics_steps",
            "accounting_uncertain_attempts",
        ):
            require(
                getattr(self, name) == count(stored[name]),
                f"Accounting mismatch: {name}",
            )

        require(
            self.errors == stored["errors"],
            "Accounting error records disagree",
        )


@dataclass(frozen=True)
class VerifiedInterval:
    interval_number: int
    phase: str
    start_step: int
    end_step: int
    captured_steps: int
    applied_command_checks: int
    error: str | None


def verify_interval(
    payload: dict[str, Any],
    command: dict[str, Any],
    *,
    expected_number: int,
    expected_start: int,
    accounting: ReconstructedAccounting,
) -> VerifiedInterval:
    """Verify one returned interval independently of final totals."""

    number = count(payload["interval_number"])
    start = count(payload["start_step"])

    require(
        number == expected_number,
        "Interval sequence mismatch",
    )

    require(
        start == expected_start,
        "Noncontiguous interval start",
    )

    phase = payload["phase"]

    require(
        phase in {"generation", "recovery"},
        "Invalid interval phase",
    )

    require(
        phase == command["phase"],
        "Command phase mismatch",
    )

    require(
        start == command["start_step"],
        "Command start mismatch",
    )

    require(
        payload["requested_absolute_target_rad"] == command["requested_absolute_target_rad"],
        "Requested target mismatch",
    )

    requested_target = payload["requested_absolute_target_rad"]
    requested_action = payload["requested_action_rad"]
    mode = payload["requested_action_mode"]

    if requested_target is not None:
        vector(requested_target, 7)

    if requested_action is not None:
        vector(requested_action, 7)

        require(
            mode == "absolute",
            "Unexpected primary action mode",
        )

        require(
            requested_action == requested_target,
            "Absolute action and target disagree",
        )

    planned = count(payload["planned_steps"])
    attempted = count(payload["attempted_steps"])

    observed = count(payload["observed_completed_physics_steps"])

    captured = count(payload["captured_steps"])

    uncaptured = count(payload["uncaptured_physics_steps"])

    uncertain = count(payload["accounting_uncertain_attempts"])

    error = payload["error"]

    require(
        error is None or isinstance(error, str),
        "Invalid interval error",
    )

    require(
        captured == count(command["captured_steps"]),
        "Command captured-step mismatch",
    )

    require(
        observed == count(command["observed_completed_steps"]),
        "Command observed-step mismatch",
    )

    require(
        uncertain == count(command["accounting_uncertain_attempts"]),
        "Command uncertain-attempt mismatch",
    )

    require(
        error == command["error"],
        "Command error mismatch",
    )

    require(
        captured <= observed <= attempted <= planned,
        "Invalid physics accounting order",
    )

    require(
        uncaptured == observed - captured,
        "Uncaptured physics count mismatch",
    )

    require(
        uncertain <= attempted,
        "Invalid uncertain-attempt count",
    )

    transitions = payload["transitions"]

    require(
        isinstance(transitions, list),
        "Invalid transition collection",
    )

    require(
        len(transitions) == captured,
        "Transition count mismatch",
    )

    if error is None:
        require(
            captured > 0,
            "Empty error-free interval",
        )

        require(
            captured == observed == attempted and uncertain == 0 and uncaptured == 0,
            "Incomplete error-free interval",
        )

    end = start + captured

    require(
        end <= MAXIMUM_EPISODE_STEPS,
        "Episode horizon exceeded",
    )

    for offset, transition in enumerate(
        transitions,
        start=1,
    ):
        step = start + offset

        boundary = transition["boundary"]
        telemetry = boundary["telemetry"]
        observation = boundary["observation"]
        decision = boundary["decision"]
        measurement = transition["measurement"]

        require(
            all(
                type(value) is int and value == step
                for value in (
                    transition["physics_step"],
                    telemetry["physics_step"],
                    observation["physics_step"],
                    decision["physics_step"],
                    measurement["physics_step"],
                )
            ),
            "Physics boundary identity mismatch",
        )

        applied = vector(
            transition["applied_command"],
            8,
        )

        recorded = vector(
            telemetry["transition"]["actuator_controls"],
            8,
        )

        require(
            applied == recorded,
            "Applied command and telemetry disagree",
        )

        if offset < captured:
            require(
                not decision["terminated"] and not decision["truncated"],
                "Physics continued after terminal boundary",
            )

    if error is None:
        require(
            payload["final_decision"]["physics_step"] == end,
            "Interval final decision step mismatch",
        )

        require(
            payload["final_decision"] == transitions[-1]["boundary"]["decision"],
            "Interval final decision disagrees with telemetry",
        )

    accounting.results += 1
    accounting.planned_steps += planned
    accounting.attempted_steps += attempted
    accounting.observed_completed_steps += observed
    accounting.captured_steps += captured
    accounting.uncaptured_physics_steps += uncaptured
    accounting.accounting_uncertain_attempts += uncertain

    if error is not None:
        accounting.errors.append(error)

    return VerifiedInterval(
        interval_number=number,
        phase=phase,
        start_step=start,
        end_step=end,
        captured_steps=captured,
        applied_command_checks=captured,
        error=error,
    )


@dataclass(frozen=True)
class ExecutionIntegrityReport:
    execution_id: str
    journal_status: str
    outcome: str | None
    interval_files: int
    captured_physics_steps: int
    generation_steps: int
    recovery_steps: int
    applied_command_checks: int
    final_accounting_reconciled: bool
    unresolved_interval: bool
    integrity_passed: bool
    issues: tuple[str, ...]


def verify_envelope(
    journal: ExecutionJournal,
    identity: str,
    path: Path,
) -> dict[str, Any]:
    envelope = read_json(path)

    require(
        isinstance(envelope, dict),
        "Invalid evidence envelope",
    )

    require(
        set(envelope)
        == {
            "schema_version",
            "protocol_sha256",
            "supplement_sha256",
            "execution_id",
            "payload",
        },
        "Unexpected evidence envelope schema",
    )

    require(
        envelope["schema_version"] == SCHEMA_VERSION,
        "Evidence schema version mismatch",
    )

    require(
        envelope["execution_id"] == identity,
        "Evidence execution identity mismatch",
    )

    require(
        envelope["protocol_sha256"] == journal.protocol_sha256,
        "Evidence protocol mismatch",
    )

    require(
        envelope["supplement_sha256"] == journal.supplement_sha256,
        "Evidence supplement mismatch",
    )

    payload = envelope["payload"]

    if not isinstance(payload, dict):
        raise EvidenceIntegrityError("Invalid evidence payload")

    return payload


def verify_execution(
    journal: ExecutionJournal,
    identity: str,
) -> ExecutionIntegrityReport:
    """Reconcile a finalized execution without modifying its journal."""

    validate_identity(identity)

    status = journal.status(identity)

    if status.status is not JournalStatus.COMPLETED:
        return ExecutionIntegrityReport(
            execution_id=identity,
            journal_status=status.status.value,
            outcome=None,
            interval_files=0,
            captured_physics_steps=0,
            generation_steps=0,
            recovery_steps=0,
            applied_command_checks=0,
            final_accounting_reconciled=False,
            unresolved_interval=False,
            integrity_passed=False,
            issues=("execution_not_finalized",),
        )

    final = journal.read_final(identity)

    outcome = Outcome(final["outcome"])

    directory = journal.executions_root / identity
    interval_root = directory / "intervals"

    commands = final["commands"]

    require(
        isinstance(commands, list),
        "Invalid final command collection",
    )

    expected_names = {f"interval-{number:04d}.json" for number in range(1, len(commands) + 1)}

    actual_names = (
        {path.name for path in interval_root.iterdir()} if interval_root.is_dir() else set()
    )

    require(
        actual_names == expected_names,
        "Missing or unexpected interval files",
    )

    generation = ReconstructedAccounting()
    recovery = ReconstructedAccounting()

    expected_step = 0
    applied_checks = 0

    recovery_started = False
    terminal_reached = False

    last_measurement = None
    last_decision = None

    handoff = final["handoff"]

    handoff_step = None if handoff is None else count(handoff["measurement"]["physics_step"])

    for number, command in enumerate(
        commands,
        start=1,
    ):
        require(
            not terminal_reached,
            "Interval executed after terminal decision",
        )

        path = interval_root / f"interval-{number:04d}.json"

        require(
            path.is_file() and not path.is_symlink(),
            "Invalid interval file",
        )

        payload = verify_envelope(
            journal,
            identity,
            path,
        )

        phase = payload["phase"]

        if phase == "recovery":
            require(
                handoff_step is not None,
                "Recovery interval without handoff",
            )

            require(
                final["screening_eligible"] is True,
                "Recovery without screening eligibility",
            )

            if not recovery_started:
                require(
                    expected_step == handoff_step,
                    "Recovery did not start at handoff",
                )

                recovery_started = True

            accounting = recovery

        else:
            require(
                phase == "generation",
                "Unknown execution phase",
            )

            require(
                not recovery_started,
                "Generation resumed after recovery",
            )

            accounting = generation

        interval = verify_interval(
            payload,
            command,
            expected_number=number,
            expected_start=expected_step,
            accounting=accounting,
        )

        expected_step = interval.end_step

        applied_checks += interval.applied_command_checks

        if payload["transitions"]:
            last = payload["transitions"][-1]

            last_measurement = last["measurement"]
            last_decision = last["boundary"]["decision"]

        decision = payload["final_decision"]

        terminal_reached = bool(decision["terminated"] or decision["truncated"])

        if interval.error is not None:
            require(
                number == len(commands),
                "Execution continued after interval error",
            )

    generation.verify_against(final["generation_accounting"])

    require(
        final["generation_accounting"]["initial_step"] == 0,
        "Invalid generation initial step",
    )

    stored_recovery = final["recovery_accounting"]

    if stored_recovery is None:
        require(
            recovery.results == 0,
            "Missing recovery accounting",
        )

    else:
        recovery.verify_against(stored_recovery)

        require(
            handoff_step is not None,
            "Recovery accounting without handoff",
        )

        require(
            stored_recovery["initial_step"] == handoff_step,
            "Invalid recovery accounting initial step",
        )

    if handoff_step is not None:
        require(
            generation.captured_steps == handoff_step,
            "Handoff generation accounting mismatch",
        )

        require(
            handoff["remaining_episode_steps"] == MAXIMUM_EPISODE_STEPS - handoff_step,
            "Handoff remaining horizon mismatch",
        )

    require(
        generation.captured_steps + recovery.captured_steps == expected_step,
        "Total captured-step mismatch",
    )

    unresolved = final["pending_interval_start_step"] is not None

    issues = []

    if unresolved:
        issues.append("unresolved_interval")

    if outcome in {
        Outcome.INTERRUPTED,
        Outcome.EXECUTION_ERROR,
        Outcome.INTEGRITY_FAILURE,
    }:
        issues.append(outcome.value)

    for stored in (
        final["generation_accounting"],
        stored_recovery,
    ):
        if stored is None:
            continue

        for name in (
            "uncaptured_attempts",
            "uncaptured_physics_steps",
            "accounting_uncertain_attempts",
        ):
            if count(stored[name]) != 0:
                issues.append(name)

        if stored["errors"]:
            issues.append("runtime_accounting_errors")

        if stored["integrity_violations"]:
            issues.append("recorded_integrity_violations")

        if not (
            stored["attempted_steps"]
            == stored["observed_completed_steps"]
            == stored["captured_steps"]
        ):
            issues.append("incomplete_physics_accounting")

    if not issues and last_measurement is not None:
        require(
            final["final_measurement"] == last_measurement,
            "Final measurement mismatch",
        )

        if last_decision is None:
            raise EvidenceIntegrityError("Missing final boundary decision")

        require(
            final["termination_reason"] == last_decision["reason"],
            "Final termination reason mismatch",
        )

        require(
            final["terminated"] == last_decision["terminated"],
            "Final terminated flag mismatch",
        )

        require(
            final["truncated"] == last_decision["truncated"],
            "Final truncated flag mismatch",
        )

    return ExecutionIntegrityReport(
        execution_id=identity,
        journal_status=status.status.value,
        outcome=outcome.value,
        interval_files=len(commands),
        captured_physics_steps=expected_step,
        generation_steps=generation.captured_steps,
        recovery_steps=recovery.captured_steps,
        applied_command_checks=applied_checks,
        final_accounting_reconciled=True,
        unresolved_interval=unresolved,
        integrity_passed=not issues,
        issues=tuple(sorted(set(issues))),
    )


def verify_execution_report(
    journal: ExecutionJournal,
    identity: str,
) -> ExecutionIntegrityReport:
    """Preserve structural verification failure semantics."""
    try:
        report = verify_execution(
            journal,
            identity,
        )

    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        OverflowError,
        AttributeError,
    ) as error:
        report = ExecutionIntegrityReport(
            execution_id=identity,
            journal_status="verification_failed",
            outcome=None,
            interval_files=0,
            captured_physics_steps=0,
            generation_steps=0,
            recovery_steps=0,
            applied_command_checks=0,
            final_accounting_reconciled=False,
            unresolved_interval=False,
            integrity_passed=False,
            issues=(f"{type(error).__name__}:{error}",),
        )

    return report


def verify_population(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
) -> tuple[ExecutionIntegrityReport, ...]:
    """Preserve every planned execution in the verification report."""

    population = journal.reconcile()

    identities = [scenario.execution_id for scenario in scenarios]

    require(
        len(identities) == population.planned_total,
        "Verification population size mismatch",
    )

    require(
        len(set(identities)) == len(identities),
        "Duplicate verification execution identity",
    )

    reports = []

    for identity in identities:
        reports.append(verify_execution_report(journal, identity))

    return tuple(reports)
