"""Combined read-only verification of prospective execution evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robustlearn.prospective_recovery import (
    LoadPeaks,
    PhysicalMeasurement,
)
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
    ExecutionIntegrityReport,
    require,
    verify_envelope,
    verify_population,
)
from robustlearn.prospective_recovery_journal import ExecutionJournal
from robustlearn.prospective_recovery_physical_integrity import (
    IndependentTermination,
    close,
    compare_measurement,
    physical_array,
    physically_qualified,
    verify_physical_transition,
)
from robustlearn.prospective_recovery_runner import Scenario
from robustlearn.v2_termination import DEFAULT_TERMINATION_CONFIG

CONFIG = DEFAULT_TERMINATION_CONFIG

PHYSICS_TIMESTEP_S = 0.002
TIME_ATOL_S = 1e-8


def fingerprint(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def verify_transition_timing(
    boundary: dict[str, Any],
) -> None:
    telemetry = boundary["telemetry"]
    current = telemetry["current"]
    transition = telemetry["transition"]
    observation = boundary["observation"]

    step = telemetry["physics_step"]

    require(
        type(step) is int and step > 0,
        "Expected completed physics transition",
    )

    require(
        transition["kind"] == "completed_transition",
        "Invalid transition sample kind",
    )

    require(
        observation["sample_kind"] == transition["kind"],
        "Observation sample kind mismatch",
    )

    expected_end = step * PHYSICS_TIMESTEP_S
    expected_start = (step - 1) * PHYSICS_TIMESTEP_S

    for value, expected in (
        (current["time_s"], expected_end),
        (transition["available_time_s"], expected_end),
        (transition["transition_end_s"], expected_end),
        (transition["transition_start_s"], expected_start),
        (transition["configuration_time_s"], expected_start),
        (observation["time_s"], expected_end),
        (
            observation["wrench_configuration_time_s"],
            expected_start,
        ),
    ):
        require(
            type(value) in (float, int),
            "Invalid telemetry timestamp",
        )

        close(
            float(value),
            expected,
            message="Telemetry timestamp mismatch",
            atol=TIME_ATOL_S,
            rtol=0.0,
        )

    require(
        observation["telemetry_sha256"] == telemetry["contract_sha256"],
        "Observation telemetry fingerprint mismatch",
    )


def verify_actuator_boundary(
    boundary: dict[str, Any],
    applied_command: Any,
    expected_context: dict[str, Any],
) -> None:
    context = boundary["actuator_context"]

    require(
        context == expected_context,
        "Actuator context changed during execution",
    )

    arm_ids = context["arm_ids"]

    require(
        isinstance(arm_ids, list)
        and len(arm_ids) == 7
        and all(type(item) is int for item in arm_ids)
        and len(set(arm_ids)) == 7
        and all(0 <= item < 8 for item in arm_ids),
        "Invalid actuator mapping",
    )

    lower = physical_array(
        context["lower"],
        (8,),
    )

    upper = physical_array(
        context["upper"],
        (8,),
    )

    command = physical_array(
        applied_command,
        (8,),
    )

    require(
        bool(np.all(lower <= upper)),
        "Invalid actuator bounds",
    )

    require(
        bool(np.all(command >= lower) and np.all(command <= upper)),
        "Applied command outside actuator bounds",
    )

    previous = physical_array(
        boundary["telemetry"]["current"]["previous_arm_targets_rad"],
        (7,),
    )

    require(
        bool(np.array_equal(command[arm_ids], previous)),
        "Applied arm command and current targets disagree",
    )


def verify_outcome(
    final: dict[str, Any],
    decision: dict[str, Any] | None,
    measurement: PhysicalMeasurement | None,
    *,
    recovery_steps: int,
    hold_checks: int,
) -> None:
    outcome = final["outcome"]

    if outcome == "strict_success":
        if decision is None or measurement is None:
            raise EvidenceIntegrityError("Successful execution lacks terminal evidence")

        require(
            final["screening_eligible"] is True,
            "Success without screening eligibility",
        )

        require(
            recovery_steps > 0,
            "Success without recovery physics",
        )

        require(
            decision["reason"] == "success"
            and decision["terminated"] is True
            and decision["truncated"] is False,
            "Strict success terminal decision mismatch",
        )

        require(
            physically_qualified(measurement),
            "Strict success physical qualification failed",
        )

        require(
            decision["dwell_elapsed_steps"] == CONFIG.dwell_steps,
            "Strict success dwell mismatch",
        )

        require(
            final["reconstructed_dwell_steps"] == CONFIG.dwell_steps,
            "Stored success dwell mismatch",
        )

        require(
            hold_checks >= CONFIG.dwell_steps,
            "Insufficient frozen hold evidence",
        )

    elif outcome == "timeout":
        if decision is None:
            raise EvidenceIntegrityError("Timeout lacks terminal evidence")

        require(
            decision["reason"]
            in {
                "episode_horizon",
                "hold_budget",
            }
            and decision["truncated"] is True
            and decision["terminated"] is False,
            "Timeout classification mismatch",
        )

    elif outcome == "physical_termination_failure":
        if decision is None:
            raise EvidenceIntegrityError("Physical failure lacks terminal evidence")

        require(
            decision["terminated"] is True
            and decision["truncated"] is False
            and decision["reason"] is not None
            and decision["reason"] != "success",
            "Physical failure classification mismatch",
        )

    elif outcome == "screening_excluded":
        require(
            final["handoff"] is not None
            and final["screening_eligible"] is False
            and recovery_steps == 0,
            "Screening exclusion correspondence mismatch",
        )

    elif outcome in {
        "no_handoff",
        "generator_command_rejected",
    }:
        require(
            final["handoff"] is None and recovery_steps == 0,
            "Generation outcome correspondence mismatch",
        )

    elif outcome == "initial_expert_abstention":
        require(
            final["handoff"] is not None and recovery_steps == 0,
            "Initial abstention correspondence mismatch",
        )

    elif outcome == "subsequent_expert_abstention":
        require(
            final["handoff"] is not None and recovery_steps > 0,
            "Subsequent abstention correspondence mismatch",
        )

    else:
        raise EvidenceIntegrityError(f"Outcome not eligible for clean evidence: {outcome}")

    if final["handoff"] is not None and decision is not None and decision["reason"] == "success":
        require(
            outcome == "strict_success",
            "Recovery success was incorrectly classified",
        )


@dataclass(frozen=True)
class CombinedEvidenceReport:
    execution_id: str
    outcome: str | None
    structural_passed: bool
    physical_passed: bool
    integrity_passed: bool
    interval_files: int
    reconstructed_boundaries: int
    timing_checks: int
    actuator_checks: int
    frozen_hold_checks: int
    handoff_boundary_verified: bool
    recovery_peaks_verified: bool
    reset_telemetry_independently_verified: bool
    issues: tuple[str, ...]


def verify_physical_execution(
    journal: ExecutionJournal,
    structural: ExecutionIntegrityReport,
) -> CombinedEvidenceReport:
    identity = structural.execution_id

    require(
        structural.integrity_passed,
        "Structural verification must pass first",
    )

    final = journal.read_final(identity)

    monitor = IndependentTermination()
    peaks = LoadPeaks()

    handoff = final["handoff"]

    handoff_step = None if handoff is None else handoff["measurement"]["physics_step"]

    if handoff is not None:
        peaks.update(PhysicalMeasurement(**handoff["measurement"]))

    reconstructed = 0
    recovery_steps = 0
    hold_checks = 0

    handoff_verified = False

    expected_context: dict[str, Any] | None = None

    hold_command: list[float] | None = None
    last_measurement: PhysicalMeasurement | None = None
    last_decision: dict[str, Any] | None = None

    directory = journal.executions_root / identity / "intervals"

    for number in range(
        1,
        structural.interval_files + 1,
    ):
        interval = verify_envelope(
            journal,
            identity,
            directory / f"interval-{number:04d}.json",
        )

        for transition in interval["transitions"]:
            boundary = transition["boundary"]

            measurement = verify_physical_transition(
                transition,
                monitor,
            )

            verify_transition_timing(boundary)

            if expected_context is None:
                expected_context = boundary["actuator_context"]

            verify_actuator_boundary(
                boundary,
                transition["applied_command"],
                expected_context,
            )

            decision = boundary["decision"]
            command = transition["applied_command"]

            if hold_command is not None:
                require(
                    command == hold_command,
                    "Frozen hold command changed",
                )

                hold_checks += 1

            elif decision["arrival_step"] is not None:
                hold_command = list(command)

            if handoff is not None and measurement.physics_step == handoff_step:
                compare_measurement(
                    measurement,
                    handoff["measurement"],
                )

                require(
                    fingerprint(boundary) == handoff["boundary_sha256"],
                    "Handoff boundary fingerprint mismatch",
                )

                require(
                    decision["phase"] == "approach"
                    and not decision["terminated"]
                    and not decision["truncated"],
                    "Handoff boundary was not policy queryable",
                )

                handoff_verified = True

            if interval["phase"] == "recovery":
                recovery_steps += 1
                peaks.update(measurement)

            reconstructed += 1

            last_measurement = measurement
            last_decision = decision

    require(
        reconstructed == structural.captured_physics_steps,
        "Combined physics count mismatch",
    )

    require(
        recovery_steps == structural.recovery_steps,
        "Combined recovery count mismatch",
    )

    if handoff_step is not None and handoff_step > 0:
        require(
            handoff_verified,
            "Nonreset handoff boundary is missing",
        )

    if handoff_step == 0:
        require(
            handoff["boundary_sha256"] == final["initial_boundary_sha256"],
            "Reset handoff fingerprint mismatch",
        )

    peaks_verified = False

    if recovery_steps > 0:
        require(
            asdict(peaks) == final["recovery_peaks"],
            "Recovery peak reconstruction mismatch",
        )

        peaks_verified = True

    if last_measurement is not None:
        compare_measurement(
            last_measurement,
            final["final_measurement"],
        )

    if final["screening_eligible"] is False:
        require(
            recovery_steps == 0,
            "Excluded state executed recovery physics",
        )

    require(
        not final["incorrect_success_classification"],
        "Recorded incorrect success classification",
    )

    verify_outcome(
        final,
        last_decision,
        last_measurement,
        recovery_steps=recovery_steps,
        hold_checks=hold_checks,
    )

    return CombinedEvidenceReport(
        execution_id=identity,
        outcome=structural.outcome,
        structural_passed=True,
        physical_passed=True,
        integrity_passed=True,
        interval_files=structural.interval_files,
        reconstructed_boundaries=reconstructed,
        timing_checks=reconstructed,
        actuator_checks=reconstructed,
        frozen_hold_checks=hold_checks,
        handoff_boundary_verified=handoff_verified,
        recovery_peaks_verified=peaks_verified,
        reset_telemetry_independently_verified=False,
        issues=(),
    )


def verify_combined_report(
    journal: ExecutionJournal,
    structural: ExecutionIntegrityReport,
) -> CombinedEvidenceReport:
    """Preserve combined verification failure semantics."""
    try:
        report = verify_physical_execution(
            journal,
            structural,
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
        report = CombinedEvidenceReport(
            execution_id=structural.execution_id,
            outcome=structural.outcome,
            structural_passed=structural.integrity_passed,
            physical_passed=False,
            integrity_passed=False,
            interval_files=structural.interval_files,
            reconstructed_boundaries=0,
            timing_checks=0,
            actuator_checks=0,
            frozen_hold_checks=0,
            handoff_boundary_verified=False,
            recovery_peaks_verified=False,
            reset_telemetry_independently_verified=False,
            issues=(
                *structural.issues,
                f"{type(error).__name__}:{error}",
            ),
        )

    return report


def verify_combined_population(
    journal: ExecutionJournal,
    scenarios: Sequence[Scenario],
) -> tuple[CombinedEvidenceReport, ...]:
    structural_reports = verify_population(
        journal,
        scenarios,
    )

    reports = []

    for structural in structural_reports:
        reports.append(verify_combined_report(journal, structural))

    return tuple(reports)


def require_verified_population(
    reports: Sequence[CombinedEvidenceReport],
    expected_execution_ids: Sequence[str],
) -> None:
    """Fail closed before collection-readiness assessment."""

    expected = set(expected_execution_ids)

    actual = {report.execution_id for report in reports}

    require(
        bool(expected),
        "Empty verification population",
    )

    require(
        len(expected) == len(expected_execution_ids),
        "Duplicate planned execution identity",
    )

    require(
        len(actual) == len(reports),
        "Duplicate evidence report",
    )

    require(
        actual == expected,
        "Evidence population mismatch",
    )

    for report in reports:
        require(
            report.structural_passed
            and report.physical_passed
            and report.integrity_passed
            and not report.issues,
            f"Unverified execution: {report.execution_id}",
        )
