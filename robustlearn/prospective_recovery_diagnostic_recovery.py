"""Guarded counterfactual recovery with separate diagnostic evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from robustlearn.bc_representation import build_training_representations
from robustlearn.dagger_recovery_expert import RecoveryInsertionExpert
from robustlearn.dagger_recovery_screen import screen_recovery_state
from robustlearn.prospective_recovery import (
    LoadPeaks,
    load_amplification,
    measure_boundary,
)
from robustlearn.prospective_recovery_diagnostic_execution import (
    DiagnosticIntervalResult,
    IntervalStop,
)
from robustlearn.prospective_recovery_diagnostic_runtime import DiagnosticRuntime
from robustlearn.prospective_recovery_journal import write_json_atomic
from robustlearn.prospective_recovery_runner import (
    boundary_fingerprint,
    simulator_fingerprint,
)
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import validate_absolute_target
from robustlearn.v2_expert import (
    EXPERT_CONFIG,
    SCREEN_CONFIG,
    build_expert_state,
)

PROFILE = DEEP_INSERTION_PROFILE


class DiagnosticOutcome(StrEnum):
    STRICT_SUCCESS = "strict_success"
    GUARD_INTERRUPTED = "guard_interrupted"
    EXPERT_ABSTENTION = "expert_abstention"
    PHYSICAL_FAILURE = "physical_failure"
    TIMEOUT = "timeout"
    EXECUTION_ERROR = "execution_error"


@dataclass(frozen=True)
class DiagnosticQuery:
    physics_step: int
    boundary_sha256: str
    screening_status: str
    screening_state_kind: str
    screening_reasons: tuple[str, ...]
    expert_phase: str
    expert_reason: str
    has_candidate: bool
    absolute_target_rad: tuple[float, ...] | None
    nonmutating: bool
    accepted_for_training: bool = False
    production_screen_enforced: bool = False


class DiagnosticExpert:
    """Reuse the frozen expert without enforcing the eligibility screen."""

    def __init__(self) -> None:
        self.expert = RecoveryInsertionExpert(
            profile=PROFILE,
            config=EXPERT_CONFIG,
        )

        self.representation = next(
            item
            for item in build_training_representations()
            if item.name == "P6_residual_position_only"
        )

    def query(
        self,
        runtime: DiagnosticRuntime,
    ) -> DiagnosticQuery:
        if not (runtime.diagnostic_active and runtime.can_query_policy):
            raise RuntimeError("Raw expert requires an admitted query boundary")

        boundary = runtime.latest

        before = simulator_fingerprint(runtime.env)
        boundary_before = boundary_fingerprint(boundary)

        state = build_expert_state(
            boundary,
            arm_lower_rad=runtime.context.arm_lower_rad,
            arm_upper_rad=runtime.context.arm_upper_rad,
            arm_ids=runtime.context.arm_ids,
        )

        screening = screen_recovery_state(
            state,
            limits=PROFILE.recovery_limits(),
            config=SCREEN_CONFIG,
        )

        if screening.state_kind.name != "CANDIDATE":
            raise ValueError("Raw diagnostic query encountered noncandidate state")

        proposal = self.expert.query(
            state,
            self.representation,
        )

        target: tuple[float, ...] | None = None

        if proposal.label.has_candidate:
            if proposal.label.absolute_target_rad is None:
                raise ValueError("Raw expert candidate missing absolute target")

            validated = validate_absolute_target(
                proposal.label.absolute_target_rad,
                runtime.context.arm_lower_rad,
                runtime.context.arm_upper_rad,
            )

            target = tuple(float(value) for value in validated)

        elif proposal.label.absolute_target_rad is not None:
            raise ValueError("Raw expert abstention contains an action")

        nonmutating = before == simulator_fingerprint(
            runtime.env
        ) and boundary_before == boundary_fingerprint(runtime.latest)

        if not nonmutating:
            raise RuntimeError("Diagnostic expert query mutated simulator")

        return DiagnosticQuery(
            physics_step=boundary.telemetry.physics_step,
            boundary_sha256=boundary_before,
            screening_status=screening.status.value,
            screening_state_kind=screening.state_kind.value,
            screening_reasons=screening.reasons,
            expert_phase=proposal.phase.value,
            expert_reason=proposal.label.reason,
            has_candidate=proposal.label.has_candidate,
            absolute_target_rad=target,
            nonmutating=nonmutating,
        )


def classify_interval(
    result: DiagnosticIntervalResult,
) -> DiagnosticOutcome | None:
    """Classify a stopped interval without conflating failure and abstention."""

    if not result.accounting_passed:
        return DiagnosticOutcome.EXECUTION_ERROR

    if result.stop is IntervalStop.DIAGNOSTIC_VIOLATION:
        return DiagnosticOutcome.GUARD_INTERRUPTED

    if result.stop is IntervalStop.PRODUCTION_TERMINATION:
        if not result.transitions:
            return DiagnosticOutcome.EXECUTION_ERROR

        decision = result.transitions[-1].boundary.decision

        if decision.terminated == decision.truncated:
            return DiagnosticOutcome.EXECUTION_ERROR

        if result.strict_success:
            if decision.terminated and decision.success:
                return DiagnosticOutcome.STRICT_SUCCESS
            return DiagnosticOutcome.EXECUTION_ERROR

        if decision.truncated:
            return DiagnosticOutcome.TIMEOUT

        if decision.terminated and not decision.success:
            return DiagnosticOutcome.PHYSICAL_FAILURE

        return DiagnosticOutcome.EXECUTION_ERROR

    if result.stop in (
        IntervalStop.SCHEDULE_COMPLETED,
        IntervalStop.HOLD_REQUIRED,
    ):
        if not result.transitions:
            return DiagnosticOutcome.EXECUTION_ERROR

        return None

    # A clean production monitor must terminate at its own horizon.
    # An independently exhausted horizon is therefore an inconsistency.
    return DiagnosticOutcome.EXECUTION_ERROR


@dataclass(frozen=True)
class DiagnosticRecoverySummary:
    outcome: DiagnosticOutcome
    reason: str
    handoff_step: int
    final_step: int
    remaining_steps_at_handoff: int
    intervals: int
    expert_queries: int
    expert_candidates: int
    attempted_steps: int
    observed_completed_steps: int
    captured_steps: int
    uncertain_attempts: int
    guard_checks: int
    strict_success: bool
    integrity_passed: bool
    accepted_training_labels: int


def run_diagnostic_recovery(
    runtime: DiagnosticRuntime,
    output: Path,
) -> DiagnosticRecoverySummary:
    """Execute one admitted recovery with fail-closed interval persistence."""

    if not (runtime.diagnostic_active and runtime.can_query_policy):
        raise RuntimeError("Diagnostic admission is required")

    output.mkdir(parents=False, exist_ok=False)

    expert = DiagnosticExpert()

    handoff = measure_boundary(runtime.latest)

    peaks = LoadPeaks()
    peaks.update(handoff)

    write_json_atomic(
        output / "started.json",
        {
            "handoff_boundary": asdict(runtime.latest),
            "handoff_measurement": asdict(handoff),
            "simulator_sha256": simulator_fingerprint(runtime.env),
            "diagnostic_only": True,
            "accepted_for_training": False,
            "original_episode_horizon_steps": (PROFILE.timing.maximum_physics_steps),
        },
    )

    intervals = 0
    queries = 0
    candidates = 0

    attempted = 0
    observed = 0
    captured = 0
    uncertain = 0
    guard_checks = 0

    outcome: DiagnosticOutcome | None = None
    reason = "unclassified"

    integrity_passed = True

    try:
        while runtime.diagnostic_active:
            query: DiagnosticQuery | None = None
            target: tuple[float, ...] | None = None

            if runtime.can_query_policy:
                query = expert.query(runtime)
                queries += 1

                write_json_atomic(
                    output / f"query-{queries:04d}.json",
                    asdict(query),
                )

                if not query.has_candidate:
                    outcome = DiagnosticOutcome.EXPERT_ABSTENTION
                    reason = query.expert_reason
                    break

                candidates += 1
                target = query.absolute_target_rad

                if target is None:
                    raise RuntimeError("Candidate target unavailable")

            elif not runtime.latest.decision.hold_required:
                raise RuntimeError("Unexpected diagnostic phase")

            intervals += 1

            interval_start = runtime.latest.telemetry.physics_step

            write_json_atomic(
                output / f"pending-{intervals:04d}.json",
                {
                    "interval_number": intervals,
                    "start_step": interval_start,
                    "terminal_hold": target is None,
                    "requested_absolute_target_rad": target,
                    "query_number": queries if query is not None else None,
                    "simulator_sha256": simulator_fingerprint(runtime.env),
                },
            )

            result = runtime.execute_diagnostic(target)

            attempted += result.attempted_steps
            observed += result.observed_completed_steps
            captured += result.captured_steps
            uncertain += result.uncertain_attempts
            guard_checks += len(result.guard_decisions)

            for transition in result.transitions:
                peaks.update(measure_boundary(transition.boundary))

            outcome = classify_interval(result)

            write_json_atomic(
                output / f"interval-{intervals:04d}.json",
                {
                    "interval_number": intervals,
                    "requested_absolute_target_rad": target,
                    "result": asdict(result),
                    "captured_steps": result.captured_steps,
                    "accounting_passed": result.accounting_passed,
                    "strict_success": result.strict_success,
                    "classified_outcome": outcome,
                    "accepted_for_training": False,
                },
            )

            if result.start_step != interval_start:
                raise RuntimeError("Diagnostic interval start mismatch")

            if not result.accounting_passed:
                integrity_passed = False

            if outcome is not None:
                reason = result.error or result.stop.value

                if outcome is DiagnosticOutcome.GUARD_INTERRUPTED:
                    reason = "+".join(item.value for item in result.guard_decisions[-1].reasons)

                elif outcome is not DiagnosticOutcome.EXECUTION_ERROR and result.transitions:
                    terminal_reason = result.transitions[-1].boundary.decision.reason

                    if terminal_reason is not None:
                        reason = terminal_reason.value

                break

        if outcome is None:
            raise RuntimeError("Runtime stopped without outcome")

        final = measure_boundary(runtime.latest)

        if (
            attempted != observed
            or observed != captured
            or captured != guard_checks
            or uncertain != 0
            or final.physics_step != handoff.physics_step + captured
            or captured > handoff.remaining_episode_steps
        ):
            integrity_passed = False

        if outcome is DiagnosticOutcome.EXECUTION_ERROR:
            integrity_passed = False

        if not integrity_passed:
            outcome = DiagnosticOutcome.EXECUTION_ERROR
            reason = f"integrity_failure:{reason}"

        wrist_amplification = load_amplification(
            handoff.wrist_force_n,
            peaks.peak_wrist_force_n,
        )

        normal_amplification = load_amplification(
            handoff.peg_normal_load_n,
            peaks.peak_peg_normal_load_n,
        )

        summary = DiagnosticRecoverySummary(
            outcome=outcome,
            reason=reason,
            handoff_step=handoff.physics_step,
            final_step=final.physics_step,
            remaining_steps_at_handoff=handoff.remaining_episode_steps,
            intervals=intervals,
            expert_queries=queries,
            expert_candidates=candidates,
            attempted_steps=attempted,
            observed_completed_steps=observed,
            captured_steps=captured,
            uncertain_attempts=uncertain,
            guard_checks=guard_checks,
            strict_success=(outcome is DiagnosticOutcome.STRICT_SUCCESS and integrity_passed),
            integrity_passed=integrity_passed,
            accepted_training_labels=0,
        )

        write_json_atomic(
            output / "final.json",
            {
                "summary": asdict(summary),
                "handoff_measurement": asdict(handoff),
                "final_measurement": asdict(final),
                "final_boundary": asdict(runtime.latest),
                "recovery_peaks": asdict(peaks),
                "wrist_amplification": (
                    None if wrist_amplification is None else asdict(wrist_amplification)
                ),
                "normal_amplification": (
                    None if normal_amplification is None else asdict(normal_amplification)
                ),
                "diagnostic_only": True,
                "accepted_for_training": False,
            },
        )

        return summary

    except BaseException as error:
        write_json_atomic(
            output / "failure.json",
            {
                "error": f"{type(error).__name__}:{error}",
                "intervals_started": intervals,
                "expert_queries": queries,
                "attempted_steps_recorded": attempted,
                "observed_steps_recorded": observed,
                "captured_steps_recorded": captured,
                "simulator_time_s": runtime.read_time(),
                "strict_success": False,
                "integrity_passed": False,
            },
        )

        raise

    finally:
        runtime.close()
