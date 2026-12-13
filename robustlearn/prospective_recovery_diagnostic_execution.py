"""Per-physics-step execution kernel for simulation-only diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike

from robustlearn.prospective_recovery import (
    is_strict_success,
    measure_boundary,
)
from robustlearn.prospective_recovery_diagnostic_guard import (
    DiagnosticGuard,
    GuardDecision,
)
from robustlearn.v2_execution import (
    ExecutedTransition,
    ExecutionBoundary,
)
from robustlearn.v2_telemetry import (
    PHYSICS_TIMESTEP_S,
    TIME_TOLERANCE_S,
    V2Telemetry,
)

Advance = Callable[[ArrayLike], V2Telemetry]
Evaluate = Callable[[V2Telemetry], ExecutionBoundary]
ReadTime = Callable[[], float]
BeforeAdvance = Callable[[int, ArrayLike], None]
AfterAdvance = Callable[[ExecutedTransition, GuardDecision], None]


class IntervalStop(StrEnum):
    SCHEDULE_COMPLETED = "schedule_completed"
    PRODUCTION_TERMINATION = "production_termination"
    HOLD_REQUIRED = "hold_required"
    DIAGNOSTIC_VIOLATION = "diagnostic_violation"
    EXECUTION_ERROR = "execution_error"
    HORIZON_EXHAUSTED = "horizon_exhausted"


@dataclass(frozen=True)
class DiagnosticIntervalResult:
    start_step: int
    planned_steps: int
    attempted_steps: int
    observed_completed_steps: int
    uncertain_attempts: int
    transitions: tuple[ExecutedTransition, ...]
    guard_decisions: tuple[GuardDecision, ...]
    stop: IntervalStop
    error: str | None

    @property
    def captured_steps(self) -> int:
        return len(self.transitions)

    @property
    def uncaptured_physics_steps(self) -> int:
        return self.observed_completed_steps - self.captured_steps

    @property
    def accounting_passed(self) -> bool:
        return (
            self.error is None
            and self.uncertain_attempts == 0
            and self.attempted_steps == self.observed_completed_steps == self.captured_steps
            and len(self.guard_decisions) == self.captured_steps
        )

    @property
    def strict_success(self) -> bool:
        return (
            self.accounting_passed
            and self.stop is IntervalStop.PRODUCTION_TERMINATION
            and bool(self.transitions)
            and all(decision.allowed for decision in self.guard_decisions)
            and is_strict_success(self.transitions[-1].boundary)
        )


def classify_advancement(
    before_s: float,
    after_s: float,
) -> tuple[int, int]:
    """Separate confirmed physics advancement from uncertainty."""

    if not (math.isfinite(before_s) and math.isfinite(after_s)):
        return 0, 1

    elapsed = after_s - before_s

    if math.isclose(
        elapsed,
        PHYSICS_TIMESTEP_S,
        abs_tol=TIME_TOLERANCE_S,
        rel_tol=0.0,
    ):
        return 1, 0

    if elapsed == 0.0:
        return 0, 0

    return 0, 1


class DiagnosticExecutionKernel:
    """Execute a schedule with mandatory per-transition guard checks.

    The caller owns the simulator, production monitor and initialization.
    Any execution or persistence exception permanently closes this kernel.
    """

    def __init__(
        self,
        *,
        guard: DiagnosticGuard,
        initial_boundary: ExecutionBoundary,
        advance: Advance,
        evaluate: Evaluate,
        read_time: ReadTime,
        before_advance: BeforeAdvance | None = None,
        after_advance: AfterAdvance | None = None,
    ) -> None:
        if guard.last_step != initial_boundary.telemetry.physics_step:
            raise ValueError("Initial guard boundary mismatch")

        self.guard = guard
        self.latest = initial_boundary

        self._advance = advance
        self._evaluate = evaluate
        self._read_time = read_time

        self._before_advance = before_advance
        self._after_advance = after_advance

        self._closed = False

    @property
    def can_advance(self) -> bool:
        return not self._closed and not self.latest.decision.finished and self.guard.can_advance

    def execute(
        self,
        schedule: Sequence[ArrayLike],
        *,
        terminal_hold: bool = False,
    ) -> DiagnosticIntervalResult:
        if not self.can_advance:
            raise RuntimeError("Diagnostic execution is no longer active")

        if terminal_hold != self.latest.decision.hold_required:
            raise ValueError("Schedule does not match monitor phase")

        if not schedule:
            raise ValueError("Empty diagnostic schedule")

        start = self.guard.last_step

        attempted = 0
        observed = 0
        uncertain = 0

        transitions: list[ExecutedTransition] = []
        decisions: list[GuardDecision] = []

        error_message: str | None = None
        stop = IntervalStop.SCHEDULE_COMPLETED

        context = self.latest.actuator_context

        frozen_command = (
            self.latest.telemetry.transition.actuator_controls if terminal_hold else None
        )

        for command in schedule:
            if not self.can_advance:
                stop = IntervalStop.HORIZON_EXHAUSTED
                break

            try:
                self.guard.require_can_advance()

                validated = context.validate_command(command)

                if frozen_command is not None and not np.array_equal(
                    validated,
                    frozen_command,
                ):
                    raise ValueError("Diagnostic terminal hold command changed")

                if self._before_advance is not None:
                    self._before_advance(
                        self.guard.last_step,
                        validated,
                    )

                before_s = self._read_time()

                if not math.isfinite(before_s):
                    raise ValueError("Invalid pre-advance simulator time")

                attempted += 1

                try:
                    telemetry = self._advance(validated)

                finally:
                    try:
                        after_s = self._read_time()

                        completed, ambiguous = classify_advancement(
                            before_s,
                            after_s,
                        )

                    except Exception:
                        completed, ambiguous = 0, 1

                    observed += completed
                    uncertain += ambiguous

                if completed != 1 or ambiguous:
                    raise RuntimeError("Unexpected diagnostic physics advancement")

                if not np.array_equal(
                    telemetry.transition.actuator_controls,
                    validated,
                ):
                    raise ValueError("Applied command disagrees with schedule")

                boundary = self._evaluate(telemetry)

                if boundary.telemetry != telemetry:
                    raise ValueError("Evaluated telemetry mismatch")

                if boundary.actuator_context != context:
                    raise ValueError("Diagnostic actuator context changed")

                sample = measure_boundary(boundary)

                decision = self.guard.observe(sample)

                transition = ExecutedTransition(
                    command=telemetry.transition.actuator_controls,
                    boundary=boundary,
                )

                transitions.append(transition)
                decisions.append(decision)

                self.latest = boundary

                if self._after_advance is not None:
                    self._after_advance(
                        transition,
                        decision,
                    )

                # Diagnostic violations override simultaneous
                # production termination, including success.
                if not decision.allowed:
                    stop = IntervalStop.DIAGNOSTIC_VIOLATION
                    self._closed = True
                    break

                if boundary.decision.finished:
                    stop = IntervalStop.PRODUCTION_TERMINATION
                    self._closed = True
                    break

                if not terminal_hold and boundary.decision.hold_required:
                    stop = IntervalStop.HOLD_REQUIRED
                    break

                if not self.guard.can_advance:
                    stop = IntervalStop.HORIZON_EXHAUSTED
                    self._closed = True
                    break

            except Exception as error:
                error_message = f"{type(error).__name__}:{error}"

                stop = IntervalStop.EXECUTION_ERROR
                self._closed = True
                break

        return DiagnosticIntervalResult(
            start_step=start,
            planned_steps=len(schedule),
            attempted_steps=attempted,
            observed_completed_steps=observed,
            uncertain_attempts=uncertain,
            transitions=tuple(transitions),
            guard_decisions=tuple(decisions),
            stop=stop,
            error=error_message,
        )
