"""Execution-order and interruption regressions for cohort D."""

from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest

import robustlearn.prospective_recovery_diagnostic_execution as execution
from robustlearn.prospective_recovery import PhysicalMeasurement
from robustlearn.prospective_recovery_diagnostic_execution import (
    DiagnosticExecutionKernel,
    IntervalStop,
    classify_advancement,
)
from robustlearn.prospective_recovery_diagnostic_guard import (
    DiagnosticGuard,
)
from robustlearn.v2_execution import ExecutionBoundary

COMMAND = tuple([0.0] * 8)


def sample(step: int, force: float = 1.0) -> PhysicalMeasurement:
    return PhysicalMeasurement(
        physics_step=step,
        depth_m=0.016,
        lateral_error_m=0.0004,
        orientation_error_rad=0.1,
        linear_speed_m_s=0.001,
        angular_speed_rad_s=0.001,
        tracking_error_rad=0.005,
        wrist_force_n=force,
        peg_normal_load_n=1.0,
        unintended_normal_load_n=0.0,
        loaded_peg_contact=True,
        unintended_loaded_contact=False,
    )


class FakePhysics:
    def __init__(self) -> None:
        self.step = 3000
        self.time = self.step * 0.002

        self.advance_calls = 0

        self.violation_step: int | None = None
        self.terminal_step: int | None = None
        self.hold_step: int | None = None

        self.fail_advance = False
        self.fail_evaluation = False
        self.wrong_command = False

        self.context = Mock()
        self.context.validate_command.side_effect = lambda command: tuple(command)

        self.initial = self.boundary(self.telemetry(COMMAND))

    def telemetry(self, command: Any) -> Any:
        telemetry = Mock()

        telemetry.physics_step = self.step
        telemetry.transition.actuator_controls = tuple(command)

        return telemetry

    def boundary(
        self,
        telemetry: Any,
    ) -> ExecutionBoundary:
        boundary = Mock(spec=ExecutionBoundary)
        boundary.decision = Mock()

        boundary.telemetry = telemetry
        boundary.actuator_context = self.context

        boundary.decision.finished = self.terminal_step == self.step

        boundary.decision.hold_required = (
            self.hold_step is not None
            and self.step >= self.hold_step
            and not boundary.decision.finished
        )

        return boundary

    def advance(self, command: Any) -> Any:
        self.advance_calls += 1

        self.step += 1
        self.time += 0.002

        if self.fail_advance:
            raise RuntimeError("Injected advance failure")

        if self.wrong_command:
            command = tuple([1.0] * 8)

        return self.telemetry(command)

    def evaluate(
        self,
        telemetry: Any,
    ) -> ExecutionBoundary:
        if self.fail_evaluation:
            raise ValueError("Injected evaluation failure")

        return self.boundary(telemetry)

    def measure(
        self,
        boundary: ExecutionBoundary,
    ) -> PhysicalMeasurement:
        step = boundary.telemetry.physics_step

        force = 20.0 if step == self.violation_step else 1.0

        return sample(step, force)

    def read_time(self) -> float:
        return self.time


def kernel(
    monkeypatch: pytest.MonkeyPatch,
    physics: FakePhysics,
    **kwargs: Any,
) -> DiagnosticExecutionKernel:
    monkeypatch.setattr(
        execution,
        "measure_boundary",
        physics.measure,
    )

    monkeypatch.setattr(
        execution,
        "is_strict_success",
        lambda boundary: boundary.decision.finished,
    )

    return DiagnosticExecutionKernel(
        guard=DiagnosticGuard(last_step=physics.step),
        initial_boundary=physics.initial,
        advance=physics.advance,
        evaluate=physics.evaluate,
        read_time=physics.read_time,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (0.0, 0.002, (1, 0)),
        (1.0, 1.002, (1, 0)),
        (1.0, 1.0, (0, 0)),
        (1.0, 1.004, (0, 1)),
        (1.0, 0.998, (0, 1)),
        (float("nan"), 1.0, (0, 1)),
        (1.0, float("inf"), (0, 1)),
    ],
)
def test_advancement_accounting(
    before: float,
    after: float,
    expected: tuple[int, int],
) -> None:
    assert (
        classify_advancement(
            before,
            after,
        )
        == expected
    )


def test_complete_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.SCHEDULE_COMPLETED
    assert result.accounting_passed

    assert result.attempted_steps == 80
    assert result.captured_steps == 80
    assert physics.advance_calls == 80

    assert executor.guard.checked_boundaries == 80
    assert executor.can_advance


@pytest.mark.parametrize("offset", [1, 2, 40, 80])
def test_guard_violation_stops_actual_advances(
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
) -> None:
    physics = FakePhysics()

    physics.violation_step = physics.step + offset

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.DIAGNOSTIC_VIOLATION
    assert result.accounting_passed
    assert not result.strict_success

    assert physics.advance_calls == offset
    assert result.captured_steps == offset

    assert not executor.can_advance

    with pytest.raises(RuntimeError):
        executor.execute([COMMAND])

    assert physics.advance_calls == offset


def test_diagnostic_violation_overrides_terminal_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.violation_step = 3005
    physics.terminal_step = 3005

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.DIAGNOSTIC_VIOLATION
    assert not result.strict_success

    assert physics.advance_calls == 5


def test_clean_production_termination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.terminal_step = 3005

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.PRODUCTION_TERMINATION
    assert result.strict_success

    assert physics.advance_calls == 5
    assert not executor.can_advance


def test_hold_transition_stops_policy_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.hold_step = 3005

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.HOLD_REQUIRED
    assert physics.advance_calls == 5
    assert executor.can_advance


def test_guard_monitors_terminal_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.hold_step = 3000
    physics.initial = physics.boundary(physics.telemetry(COMMAND))

    physics.violation_step = 3003

    executor = kernel(monkeypatch, physics)

    result = executor.execute(
        [COMMAND] * 80,
        terminal_hold=True,
    )

    assert result.stop is IntervalStop.DIAGNOSTIC_VIOLATION
    assert physics.advance_calls == 3


def test_changed_hold_command_never_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.hold_step = 3000
    physics.initial = physics.boundary(physics.telemetry(COMMAND))

    executor = kernel(monkeypatch, physics)

    result = executor.execute(
        [tuple([1.0] * 8)],
        terminal_hold=True,
    )

    assert result.stop is IntervalStop.EXECUTION_ERROR
    assert physics.advance_calls == 0
    assert not executor.can_advance


def test_failed_advance_retains_confirmed_physics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.fail_advance = True

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.EXECUTION_ERROR

    assert result.attempted_steps == 1
    assert result.observed_completed_steps == 1
    assert result.captured_steps == 0
    assert result.uncaptured_physics_steps == 1

    assert not result.accounting_passed
    assert not executor.can_advance


def test_failed_evaluation_prevents_next_advance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.fail_evaluation = True

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.EXECUTION_ERROR
    assert result.uncaptured_physics_steps == 1

    assert physics.advance_calls == 1
    assert not executor.can_advance


def test_applied_command_mismatch_stops_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.wrong_command = True

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.EXECUTION_ERROR
    assert result.captured_steps == 0

    assert physics.advance_calls == 1
    assert not executor.can_advance


def test_persistence_before_advance_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    persistence = Mock(side_effect=OSError("Injected persistence failure"))

    executor = kernel(
        monkeypatch,
        physics,
        before_advance=persistence,
    )

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.EXECUTION_ERROR
    assert result.attempted_steps == 0

    assert physics.advance_calls == 0
    assert not executor.can_advance


def test_persistence_after_advance_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    persistence = Mock(side_effect=OSError("Injected persistence failure"))

    executor = kernel(
        monkeypatch,
        physics,
        after_advance=persistence,
    )

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.EXECUTION_ERROR
    assert result.captured_steps == 1

    assert physics.advance_calls == 1
    assert not executor.can_advance


def test_guard_violation_boundary_is_persisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.violation_step = 3003

    persistence = Mock()

    executor = kernel(
        monkeypatch,
        physics,
        after_advance=persistence,
    )

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.DIAGNOSTIC_VIOLATION

    assert persistence.call_count == 3

    last_transition, last_decision = persistence.call_args.args

    assert last_transition.boundary.telemetry.physics_step == 3003
    assert not last_decision.allowed


def test_horizon_prevents_additional_physics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    physics.step = 11999
    physics.time = physics.step * 0.002

    physics.initial = physics.boundary(physics.telemetry(COMMAND))

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.HORIZON_EXHAUSTED
    assert physics.advance_calls == 1

    assert executor.guard.last_step == 12000
    assert not executor.can_advance


def test_uncertain_advancement_blocks_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    original_advance = physics.advance

    def wrong_time(command: Any) -> Any:
        telemetry = original_advance(command)
        physics.time += 0.002
        return telemetry

    monkeypatch.setattr(
        physics,
        "advance",
        wrong_time,
    )

    executor = kernel(monkeypatch, physics)

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.EXECUTION_ERROR
    assert result.uncertain_attempts == 1

    assert result.captured_steps == 0
    assert not result.accounting_passed
    assert not executor.can_advance


def test_invalid_measurement_stops_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    executor = kernel(monkeypatch, physics)

    monkeypatch.setattr(
        execution,
        "measure_boundary",
        Mock(side_effect=ValueError("Invalid measurement")),
    )

    result = executor.execute([COMMAND] * 80)

    assert result.stop is IntervalStop.EXECUTION_ERROR
    assert physics.advance_calls == 1
    assert not executor.can_advance


def test_invalid_guard_initial_step_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physics = FakePhysics()

    executor = kernel(monkeypatch, physics)

    with pytest.raises(ValueError):
        DiagnosticExecutionKernel(
            guard=replace(
                executor.guard,
                last_step=2999,
            ),
            initial_boundary=physics.initial,
            advance=physics.advance,
            evaluate=physics.evaluate,
            read_time=physics.read_time,
        )
