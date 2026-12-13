"""Simulation-only runtime for exact replay and guarded recovery."""

from __future__ import annotations

import numpy as np
from gymnasium.spaces import Box
from numpy.typing import ArrayLike

from robustlearn.bc_control_runtime import schedule_actuator_commands
from robustlearn.dagger_recovery_screen import screen_recovery_state
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.prospective_recovery import measure_boundary
from robustlearn.prospective_recovery_diagnostic_execution import (
    AfterAdvance,
    BeforeAdvance,
    DiagnosticExecutionKernel,
    DiagnosticIntervalResult,
    classify_advancement,
)
from robustlearn.prospective_recovery_diagnostic_guard import (
    DiagnosticGuard,
    GuardDecision,
    assess_admission,
)
from robustlearn.prospective_recovery_runner import (
    HandoffRecord,
    boundary_fingerprint,
    simulator_fingerprint,
)
from robustlearn.sim.control import panda_arm_actuator_ids
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import validate_absolute_target
from robustlearn.v2_actuator_context import V2ActuatorContext
from robustlearn.v2_execution import ExecutedTransition, ExecutionBoundary
from robustlearn.v2_expert import SCREEN_CONFIG, build_expert_state
from robustlearn.v2_observation import build_observation
from robustlearn.v2_telemetry import V2Telemetry, V2TelemetrySampler
from robustlearn.v2_termination import (
    DEFAULT_TERMINATION_CONFIG,
    StopReason,
    V2TerminationMonitor,
)

PROFILE = DEEP_INSERTION_PROFILE
TIMING = PROFILE.timing
CONFIG = DEFAULT_TERMINATION_CONFIG

Vector = tuple[float, ...]


class DiagnosticRuntime:
    """Own one simulator episode from reset through diagnostic recovery.

    Generation replay uses the production scheduler and monitor.
    Diagnostic execution is available only after live admission.
    """

    def __init__(self, env: PandaInsertionEnv) -> None:
        expected = PROFILE.task_config(randomization=env.config.randomization)

        if env.config != expected:
            raise ValueError("Environment does not match V2 profile")

        if not isinstance(env.action_space, Box):
            raise ValueError("Expected Box actuator space")

        self.env = env

        self.context = V2ActuatorContext.from_arrays(
            arm_ids=tuple(panda_arm_actuator_ids(env.simulation.model)),
            lower=env.action_space.low,
            upper=env.action_space.high,
        )

        self._sampler = V2TelemetrySampler(env)
        self._monitor = V2TerminationMonitor()

        self._latest: ExecutionBoundary | None = None
        self._hold_command: Vector | None = None

        self._kernel: DiagnosticExecutionKernel | None = None

        self._closed = False
        self._initialized = False
        self._admission_attempted = False

    @property
    def latest(self) -> ExecutionBoundary:
        if self._latest is None:
            raise RuntimeError("Runtime requires valid reset")

        return self._latest

    @property
    def can_query_policy(self) -> bool:
        return (
            not self._closed
            and self._latest is not None
            and not self._latest.decision.finished
            and not self._latest.decision.hold_required
            and (self._kernel is None or self._kernel.can_advance)
        )

    @property
    def diagnostic_active(self) -> bool:
        return not self._closed and self._kernel is not None and self._kernel.can_advance

    def read_time(self) -> float:
        return float(self.env.simulation.data.time)

    def close(self) -> None:
        self._closed = True

    def _evaluate(
        self,
        telemetry: V2Telemetry,
    ) -> ExecutionBoundary:
        observation = build_observation(telemetry)

        controls = self.context.validate_command(telemetry.transition.actuator_controls)

        previous = tuple(controls[index] for index in self.context.arm_ids)

        if previous != telemetry.current.previous_arm_targets_rad:
            raise ValueError("Previous targets disagree with controls")

        decision = self._monitor.update_telemetry(telemetry)

        if decision.reason is StopReason.INVALID_STATE:
            raise ValueError("Invalid production monitor boundary")

        boundary = ExecutionBoundary(
            telemetry=telemetry,
            observation=observation,
            decision=decision,
            actuator_context=self.context,
        )

        if decision.hold_required and self._hold_command is None:
            self._hold_command = controls

        self._latest = boundary

        return boundary

    def reset(
        self,
        *,
        seed: int | None = None,
    ) -> ExecutionBoundary:
        if self._initialized or self._closed:
            raise RuntimeError("Diagnostic runtime is single episode")

        self._initialized = True

        try:
            telemetry = self._sampler.reset(seed=seed)
            return self._evaluate(telemetry)

        except BaseException:
            self.close()
            raise

    def _schedule(
        self,
        target: ArrayLike | None,
    ) -> tuple[Vector, ...]:
        if self._closed or self.latest.decision.finished:
            raise RuntimeError("Episode no longer active")

        boundary = self.latest

        if boundary.decision.hold_required:
            if target is not None:
                raise ValueError("Policy action forbidden during hold")

            if self._hold_command is None:
                raise RuntimeError("Missing frozen arrival command")

            planned = min(
                CONFIG.maximum_hold_steps - boundary.decision.hold_elapsed_steps,
                CONFIG.maximum_episode_steps - boundary.decision.physics_step,
            )

            if planned <= 0:
                raise RuntimeError("No remaining hold budget")

            return (self._hold_command,) * planned

        if target is None:
            raise ValueError("Missing policy target")

        arm_target = validate_absolute_target(
            target,
            self.context.arm_lower_rad,
            self.context.arm_upper_rad,
        )

        previous = np.asarray(
            boundary.telemetry.transition.actuator_controls,
            dtype=np.float64,
        )

        requested = previous.copy()
        requested[list(self.context.arm_ids)] = arm_target

        schedule = schedule_actuator_commands(
            previous,
            requested,
            np.asarray(self.context.lower, dtype=np.float64),
            np.asarray(self.context.upper, dtype=np.float64),
            TIMING,
            self.context.arm_ids,
        )

        if len(schedule) != TIMING.physics_steps_per_policy_update:
            raise RuntimeError("Unexpected policy schedule length")

        return tuple(self.context.validate_command(command) for command in schedule)

    def replay_interval(
        self,
        target: ArrayLike | None,
    ) -> tuple[ExecutedTransition, ...]:
        """Replay a production interval before diagnostic admission.

        The caller must compare the returned evidence with the
        original journal. This is not a diagnostic recovery operation.
        """

        if self._admission_attempted:
            raise RuntimeError("Generation replay is no longer permitted")

        transitions: list[ExecutedTransition] = []

        try:
            terminal_hold = self.latest.decision.hold_required

            schedule = self._schedule(target)

            for command in schedule:
                if self.latest.decision.finished:
                    break

                if not terminal_hold and self.latest.decision.hold_required:
                    break

                before = self.read_time()

                telemetry = self._sampler.advance(command)

                after = self.read_time()

                if classify_advancement(before, after) != (1, 0):
                    raise RuntimeError("Unexpected replay advancement")

                if telemetry.transition.actuator_controls != command:
                    raise ValueError("Replay applied command mismatch")

                boundary = self._evaluate(telemetry)

                transitions.append(
                    ExecutedTransition(
                        command=command,
                        boundary=boundary,
                    )
                )

            return tuple(transitions)

        except BaseException:
            self.close()
            raise

    def assess_and_activate(
        self,
        expected: HandoffRecord,
        expected_screening_reasons: tuple[str, ...],
        *,
        before_advance: BeforeAdvance | None = None,
        after_advance: AfterAdvance | None = None,
    ) -> GuardDecision:
        """Derive admission from the current real simulator boundary."""

        if self._admission_attempted or self._closed:
            raise RuntimeError("Diagnostic admission unavailable")

        self._admission_attempted = True

        try:
            boundary = self.latest
            measurement = measure_boundary(boundary)

            initial_fingerprint = simulator_fingerprint(self.env)

            exact = (
                initial_fingerprint == expected.simulator_sha256
                and boundary_fingerprint(boundary) == expected.boundary_sha256
                and measurement == expected.measurement
                and measurement.remaining_episode_steps == expected.remaining_episode_steps
            )

            queryable = self.can_query_policy

            if not queryable:
                self.close()

                return assess_admission(
                    measurement,
                    policy_queryable=False,
                    state_is_candidate=False,
                    production_screen_status="ineligible_state",
                    screening_reasons=(),
                    exact_handoff_reproduced=exact,
                )

            state = build_expert_state(
                boundary,
                arm_lower_rad=self.context.arm_lower_rad,
                arm_upper_rad=self.context.arm_upper_rad,
                arm_ids=self.context.arm_ids,
            )

            screen = screen_recovery_state(
                state,
                limits=PROFILE.recovery_limits(),
                config=SCREEN_CONFIG,
            )

            if simulator_fingerprint(self.env) != initial_fingerprint:
                raise RuntimeError("Admission query mutated simulator")

            exact = exact and screen.reasons == expected_screening_reasons

            admission = assess_admission(
                measurement,
                policy_queryable=queryable,
                state_is_candidate=(screen.state_kind.name == "CANDIDATE"),
                production_screen_status=screen.status.value,
                screening_reasons=screen.reasons,
                exact_handoff_reproduced=exact,
            )

            if not admission.allowed:
                self.close()
                return admission

            self._kernel = DiagnosticExecutionKernel(
                guard=DiagnosticGuard.from_admission(admission),
                initial_boundary=boundary,
                advance=self._sampler.advance,
                evaluate=self._evaluate,
                read_time=self.read_time,
                before_advance=before_advance,
                after_advance=after_advance,
            )

            return admission

        except BaseException:
            self.close()
            raise

    def execute_diagnostic(
        self,
        target: ArrayLike | None,
    ) -> DiagnosticIntervalResult:
        """Run one guarded policy interval or frozen terminal hold."""

        kernel = self._kernel

        if kernel is None or self._closed or not kernel.can_advance:
            raise RuntimeError("Diagnostic recovery is not active")

        try:
            schedule = self._schedule(target)

            result = kernel.execute(
                schedule,
                terminal_hold=self.latest.decision.hold_required,
            )

            if not kernel.can_advance:
                self.close()

            return result

        except BaseException:
            self.close()
            raise
