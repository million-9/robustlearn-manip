"""Monitored V2 execution over the validated telemetry contracts.

The runtime exclusively owns simulation advancement during an episode.
It does not train policies, query experts, or accept training labels.

All monitoring limits are development simulation limits, not certified
hardware safety mechanisms.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from gymnasium.spaces import Box
from numpy.typing import ArrayLike

from robustlearn.bc_control_runtime import schedule_actuator_commands
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import panda_arm_actuator_ids
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
    decode_action,
    validate_absolute_target,
    validate_action,
)
from robustlearn.v2_actuator_context import (
    V2ActuatorContext,
    actuator_context_contract_sha256,
)
from robustlearn.v2_observation import (
    V2Observation,
    build_observation,
    observation_contract_sha256,
)
from robustlearn.v2_telemetry import (
    PHYSICS_TIMESTEP_S,
    TIME_TOLERANCE_S,
    V2Telemetry,
    V2TelemetrySampler,
    telemetry_contract_sha256,
)
from robustlearn.v2_termination import (
    DEFAULT_TERMINATION_CONFIG,
    EpisodePhase,
    StopReason,
    TerminationDecision,
    V2TerminationMonitor,
)

EXECUTION_VERSION = "v2_monitored_execution_3"

PROFILE = DEEP_INSERTION_PROFILE
TIMING = PROFILE.timing

Vector = tuple[float, ...]


def execution_contract() -> dict[str, object]:
    """Describe the fixed initial V2 execution protocol."""
    return {
        "schema_version": 1,
        "execution_version": EXECUTION_VERSION,
        "task_profile_sha256": PROFILE.sha256,
        "telemetry_contract_sha256": telemetry_contract_sha256(),
        "observation_contract_sha256": observation_contract_sha256(),
        "termination_contract_sha256": (
            DEFAULT_TERMINATION_CONFIG.sha256
        ),
        "action_contract_sha256": {
            mode.value: action_contract_sha256(mode)
            for mode in V2ActionMode
        },
        "physics_steps_per_policy_update": (
            TIMING.physics_steps_per_policy_update
        ),
        "interpolation_steps": TIMING.interpolation_steps,
        "maximum_episode_steps": TIMING.maximum_physics_steps,
        "monitoring": "every_physics_boundary_including_reset",
        "schedule_start": "last_applied_full_actuator_command",
        "interpolation": "historical_validated_command_scheduler",
        "non_arm_actuators": "preserve_previous_command",
        "arrival_interrupts_policy_schedule": True,
        "terminal_hold": "last_applied_full_command_at_arrival",
        "stale_observation": "reject_and_invalidate",
        "invalid_action": "reject_and_invalidate",
        "execution_exception": "invalidate_and_require_reset",
        "physics_accounting": "observed_simulator_time_advancement",
        "invalid_boundary_capture": "exclude_from_valid_transitions",
        "unexpected_time_advancement": "explicit_accounting_uncertainty",
        "invalidation_boundary": "withdraw_current_observation",
        "actuator_context_contract_sha256": (
            actuator_context_contract_sha256()
        ),
        "boundary_actuator_context": "immutable_full_configuration",
        "recorded_command_validation": "before_monitor_evaluation",
        "implicit_clipping": False,
        "training_label_acceptance": False,
        "hardware_safety_validated": False,
    }


def execution_contract_sha256() -> str:
    payload = json.dumps(
        execution_contract(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class ExecutionBoundary:
    """One successfully captured and evaluated physics boundary."""

    telemetry: V2Telemetry
    observation: V2Observation
    decision: TerminationDecision
    actuator_context: V2ActuatorContext


@dataclass(frozen=True)
class ExecutedTransition:
    """Applied command and its resulting evaluated boundary."""

    command: Vector
    boundary: ExecutionBoundary


@dataclass(frozen=True)
class ExecutionResult:
    """Execution accounting for a policy action or terminal hold.

    A failed transition attempt may have advanced physics before
    telemetry capture or monitor validation failed. Only valid evaluated
    boundaries appear in the transition sequence. Simulator time provides
    independent sampled advancement accounting.
    """

    start_step: int
    requested_action_rad: Vector | None
    requested_absolute_target_rad: Vector | None
    requested_action_mode: V2ActionMode | None

    planned_steps: int
    attempted_steps: int

    observed_completed_physics_steps: int
    accounting_uncertain_attempts: int

    transitions: tuple[ExecutedTransition, ...]

    decision: TerminationDecision

    error: str | None

    @property
    def captured_steps(self) -> int:
        return len(self.transitions)

    @property
    def uncaptured_physics_steps(self) -> int:
        """Confirmed physics advancement without a valid boundary."""
        return self.observed_completed_physics_steps - self.captured_steps

    @property
    def physics_accounting_complete(self) -> bool:
        return self.accounting_uncertain_attempts == 0

    @property
    def schedule_completed(self) -> bool:
        return (
            self.error is None
            and self.physics_accounting_complete
            and self.captured_steps == self.planned_steps
        )

    @property
    def uncaptured_attempts(self) -> int:
        return self.attempted_steps - self.captured_steps


class V2ExecutionRuntime:
    """Own policy scheduling, physics stepping and terminal holding.

    The caller must not directly mutate or advance the environment.
    External simulator access is not a supported execution interface.
    """

    def __init__(self, env: PandaInsertionEnv) -> None:
        self._env = env

        expected = PROFILE.task_config(
            randomization=env.config.randomization
        )

        if env.config != expected:
            raise ValueError("Environment does not match V2 task profile")

        self._sampler = V2TelemetrySampler(env)
        self._monitor = V2TerminationMonitor()

        self._arm_ids = list(
            panda_arm_actuator_ids(env.simulation.model)
        )

        if (
            len(self._arm_ids) != 7
            or len(set(self._arm_ids)) != 7
        ):
            raise ValueError("Invalid arm actuator mapping")

        action_space = env.action_space

        if not isinstance(action_space, Box):
            raise ValueError("V2 execution requires a Box action space")

        self._lower = np.asarray(
            action_space.low,
            dtype=np.float64,
        ).copy()

        self._upper = np.asarray(
            action_space.high,
            dtype=np.float64,
        ).copy()

        if (
            self._lower.shape != (8,)
            or self._upper.shape != (8,)
            or not np.all(np.isfinite(self._lower))
            or not np.all(np.isfinite(self._upper))
            or np.any(self._lower > self._upper)
        ):
            raise ValueError("Invalid actuator bounds")

        self._actuator_context = V2ActuatorContext.from_arrays(
            arm_ids=tuple(self._arm_ids),
            lower=self._lower,
            upper=self._upper,
        )

        self._boundary: ExecutionBoundary | None = None

        self._hold_command: Vector | None = None

        self._ready = False

    @property
    def actuator_context(self) -> V2ActuatorContext:
        return self._actuator_context

    @property
    def decision(self) -> TerminationDecision:
        return self._monitor.latest

    @property
    def latest(self) -> ExecutionBoundary:
        """Return the last captured boundary, not a new measurement."""
        if self._boundary is None:
            raise RuntimeError("No valid execution boundary")

        return self._boundary

    @property
    def can_query_policy(self) -> bool:
        return (
            self._ready
            and self.decision.phase is EpisodePhase.APPROACH
            and not self.decision.finished
        )

    def reset(
        self,
        *,
        seed: int | None = None,
    ) -> ExecutionBoundary:
        """Initialize a fresh monitored episode."""
        self._ready = False
        self._boundary = None
        self._hold_command = None
        self._monitor = V2TerminationMonitor()

        try:
            telemetry = self._sampler.reset(seed=seed)

            boundary = self._evaluate(telemetry)

        except Exception:
            self._monitor.invalidate()
            raise

        self._ready = True

        return boundary

    def _evaluate(
        self,
        telemetry: V2Telemetry,
    ) -> ExecutionBoundary:
        observation = build_observation(telemetry)

        controls = self._actuator_context.validate_command(
            telemetry.transition.actuator_controls
        )

        previous = tuple(
            controls[index]
            for index in self._actuator_context.arm_ids
        )

        if previous != telemetry.current.previous_arm_targets_rad:
            raise ValueError("Previous targets and actuator controls disagree")

        decision = self._monitor.update_telemetry(telemetry)

        if decision.reason is StopReason.INVALID_STATE:
            raise ValueError("Invalid monitored telemetry boundary")

        boundary = ExecutionBoundary(
            telemetry=telemetry,
            observation=observation,
            decision=decision,
            actuator_context=self._actuator_context,
        )

        self._boundary = boundary

        if (
            decision.hold_required
            and self._hold_command is None
        ):
            self._hold_command = (
                telemetry.transition.actuator_controls
            )

        return boundary

    def _require_active(self) -> None:
        if not self._ready:
            raise RuntimeError("Execution runtime requires reset")

        if self.decision.finished:
            raise RuntimeError("Episode already finished")

    def _invalidate(self) -> TerminationDecision:
        self._ready = False
        self._boundary = None
        self._hold_command = None

        return self._monitor.invalidate()

    @staticmethod
    def _classify_advancement(
        before_s: float,
        after_s: float,
    ) -> tuple[int, int]:
        """Return confirmed intervals and uncertain-attempt count."""
        if not (
            math.isfinite(before_s)
            and math.isfinite(after_s)
        ):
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

    @staticmethod
    def _error_message(error: Exception) -> str:
        return f"{type(error).__name__}: {error}"

    def execute_action(
        self,
        observation: V2Observation,
        action_rad: ArrayLike,
        mode: V2ActionMode,
    ) -> ExecutionResult:
        """Execute at most one monitored policy-command interval.

        The exact observation object issued at the current boundary
        must accompany the action. This rejects stale observations,
        including equivalent observations retained from an older reset.
        """

        self._require_active()

        if not self.can_query_policy:
            raise RuntimeError(
                "Policy commands forbidden during terminal hold"
            )

        start_step = self.decision.physics_step

        requested: Vector | None = None
        target_values: Vector | None = None

        try:
            if observation is not self.latest.observation:
                raise ValueError("Stale or foreign policy observation")

            if not isinstance(mode, V2ActionMode):
                raise ValueError("Unsupported action mode")

            action = validate_action(action_rad)

            requested = tuple(float(value) for value in action)

            target = validate_absolute_target(
                decode_action(
                    observation,
                    action,
                    mode,
                ),
                self._lower[self._arm_ids],
                self._upper[self._arm_ids],
            )

            target_values = tuple(
                float(value) for value in target
            )

            start_command = np.asarray(
                self.latest.telemetry.transition.actuator_controls,
                dtype=np.float64,
            )

            target_command = start_command.copy()

            target_command[self._arm_ids] = target

            schedule = tuple(
                schedule_actuator_commands(
                    start_command,
                    target_command,
                    self._lower,
                    self._upper,
                    TIMING,
                    tuple(self._arm_ids),
                )
            )

            if len(schedule) != TIMING.physics_steps_per_policy_update:
                raise RuntimeError("Invalid command schedule length")

        except Exception as error:
            decision = self._invalidate()

            return ExecutionResult(
                start_step=start_step,
                requested_action_rad=requested,
                requested_absolute_target_rad=target_values,
                requested_action_mode=(
                    mode if isinstance(mode, V2ActionMode) else None
                ),
                planned_steps=0,
                attempted_steps=0,
                observed_completed_physics_steps=0,
                accounting_uncertain_attempts=0,
                transitions=(),
                decision=decision,
                error=self._error_message(error),
            )

        return self._execute_schedule(
            schedule,
            requested=requested,
            absolute_target=target_values,
            mode=mode,
            terminal_hold=False,
        )

    def execute_terminal_hold(self) -> ExecutionResult:
        """Advance the frozen arrival command until an episode outcome."""

        self._require_active()

        if not self.decision.hold_required:
            raise RuntimeError("Terminal hold is not active")

        if self._hold_command is None:
            raise RuntimeError("Missing terminal hold command")

        remaining_hold = (
            DEFAULT_TERMINATION_CONFIG.maximum_hold_steps
            - self.decision.hold_elapsed_steps
        )

        remaining_episode = (
            DEFAULT_TERMINATION_CONFIG.maximum_episode_steps
            - self.decision.physics_step
        )

        planned = min(
            remaining_hold,
            remaining_episode,
        )

        command = np.asarray(
            self._hold_command,
            dtype=np.float64,
        )

        schedule = tuple(
            command.copy()
            for _ in range(planned)
        )

        return self._execute_schedule(
            schedule,
            requested=None,
            absolute_target=None,
            mode=None,
            terminal_hold=True,
        )

    def _execute_schedule(
        self,
        schedule: tuple[ArrayLike, ...],
        *,
        requested: Vector | None,
        absolute_target: Vector | None,
        mode: V2ActionMode | None,
        terminal_hold: bool,
    ) -> ExecutionResult:
        start_step = self.decision.physics_step

        captured: list[ExecutedTransition] = []

        attempted = 0
        completed_physics = 0
        uncertain_attempts = 0

        error_message: str | None = None

        for command in schedule:
            if self.decision.finished:
                break

            if not terminal_hold and self.decision.hold_required:
                break

            attempted += 1

            before_s = float(self._env.simulation.data.time)

            try:
                telemetry = self._sampler.advance(command)

                applied = telemetry.transition.actuator_controls

                if not np.array_equal(applied, command):
                    raise ValueError("Applied command disagrees with schedule")

                after_s = float(self._env.simulation.data.time)

                observed, uncertain = self._classify_advancement(
                    before_s,
                    after_s,
                )

                if observed != 1 or uncertain:
                    raise RuntimeError("Unexpected physics advancement")

                # Validate the observation and applied command before
                # allowing the monitor to latch a successful outcome.
                boundary = self._evaluate(telemetry)

                captured.append(
                    ExecutedTransition(
                        command=applied,
                        boundary=boundary,
                    )
                )

            except Exception as error:
                error_message = self._error_message(error)

                self._invalidate()

                break

            finally:
                after_s = float(self._env.simulation.data.time)

                observed, uncertain = self._classify_advancement(
                    before_s,
                    after_s,
                )

                completed_physics += observed
                uncertain_attempts += uncertain

            if boundary.decision.finished:
                break

            if (
                not terminal_hold
                and boundary.decision.hold_required
            ):
                break

        return ExecutionResult(
            start_step=start_step,
            requested_action_rad=requested,
            requested_absolute_target_rad=absolute_target,
            requested_action_mode=mode,
            planned_steps=len(schedule),
            attempted_steps=attempted,
            observed_completed_physics_steps=completed_physics,
            accounting_uncertain_attempts=uncertain_attempts,
            transitions=tuple(captured),
            decision=self.decision,
            error=error_message,
        )
