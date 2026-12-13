"""Orchestration for prospective V2 recovery experiments.

All physics advancement belongs to the production runtime.
Historical policies are diagnostic generators, not V2 learners.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Protocol

import mujoco
import numpy as np
from numpy.typing import NDArray

from robustlearn.bc_represented_inference import BCRepresentedInference
from robustlearn.bc_sim_adapter import (
    bc_action_to_env,
    bc_observation_from_env,
)
from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.prospective_recovery import (
    ExecutionAccounting,
    HandoffRegime,
    LoadPeaks,
    PhysicalMeasurement,
    is_strict_success,
    matches_handoff_regime,
    measure_boundary,
)
from robustlearn.scripted_insertion import ClassicalInsertionExpert
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import (
    V2ActionMode,
    validate_absolute_target,
)
from robustlearn.v2_execution import (
    ExecutionBoundary,
    ExecutionResult,
    V2ExecutionRuntime,
)
from robustlearn.v2_expert import V2ScreenedExpert
from robustlearn.v2_termination import (
    DEFAULT_TERMINATION_CONFIG,
    StopReason,
)

PROFILE = DEEP_INSERTION_PROFILE
CONFIG = DEFAULT_TERMINATION_CONFIG

FloatArray = NDArray[np.float64]


class Cohort(StrEnum):
    INITIAL = "A"
    CONTROLLED = "B"
    HISTORICAL = "C"


class Outcome(StrEnum):
    STRICT_SUCCESS = "strict_success"
    NO_HANDOFF = "no_handoff"
    SCREENING_EXCLUDED = "screening_excluded"
    INITIAL_EXPERT_ABSTENTION = "initial_expert_abstention"
    SUBSEQUENT_EXPERT_ABSTENTION = "subsequent_expert_abstention"
    PHYSICAL_TERMINATION_FAILURE = "physical_termination_failure"
    TIMEOUT = "timeout"
    GENERATOR_COMMAND_REJECTED = "generator_command_rejected"
    EXECUTION_ERROR = "execution_error"
    INTEGRITY_FAILURE = "integrity_failure"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    cohort: Cohort
    condition: str
    environment_seed: int
    x_m: float
    y_m: float
    yaw_rad: float
    handoff_regime: HandoffRegime | None = None
    checkpoint_training_seed: int | None = None
    reserved_confirmatory: bool = False

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.condition:
            raise ValueError("Missing scenario identity")

        if not isinstance(self.cohort, Cohort):
            raise ValueError("Invalid cohort")

        if type(self.environment_seed) is not int or self.environment_seed < 0:
            raise ValueError("Invalid environment seed")

        if not np.all(np.isfinite([self.x_m, self.y_m, self.yaw_rad])):
            raise ValueError("Invalid scenario offsets")

        if self.cohort is Cohort.INITIAL:
            if self.handoff_regime is not None:
                raise ValueError("Cohort A does not require generation")
        elif not isinstance(self.handoff_regime, HandoffRegime):
            raise ValueError("Generation cohort requires handoff regime")

        if self.cohort is Cohort.HISTORICAL:
            if self.checkpoint_training_seed not in (42, 43, 44):
                raise ValueError("Unknown historical checkpoint")
        elif self.checkpoint_training_seed is not None:
            raise ValueError("Unexpected checkpoint identity")

    @property
    def execution_id(self) -> str:
        if self.checkpoint_training_seed is None:
            return self.scenario_id

        return f"{self.scenario_id}__seed-{self.checkpoint_training_seed}"


def make_environment(scenario: Scenario) -> PandaInsertionEnv:
    """Instantiate a fixed-offset scenario without advancing physics."""

    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_x_offset_m=FloatRange(
            scenario.x_m,
            scenario.x_m,
        ),
        receptacle_y_offset_m=FloatRange(
            scenario.y_m,
            scenario.y_m,
        ),
        receptacle_yaw_offset_rad=FloatRange(
            scenario.yaw_rad,
            scenario.yaw_rad,
        ),
    )

    return PandaInsertionEnv(
        config=PROFILE.task_config(
            randomization=randomization,
        ),
    )


def integration_state(env: PandaInsertionEnv) -> FloatArray:
    model = env.simulation.model
    data = env.simulation.data

    spec = mujoco.mjtState.mjSTATE_INTEGRATION

    values = np.empty(
        mujoco.mj_stateSize(model, spec),
        dtype=np.float64,
    )

    mujoco.mj_getState(model, data, values, spec)

    return values


def simulator_fingerprint(env: PandaInsertionEnv) -> str:
    """Hash integration state and relevant live cached arrays."""

    model = env.simulation.model
    data = env.simulation.data

    digest = hashlib.sha256()

    arrays = (
        integration_state(env),
        data.sensordata,
        data.site_xpos,
        data.site_xmat,
        model.body_pos,
        model.body_quat,
    )

    for values in arrays:
        array = np.ascontiguousarray(
            values,
            dtype="<f8",
        )

        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())

    digest.update(str(data.ncon).encode("ascii"))

    for index in range(data.ncon):
        contact = data.contact[index]

        identifiers = np.asarray(
            [contact.geom1, contact.geom2],
            dtype="<i8",
        )

        digest.update(identifiers.tobytes())

        geometry = np.concatenate(
            (
                np.asarray([contact.dist]),
                np.asarray(contact.pos),
                np.asarray(contact.frame),
            )
        )

        digest.update(
            np.ascontiguousarray(
                geometry,
                dtype="<f8",
            ).tobytes()
        )

        force = np.zeros(6, dtype=np.float64)

        mujoco.mj_contactForce(
            model,
            data,
            index,
            force,
        )

        digest.update(
            np.ascontiguousarray(
                force,
                dtype="<f8",
            ).tobytes()
        )

    return digest.hexdigest()


def boundary_fingerprint(boundary: ExecutionBoundary) -> str:
    """Hash the detached telemetry, observation and decision."""

    payload = json.dumps(
        asdict(boundary),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Generator(Protocol):
    def target(
        self,
        env: PandaInsertionEnv,
        boundary: ExecutionBoundary,
    ) -> FloatArray: ...


class ClassicalGenerator:
    """Orientation-unaware controller for physical state generation."""

    def __init__(self) -> None:
        self.controller = ClassicalInsertionExpert()

    def target(
        self,
        env: PandaInsertionEnv,
        boundary: ExecutionBoundary,
    ) -> FloatArray:
        current = boundary.telemetry.current
        transition = boundary.telemetry.transition

        center = np.asarray(
            current.receptacle_position_m,
            dtype=np.float64,
        )

        axis = np.asarray(
            current.insertion_axis_world,
            dtype=np.float64,
        )

        result = self.controller.joint_targets(
            current_joint_targets=np.asarray(
                current.previous_arm_targets_rad,
                dtype=np.float64,
            ),
            peg_tip_position=np.asarray(
                current.peg_tip_position_m,
                dtype=np.float64,
            ),
            receptacle_center_position=center,
            insertion_axis_position=center + 0.05 * axis,
            peg_tip_jacobian=np.asarray(
                current.peg_tip_jacobian,
                dtype=np.float64,
            ),
            success_insertion_depth_m=PROFILE.target_depth_m,
            wrist_force_world_n=np.asarray(
                transition.wrist_force_world_n,
                dtype=np.float64,
            ),
            failed=False,
        )

        return validate_absolute_target(
            result,
            boundary.actuator_context.arm_lower_rad,
            boundary.actuator_context.arm_upper_rad,
        )


class HistoricalGenerator:
    """Frozen historical observation and inference semantics."""

    def __init__(
        self,
        policy: BCRepresentedInference,
    ) -> None:
        if (
            policy.representation.name != "P6_residual_position_only"
            or policy.representation.action_mode != "residual"
        ):
            raise ValueError("Unexpected historical representation")

        self.policy = policy

        self.last_observation: tuple[float, ...] | None = None
        self.last_raw_target: tuple[float, ...] | None = None
        self.last_synchronized_target: tuple[float, ...] | None = None
        self.last_comparison_error: str | None = None

    def target(
        self,
        env: PandaInsertionEnv,
        boundary: ExecutionBoundary,
    ) -> FloatArray:
        self.last_observation = None
        self.last_raw_target = None
        self.last_synchronized_target = None
        self.last_comparison_error = None

        observation = bc_observation_from_env(env)

        self.last_observation = tuple(float(value) for value in observation)

        # predict() already decodes residuals into absolute targets.
        prediction = self.policy.predict(observation)

        self.last_raw_target = tuple(float(value) for value in prediction)

        # The synchronized prediction is diagnostic only.
        # It never determines the executed command.
        try:
            comparison = self.policy.predict(boundary.observation.as_array()[:23].copy())

            self.last_synchronized_target = tuple(float(value) for value in comparison)

        except (ValueError, RuntimeError) as error:
            self.last_comparison_error = f"{type(error).__name__}:{error}"

        full_command = bc_action_to_env(
            env,
            prediction,
        )

        context = boundary.actuator_context

        context.validate_command(full_command)

        previous = np.asarray(
            boundary.telemetry.transition.actuator_controls,
            dtype=np.float64,
        )

        non_arm_ids = [index for index in range(8) if index not in context.arm_ids]

        if not np.array_equal(
            full_command[non_arm_ids],
            previous[non_arm_ids],
        ):
            raise ValueError("Historical adapter changed non-arm controls")

        return validate_absolute_target(
            full_command[list(context.arm_ids)],
            context.arm_lower_rad,
            context.arm_upper_rad,
        )


@dataclass(frozen=True)
class HandoffRecord:
    measurement: PhysicalMeasurement
    simulator_sha256: str
    boundary_sha256: str
    remaining_episode_steps: int


@dataclass(frozen=True)
class CommandRecord:
    phase: str
    start_step: int
    requested_absolute_target_rad: tuple[float, ...] | None
    observed_completed_steps: int
    captured_steps: int
    accounting_uncertain_attempts: int
    error: str | None


@dataclass(frozen=True)
class QueryRecord:
    physics_step: int
    phase: str | None
    screening_eligible: bool | None
    screening_reasons: tuple[str, ...]
    reason: str
    has_candidate: bool
    accepted_for_training: bool
    nonmutating: bool
    absolute_target_rad: tuple[float, ...] | None


@dataclass(frozen=True)
class HistoricalPredictionRecord:
    physics_step: int
    observation: tuple[float, ...] | None
    absolute_target_rad: tuple[float, ...] | None
    synchronized_diagnostic_target_rad: tuple[float, ...] | None
    comparison_error: str | None


@dataclass
class EpisodeRecord:
    scenario: Scenario
    pending_interval_start_step: int | None = None
    pending_interval_phase: str | None = None
    pending_absolute_target_rad: tuple[float, ...] | None = None
    outcome: Outcome | None = None
    reason: str | None = None
    generation_outcome: str | None = None
    recovery_outcome: str | None = None
    initial_simulator_sha256: str | None = None
    initial_boundary_sha256: str | None = None
    actuator_context_sha256: str | None = None
    handoff: HandoffRecord | None = None
    screening_eligible: bool | None = None
    screening_reasons: tuple[str, ...] = ()
    generation_peaks: LoadPeaks = field(default_factory=LoadPeaks)
    recovery_peaks: LoadPeaks = field(default_factory=LoadPeaks)
    generation_accounting: ExecutionAccounting = field(default_factory=ExecutionAccounting)
    recovery_accounting: ExecutionAccounting | None = None
    commands: list[CommandRecord] = field(default_factory=list)
    expert_queries: list[QueryRecord] = field(default_factory=list)
    historical_predictions: list[HistoricalPredictionRecord] = field(default_factory=list)
    generator_nonmutation_checks: int = 0
    generator_mutations: int = 0
    final_measurement: PhysicalMeasurement | None = None
    termination_reason: str | None = None
    terminated: bool = False
    truncated: bool = False
    reconstructed_dwell_steps: int = 0
    reconstructed_dwell_start_step: int | None = None
    incorrect_success_classification: bool = False

    def finish(
        self,
        outcome: Outcome,
        reason: str,
    ) -> None:
        self.outcome = outcome
        self.reason = reason

        if self.scenario.cohort is Cohort.INITIAL or self.handoff is not None:
            self.recovery_outcome = outcome.value
        else:
            self.generation_outcome = outcome.value


class PersistenceFailure(RuntimeError):
    """Persistence failure requiring immediate experiment suspension."""


ProgressCallback = Callable[[EpisodeRecord, ExecutionResult | None], None]


def persist_progress(
    record: EpisodeRecord,
    callback: ProgressCallback | None,
    result: ExecutionResult | None = None,
) -> None:
    if callback is None:
        return

    try:
        callback(record, result)
    except Exception as error:
        raise PersistenceFailure(f"{type(error).__name__}:{error}") from error


def prepare_interval(
    record: EpisodeRecord,
    runtime: V2ExecutionRuntime,
    *,
    recovery: bool,
    target: tuple[float, ...] | None,
    callback: ProgressCallback | None,
) -> None:
    if record.pending_interval_start_step is not None:
        raise RuntimeError("Previous execution interval is unresolved")

    record.pending_interval_start_step = runtime.decision.physics_step
    record.pending_interval_phase = "recovery" if recovery else "generation"
    record.pending_absolute_target_rad = target

    persist_progress(record, callback)


def update_dwell_reconstruction(
    previous_start_step: int | None,
    *,
    physics_step: int,
    qualified: bool,
) -> tuple[int | None, int]:
    """Count elapsed intervals between consecutive qualified boundaries."""

    if type(physics_step) is not int or physics_step < 0:
        raise ValueError("Invalid dwell physics step")

    if type(qualified) is not bool:
        raise ValueError("Invalid dwell qualification")

    if previous_start_step is not None:
        if (
            type(previous_start_step) is not int
            or previous_start_step < 0
            or previous_start_step >= physics_step
        ):
            raise ValueError("Invalid previous dwell start")

    if not qualified:
        return None, 0

    start_step = physics_step if previous_start_step is None else previous_start_step

    return start_step, physics_step - start_step


def reconstruct_boundary_dwell(
    record: EpisodeRecord,
    boundary: ExecutionBoundary,
) -> None:
    """Reconstruct qualified dwell from recorded physical measurements."""

    measurement = measure_boundary(boundary)

    qualified = (
        CONFIG.target_depth_m <= measurement.depth_m < CONFIG.maximum_depth_m
        and measurement.lateral_error_m <= CONFIG.success_lateral_tolerance_m
        and measurement.orientation_error_rad <= CONFIG.orientation_tolerance_rad
        and measurement.linear_speed_m_s <= CONFIG.maximum_linear_speed_m_s
        and measurement.angular_speed_rad_s <= CONFIG.maximum_angular_speed_rad_s
        and measurement.wrist_force_n < CONFIG.maximum_wrist_force_n
        and not measurement.unintended_loaded_contact
    )

    start, elapsed = update_dwell_reconstruction(
        record.reconstructed_dwell_start_step,
        physics_step=measurement.physics_step,
        qualified=qualified,
    )

    record.reconstructed_dwell_start_step = start
    record.reconstructed_dwell_steps = elapsed


def record_execution(
    record: EpisodeRecord,
    result: ExecutionResult,
    *,
    recovery: bool,
    progress_callback: ProgressCallback | None = None,
) -> bool:
    """Retain the execution result before interpreting its outcome."""

    accounting = record.recovery_accounting if recovery else record.generation_accounting

    if accounting is None:
        raise ValueError("Missing recovery accounting")

    peaks = record.recovery_peaks if recovery else record.generation_peaks

    record.commands.append(
        CommandRecord(
            phase="recovery" if recovery else "generation",
            start_step=result.start_step,
            requested_absolute_target_rad=(result.requested_absolute_target_rad),
            observed_completed_steps=(result.observed_completed_physics_steps),
            captured_steps=result.captured_steps,
            accounting_uncertain_attempts=(result.accounting_uncertain_attempts),
            error=result.error,
        )
    )

    accounting.record(result, peaks)

    record.pending_interval_start_step = None
    record.pending_interval_phase = None
    record.pending_absolute_target_rad = None

    for transition in result.transitions:
        reconstruct_boundary_dwell(
            record,
            transition.boundary,
        )

    if result.error is not None:
        record.finish(
            Outcome.EXECUTION_ERROR,
            result.error,
        )
        persist_progress(record, progress_callback, result)
        return False

    if not accounting.integrity_passed:
        record.finish(
            Outcome.INTEGRITY_FAILURE,
            "execution_accounting_integrity_failure",
        )
        persist_progress(record, progress_callback, result)
        return False

    persist_progress(record, progress_callback, result)
    return True


def capture_handoff(
    env: PandaInsertionEnv,
    runtime: V2ExecutionRuntime,
    measurement: PhysicalMeasurement,
) -> HandoffRecord:
    if not runtime.can_query_policy:
        raise ValueError("Handoff is not policy-queryable")

    return HandoffRecord(
        measurement=measurement,
        simulator_sha256=simulator_fingerprint(env),
        boundary_sha256=boundary_fingerprint(runtime.latest),
        remaining_episode_steps=(measurement.remaining_episode_steps),
    )


def begin_recovery(
    record: EpisodeRecord,
    handoff: HandoffRecord,
) -> None:
    if record.recovery_accounting is not None:
        raise RuntimeError("Recovery already initialized")

    record.handoff = handoff

    record.recovery_accounting = ExecutionAccounting(
        initial_step=handoff.measurement.physics_step,
    )

    # The handoff measurement must contribute to recovery peaks.
    record.recovery_peaks.update(handoff.measurement)

    if record.scenario.cohort is not Cohort.INITIAL:
        record.generation_outcome = "valid_handoff"


def generate_handoff(
    env: PandaInsertionEnv,
    runtime: V2ExecutionRuntime,
    record: EpisodeRecord,
    generator: Generator,
    progress_callback: ProgressCallback | None = None,
) -> bool:
    """Stop at the first matching physical query boundary."""

    regime = record.scenario.handoff_regime

    if regime is None:
        raise ValueError("Missing generation regime")

    record.generation_peaks.update(measure_boundary(runtime.latest))

    while runtime.can_query_policy:
        boundary = runtime.latest

        measurement = measure_boundary(boundary)

        if matches_handoff_regime(
            measurement,
            regime,
            policy_queryable=True,
        ):
            begin_recovery(
                record,
                capture_handoff(
                    env,
                    runtime,
                    measurement,
                ),
            )

            return True

        before = simulator_fingerprint(env)

        target: FloatArray | None = None
        command_error: str | None = None

        try:
            target = generator.target(
                env,
                boundary,
            )

        except (ValueError, RuntimeError) as error:
            command_error = f"{type(error).__name__}:{error}"

        record.generator_nonmutation_checks += 1

        if isinstance(generator, HistoricalGenerator):
            record.historical_predictions.append(
                HistoricalPredictionRecord(
                    physics_step=measurement.physics_step,
                    observation=generator.last_observation,
                    absolute_target_rad=generator.last_raw_target,
                    synchronized_diagnostic_target_rad=(generator.last_synchronized_target),
                    comparison_error=generator.last_comparison_error,
                )
            )

        if before != simulator_fingerprint(env):
            record.generator_mutations += 1

            record.finish(
                Outcome.INTEGRITY_FAILURE,
                "generation_query_mutated_simulator",
            )

            return False

        if command_error is not None or target is None:
            record.finish(
                Outcome.GENERATOR_COMMAND_REJECTED,
                command_error or "missing_generator_target",
            )

            return False

        prepare_interval(
            record,
            runtime,
            recovery=False,
            target=tuple(float(value) for value in target),
            callback=progress_callback,
        )
        result = runtime.execute_action(
            boundary.observation,
            target,
            V2ActionMode.ABSOLUTE,
        )

        if not record_execution(
            record, result, recovery=False, progress_callback=progress_callback
        ):
            return False

    reason = runtime.decision.reason

    record.finish(
        Outcome.NO_HANDOFF,
        (reason.value if reason is not None else "policy_query_boundary_unavailable"),
    )

    return False


def classify_terminal(
    record: EpisodeRecord,
    boundary: ExecutionBoundary,
) -> None:
    decision = boundary.decision

    if decision.reason is StopReason.SUCCESS:
        valid = (
            is_strict_success(boundary)
            and (record.reconstructed_dwell_steps == CONFIG.dwell_steps)
            and (record.reconstructed_dwell_steps == decision.dwell_elapsed_steps)
        )

        if valid:
            record.finish(
                Outcome.STRICT_SUCCESS,
                "strict_v2_settled_success",
            )
        else:
            record.incorrect_success_classification = True

            record.finish(
                Outcome.INTEGRITY_FAILURE,
                "incorrect_success_classification",
            )

    elif decision.truncated:
        record.finish(
            Outcome.TIMEOUT,
            (decision.reason.value if decision.reason is not None else "truncated"),
        )

    elif decision.terminated:
        record.finish(
            Outcome.PHYSICAL_TERMINATION_FAILURE,
            (decision.reason.value if decision.reason is not None else "terminated_without_reason"),
        )

    else:
        record.finish(
            Outcome.INTEGRITY_FAILURE,
            "episode_stopped_without_terminal_decision",
        )


def recover_with_screened_expert(
    env: PandaInsertionEnv,
    runtime: V2ExecutionRuntime,
    record: EpisodeRecord,
    progress_callback: ProgressCallback | None = None,
) -> None:
    """Recover without changing screening or resetting the horizon."""

    expert = V2ScreenedExpert.from_actuator_context(runtime.actuator_context)

    first_query = True

    while runtime.can_query_policy:
        boundary = runtime.latest

        before = simulator_fingerprint(env)

        label = expert.query(
            boundary,
            V2ActionMode.ABSOLUTE,
        )

        nonmutating = before == simulator_fingerprint(env)

        record.expert_queries.append(
            QueryRecord(
                physics_step=boundary.telemetry.physics_step,
                phase=label.expert_phase,
                screening_eligible=label.screening_eligible,
                screening_reasons=label.screening_reasons,
                reason=label.reason,
                has_candidate=label.has_candidate,
                accepted_for_training=label.accepted_for_training,
                nonmutating=nonmutating,
                absolute_target_rad=label.absolute_target_rad,
            )
        )

        if first_query:
            record.screening_eligible = label.screening_eligible

            record.screening_reasons = label.screening_reasons

        if (
            not nonmutating
            or label.accepted_for_training
            or label.observation is not boundary.observation
            or label.actuator_context_sha256 != runtime.actuator_context.sha256
            or label.action_mode is not V2ActionMode.ABSOLUTE
        ):
            record.finish(
                Outcome.INTEGRITY_FAILURE,
                "expert_query_contract_violation",
            )

            return

        if label.screening_eligible is None:
            record.finish(
                Outcome.INTEGRITY_FAILURE,
                label.reason,
            )

            return

        if first_query and not label.screening_eligible:
            record.finish(
                Outcome.SCREENING_EXCLUDED,
                label.reason,
            )

            return

        if not label.has_candidate:
            record.finish(
                (
                    Outcome.INITIAL_EXPERT_ABSTENTION
                    if first_query
                    else Outcome.SUBSEQUENT_EXPERT_ABSTENTION
                ),
                label.reason,
            )

            return

        if (
            not label.screening_eligible
            or label.represented_action_rad is None
            or label.absolute_target_rad is None
            or not np.array_equal(
                label.represented_action_rad,
                label.absolute_target_rad,
            )
        ):
            record.finish(
                Outcome.INTEGRITY_FAILURE,
                "invalid_absolute_expert_candidate",
            )

            return

        first_query = False

        prepare_interval(
            record,
            runtime,
            recovery=True,
            target=label.absolute_target_rad,
            callback=progress_callback,
        )
        result = runtime.execute_action(
            boundary.observation,
            label.represented_action_rad,
            V2ActionMode.ABSOLUTE,
        )

        if not record_execution(record, result, recovery=True, progress_callback=progress_callback):
            return

    if runtime.decision.hold_required:
        prepare_interval(
            record,
            runtime,
            recovery=True,
            target=None,
            callback=progress_callback,
        )
        result = runtime.execute_terminal_hold()

        if not record_execution(record, result, recovery=True, progress_callback=progress_callback):
            return

    classify_terminal(
        record,
        runtime.latest,
    )


def run_episode(
    scenario: Scenario,
    *,
    historical_policy: BCRepresentedInference | None = None,
    permit_reserved: bool = False,
    reset_validator: Callable[[Scenario, PandaInsertionEnv, ExecutionBoundary], None] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> EpisodeRecord:
    """Execute one scenario with no replacement or horizon extension."""

    if scenario.reserved_confirmatory and not permit_reserved:
        raise ValueError("Reserved scenario execution is forbidden")

    if scenario.cohort is Cohort.HISTORICAL and historical_policy is None:
        raise ValueError("Historical policy required")

    if scenario.cohort is not Cohort.HISTORICAL and historical_policy is not None:
        raise ValueError("Unexpected historical policy")

    record = EpisodeRecord(scenario=scenario)

    env: PandaInsertionEnv | None = None
    runtime: V2ExecutionRuntime | None = None

    try:
        env = make_environment(scenario)

        runtime = V2ExecutionRuntime(env)

        initial = runtime.reset(
            seed=scenario.environment_seed,
        )

        record.initial_simulator_sha256 = simulator_fingerprint(env)

        record.initial_boundary_sha256 = boundary_fingerprint(initial)

        record.actuator_context_sha256 = runtime.actuator_context.sha256

        if reset_validator is not None:
            reset_validator(scenario, env, initial)

        persist_progress(record, progress_callback)

        if not runtime.can_query_policy:
            record.finish(
                (
                    Outcome.PHYSICAL_TERMINATION_FAILURE
                    if scenario.cohort is Cohort.INITIAL
                    else Outcome.NO_HANDOFF
                ),
                "reset_not_policy_queryable",
            )

        elif scenario.cohort is Cohort.INITIAL:
            begin_recovery(
                record,
                capture_handoff(
                    env,
                    runtime,
                    measure_boundary(initial),
                ),
            )

            recover_with_screened_expert(env, runtime, record, progress_callback=progress_callback)

        else:
            generator: Generator

            if scenario.cohort is Cohort.CONTROLLED:
                generator = ClassicalGenerator()
            else:
                if historical_policy is None:
                    raise ValueError("Missing historical policy")

                generator = HistoricalGenerator(historical_policy)

            if generate_handoff(
                env, runtime, record, generator, progress_callback=progress_callback
            ):
                recover_with_screened_expert(
                    env, runtime, record, progress_callback=progress_callback
                )

    except PersistenceFailure:
        raise

    except KeyboardInterrupt:
        record.finish(
            Outcome.INTERRUPTED,
            "keyboard_interrupt",
        )

    except Exception as error:
        record.finish(
            Outcome.EXECUTION_ERROR,
            f"{type(error).__name__}:{error}",
        )

    finally:
        if runtime is not None:
            try:
                decision = runtime.decision

                record.terminated = decision.terminated
                record.truncated = decision.truncated

                record.termination_reason = (
                    decision.reason.value if decision.reason is not None else None
                )

                record.final_measurement = measure_boundary(runtime.latest)

            except (ValueError, RuntimeError):
                # A fail-closed runtime can withdraw its boundary.
                record.final_measurement = None

        if env is not None:
            env.close()

    if record.outcome is None:
        record.finish(
            Outcome.INTEGRITY_FAILURE,
            "missing_episode_outcome",
        )

    persist_progress(record, progress_callback)

    return record
