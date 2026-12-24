"""Monitored V2 demonstration collection orchestration.

This module produces raw evidence and execution-linked candidates.
It does not approve any sample for training.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.prospective_recovery import (
    HandoffRegime,
    matches_handoff_regime,
    measure_boundary,
)
from robustlearn.prospective_recovery_runner import (
    ClassicalGenerator,
    Cohort,
    EpisodeRecord,
    Outcome,
    PersistenceFailure,
    QueryRecord,
    Scenario,
    begin_recovery,
    boundary_fingerprint,
    capture_handoff,
    classify_terminal,
    generate_handoff,
    integration_state,
    make_environment,
    persist_progress,
    prepare_interval,
    record_execution,
    simulator_fingerprint,
)
from robustlearn.v2_action import V2ActionMode
from robustlearn.v2_demonstration_capture import (
    DemonstrationCaptureError,
    capture_expert_candidate,
    verify_candidate_execution,
)
from robustlearn.v2_demonstration_contract import (
    V2DemonstrationCandidate,
    require_sha256,
)
from robustlearn.v2_demonstration_protocol import CollectionScenario
from robustlearn.v2_demonstration_reset import (
    PhysicalResetFingerprint,
    fingerprint_reset_boundary,
)
from robustlearn.v2_execution import (
    ExecutionBoundary,
    ExecutionResult,
    V2ExecutionRuntime,
)
from robustlearn.v2_expert import V2ExpertLabel, V2ScreenedExpert


@dataclass(frozen=True, slots=True)
class ExpectedCollectionReset:
    """Preverified reset identity from the collection preflight."""

    fingerprints: PhysicalResetFingerprint
    boundary_sha256: str
    simulator_sha256: str

    def __post_init__(self) -> None:
        require_sha256(self.boundary_sha256, "reset boundary")
        require_sha256(self.simulator_sha256, "reset simulator")


@dataclass(frozen=True, slots=True)
class CollectionEpisodeReport:
    """Episode results, without dataset acceptance."""

    record: EpisodeRecord
    reset_verified: bool
    candidates: tuple[V2DemonstrationCandidate, ...]
    execution_verified_candidate_sha256: tuple[str, ...]


class CollectionEvidenceSink(Protocol):
    """Required persistence interface for collection evidence."""

    def start(self, record: EpisodeRecord) -> None: ...

    def reset(
        self,
        record: EpisodeRecord,
        boundary: ExecutionBoundary,
        integration: tuple[float, ...],
        actual: ExpectedCollectionReset,
    ) -> None: ...

    def checkpoint(
        self,
        record: EpisodeRecord,
        result: ExecutionResult | None,
    ) -> None: ...

    def query(
        self,
        record: EpisodeRecord,
        boundary: ExecutionBoundary,
        label: V2ExpertLabel,
        nonmutating: bool,
    ) -> None: ...

    def candidate(
        self,
        record: EpisodeRecord,
        sample: V2DemonstrationCandidate,
    ) -> None: ...

    def finalize(self, report: CollectionEpisodeReport) -> None: ...


def _persist(operation: Callable[[], None]) -> None:
    try:
        operation()
    except PersistenceFailure:
        raise
    except Exception as error:
        raise PersistenceFailure(f"Collection evidence persistence failed: {error}") from error


def runtime_scenario(collection: CollectionScenario) -> Scenario:
    """Convert an authorized collection specification into a V2 scenario."""

    identity = collection.identity
    offsets = identity.offsets

    return Scenario(
        scenario_id=identity.scenario_id,
        cohort=(Cohort.CONTROLLED if collection.requires_controlled_handoff else Cohort.INITIAL),
        condition=collection.condition,
        environment_seed=identity.environment_seed,
        x_m=offsets.x_m,
        y_m=offsets.y_m,
        yaw_rad=offsets.yaw_rad,
        handoff_regime=(
            HandoffRegime.UNLOADED_APPROACH if collection.requires_controlled_handoff else None
        ),
        reserved_confirmatory=False,
    )


def collect_with_screened_expert(
    env: PandaInsertionEnv,
    runtime: V2ExecutionRuntime,
    record: EpisodeRecord,
    sink: CollectionEvidenceSink,
    candidates: list[V2DemonstrationCandidate],
    execution_verified: list[str],
) -> None:
    """Execute screened residual actions after recording expert queries."""

    expert = V2ScreenedExpert.from_actuator_context(runtime.actuator_context)

    first_query = True

    while runtime.can_query_policy:
        boundary = runtime.latest

        before = simulator_fingerprint(env)

        label = expert.query(
            boundary,
            V2ActionMode.RESIDUAL,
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

        _persist(
            partial(
                sink.query,
                record,
                boundary,
                label,
                nonmutating,
            )
        )

        if (
            not nonmutating
            or label.accepted_for_training
            or label.observation is not boundary.observation
            or label.actuator_context_sha256 != runtime.actuator_context.sha256
            or label.action_mode is not V2ActionMode.RESIDUAL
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

        try:
            candidate = capture_expert_candidate(
                episode_id=record.scenario.scenario_id,
                interval_index=len(record.commands),
                boundary=boundary,
                label=label,
            )

        except ValueError as error:
            record.finish(
                Outcome.INTEGRITY_FAILURE,
                f"candidate_capture_failure:{error}",
            )
            return

        _persist(partial(sink.candidate, record, candidate))
        candidates.append(candidate)

        first_query = False

        prepare_interval(
            record,
            runtime,
            recovery=True,
            target=candidate.requested_absolute_target_rad,
            callback=sink.checkpoint,
        )

        result = runtime.execute_action(
            boundary.observation,
            candidate.residual_action_rad,
            V2ActionMode.RESIDUAL,
        )

        # The existing helper retains accounting and physics evidence
        # through the persistence callback before correspondence checks.
        if not record_execution(
            record,
            result,
            recovery=True,
            progress_callback=sink.checkpoint,
        ):
            return

        try:
            verify_candidate_execution(candidate, result)

        except DemonstrationCaptureError as error:
            record.finish(
                Outcome.INTEGRITY_FAILURE,
                f"candidate_execution_failure:{error}",
            )
            return

        execution_verified.append(candidate.sha256())

    if runtime.decision.hold_required:
        prepare_interval(
            record,
            runtime,
            recovery=True,
            target=None,
            callback=sink.checkpoint,
        )

        result = runtime.execute_terminal_hold()

        if not record_execution(
            record,
            result,
            recovery=True,
            progress_callback=sink.checkpoint,
        ):
            return

    classify_terminal(record, runtime.latest)


def run_collection_episode(
    collection: CollectionScenario,
    *,
    expected_reset: ExpectedCollectionReset,
    sink: CollectionEvidenceSink,
) -> CollectionEpisodeReport:
    """Execute one preplanned collection attempt without replacement.

    The external launch gate must authorize the collection population.
    This function additionally requires exact reset correspondence.
    """

    scenario = runtime_scenario(collection)

    record = EpisodeRecord(scenario=scenario)

    candidates: list[V2DemonstrationCandidate] = []
    execution_verified: list[str] = []

    reset_verified = False

    env: PandaInsertionEnv | None = None
    runtime: V2ExecutionRuntime | None = None

    _persist(lambda: sink.start(record))

    try:
        env = make_environment(scenario)

        runtime = V2ExecutionRuntime(env)

        initial = runtime.reset(
            seed=scenario.environment_seed,
        )

        integration = integration_state(env)

        actual_reset = ExpectedCollectionReset(
            fingerprints=fingerprint_reset_boundary(
                initial,
                integration,
            ),
            boundary_sha256=boundary_fingerprint(initial),
            simulator_sha256=simulator_fingerprint(env),
        )

        record.initial_simulator_sha256 = actual_reset.simulator_sha256
        record.initial_boundary_sha256 = actual_reset.boundary_sha256
        record.actuator_context_sha256 = runtime.actuator_context.sha256

        integration_values = tuple(float(value) for value in integration)

        _persist(
            lambda: sink.reset(
                record,
                initial,
                integration_values,
                actual_reset,
            )
        )

        if (
            actual_reset != expected_reset
            or float(env.simulation.data.time) != 0.0
            or not runtime.can_query_policy
        ):
            record.finish(
                Outcome.INTEGRITY_FAILURE,
                "collection_reset_correspondence_failure",
            )

        else:
            reset_verified = True

            persist_progress(record, sink.checkpoint)

            if collection.requires_controlled_handoff:
                handoff_reached = generate_handoff(
                    env,
                    runtime,
                    record,
                    ClassicalGenerator(),
                    progress_callback=sink.checkpoint,
                )

                if handoff_reached:
                    measurement = measure_boundary(runtime.latest)

                    if not matches_handoff_regime(
                        measurement,
                        HandoffRegime.UNLOADED_APPROACH,
                        policy_queryable=runtime.can_query_policy,
                    ):
                        record.finish(
                            Outcome.INTEGRITY_FAILURE,
                            "unauthorized_controlled_handoff",
                        )

                    else:
                        collect_with_screened_expert(
                            env,
                            runtime,
                            record,
                            sink,
                            candidates,
                            execution_verified,
                        )

            else:
                begin_recovery(
                    record,
                    capture_handoff(
                        env,
                        runtime,
                        measure_boundary(initial),
                    ),
                )

                collect_with_screened_expert(
                    env,
                    runtime,
                    record,
                    sink,
                    candidates,
                    execution_verified,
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
                record.final_measurement = None

        if env is not None:
            env.close()

    if record.outcome is None:
        record.finish(
            Outcome.INTEGRITY_FAILURE,
            "missing_collection_episode_outcome",
        )

    report = CollectionEpisodeReport(
        record=record,
        reset_verified=reset_verified,
        candidates=tuple(candidates),
        execution_verified_candidate_sha256=tuple(execution_verified),
    )

    _persist(lambda: sink.finalize(report))

    return report
