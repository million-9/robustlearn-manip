"""Decision-boundary candidate capture and execution correspondence."""

from __future__ import annotations

import numpy as np

from robustlearn.prospective_recovery_runner import boundary_fingerprint
from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
    decode_action,
    encode_action,
)
from robustlearn.v2_demonstration_contract import (
    V2DemonstrationCandidate,
    demonstration_contract_sha256,
)
from robustlearn.v2_execution import (
    ExecutionBoundary,
    ExecutionResult,
    execution_contract,
)
from robustlearn.v2_expert import (
    EXPERT_LABEL_VERSION,
    V2ExpertLabel,
    expert_label_contract_sha256,
)
from robustlearn.v2_observation import (
    OBSERVATION_VERSION,
    observation_contract_sha256,
    validate_observation,
)
from robustlearn.v2_telemetry import PHYSICS_TIMESTEP_S


class DemonstrationCaptureError(ValueError):
    """Invalid demonstration candidate or execution correspondence."""


def _policy_steps() -> int:
    steps = execution_contract()["physics_steps_per_policy_update"]

    if type(steps) is not int or steps <= 0:
        raise DemonstrationCaptureError("Invalid execution policy interval")

    return steps


def capture_expert_candidate(
    *,
    episode_id: str,
    interval_index: int,
    boundary: ExecutionBoundary,
    label: V2ExpertLabel,
) -> V2DemonstrationCandidate:
    """Capture a structurally eligible expert proposal before execution.

    The caller must independently verify query nonmutation and retain
    abstentions and rejected proposals in the raw episode evidence.
    """

    observation = boundary.observation
    step = boundary.telemetry.physics_step

    if (
        boundary.decision.finished
        or boundary.decision.hold_required
        or boundary.decision.physics_step != step
        or observation.physics_step != step
    ):
        raise DemonstrationCaptureError("Invalid expert decision boundary")

    if (
        observation.version != OBSERVATION_VERSION
        or observation.contract_sha256 != observation_contract_sha256()
    ):
        raise DemonstrationCaptureError("Observation contract mismatch")

    if (
        label.version != EXPERT_LABEL_VERSION
        or label.contract_sha256 != expert_label_contract_sha256()
    ):
        raise DemonstrationCaptureError("Expert contract mismatch")

    if label.observation is not observation:
        raise DemonstrationCaptureError("Expert observation identity mismatch")

    if label.actuator_context_sha256 != boundary.actuator_context.sha256:
        raise DemonstrationCaptureError("Expert actuator context mismatch")

    if label.accepted_for_training:
        raise DemonstrationCaptureError("Expert cannot independently approve training data")

    if (
        label.action_mode is not V2ActionMode.RESIDUAL
        or label.action_sha256 != action_contract_sha256(V2ActionMode.RESIDUAL)
    ):
        raise DemonstrationCaptureError("Expert residual action contract mismatch")

    expected_interval_ms = round(_policy_steps() * PHYSICS_TIMESTEP_S * 1000)

    if label.policy_interval_ms != expected_interval_ms:
        raise DemonstrationCaptureError("Expert policy interval mismatch")

    if (
        label.screening_eligible is not True
        or not label.has_candidate
        or label.absolute_target_rad is None
        or label.represented_action_rad is None
        or label.expert_phase is None
        or label.reason != "screened_structural_candidate"
    ):
        raise DemonstrationCaptureError("Expert proposal is not an eligible structural candidate")

    canonical = validate_observation(observation.as_array())

    expected_residual = encode_action(
        observation,
        label.absolute_target_rad,
        V2ActionMode.RESIDUAL,
    )

    if not np.array_equal(
        expected_residual,
        label.represented_action_rad,
    ):
        raise DemonstrationCaptureError("Expert residual encoding mismatch")

    decoded_target = decode_action(
        observation,
        label.represented_action_rad,
        V2ActionMode.RESIDUAL,
    )

    if not np.allclose(
        decoded_target,
        label.absolute_target_rad,
        atol=1e-12,
        rtol=0.0,
    ):
        raise DemonstrationCaptureError("Expert residual decoding mismatch")

    return V2DemonstrationCandidate(
        episode_id=episode_id,
        interval_index=interval_index,
        decision_physics_step=step,
        decision_time_s=float(observation.time_s),
        boundary_sha256=boundary_fingerprint(boundary),
        actuator_context_sha256=boundary.actuator_context.sha256,
        contract_sha256=demonstration_contract_sha256(),
        observation=tuple(float(value) for value in canonical),
        residual_action_rad=tuple(float(value) for value in label.represented_action_rad),
        requested_absolute_target_rad=tuple(float(value) for value in label.absolute_target_rad),
        expert_phase=label.expert_phase,
        screening_eligible=True,
        screening_reasons=label.screening_reasons,
    )


def verify_candidate_execution(
    candidate: V2DemonstrationCandidate,
    result: ExecutionResult,
) -> None:
    """Verify one candidate against its corresponding execution result.

    Raw evidence must be persisted before calling this verifier.
    Passing this function does not establish final episode success,
    recovery authorization, or dataset acceptance.
    """

    if result.error is not None:
        raise DemonstrationCaptureError("Candidate execution reported an error")

    if result.start_step != candidate.decision_physics_step:
        raise DemonstrationCaptureError("Candidate execution start step mismatch")

    if result.requested_action_mode is not V2ActionMode.RESIDUAL:
        raise DemonstrationCaptureError("Candidate executed under incorrect action mode")

    if result.requested_action_rad is None or not np.array_equal(
        result.requested_action_rad,
        candidate.residual_action_rad,
    ):
        raise DemonstrationCaptureError("Executed requested residual action mismatch")

    if result.requested_absolute_target_rad is None or not np.allclose(
        result.requested_absolute_target_rad,
        candidate.requested_absolute_target_rad,
        atol=1e-12,
        rtol=0.0,
    ):
        raise DemonstrationCaptureError("Executed requested absolute target mismatch")

    if (
        not result.physics_accounting_complete
        or result.accounting_uncertain_attempts != 0
        or result.uncaptured_physics_steps != 0
        or result.uncaptured_attempts != 0
    ):
        raise DemonstrationCaptureError("Candidate execution accounting incomplete")

    if (
        result.planned_steps <= 0
        or result.planned_steps > _policy_steps()
        or result.captured_steps <= 0
        or result.captured_steps > result.planned_steps
        or result.captured_steps != result.observed_completed_physics_steps
        or result.captured_steps != len(result.transitions)
    ):
        raise DemonstrationCaptureError("Invalid candidate interval accounting")

    if (
        not result.schedule_completed
        and not result.decision.hold_required
        and not result.decision.finished
    ):
        raise DemonstrationCaptureError("Unexplained incomplete execution interval")

    for index, transition in enumerate(result.transitions, start=1):
        boundary = transition.boundary
        expected_step = result.start_step + index

        if (
            boundary.telemetry.physics_step != expected_step
            or boundary.observation.physics_step != expected_step
            or boundary.decision.physics_step != expected_step
        ):
            raise DemonstrationCaptureError("Noncontiguous execution boundary")

        if boundary.actuator_context.sha256 != (candidate.actuator_context_sha256):
            raise DemonstrationCaptureError("Execution actuator context changed")

        command = np.asarray(transition.command)

        if (
            command.ndim != 1
            or command.size == 0
            or not np.all(np.isfinite(command))
            or not np.array_equal(
                command,
                boundary.telemetry.transition.actuator_controls,
            )
        ):
            raise DemonstrationCaptureError("Applied actuator command correspondence failure")

    if result.decision != result.transitions[-1].boundary.decision:
        raise DemonstrationCaptureError("Final execution decision mismatch")
