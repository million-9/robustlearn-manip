"""Detached screened expert proposals for the V2 learning contract.

The adapter consumes one immutable execution boundary. It does not
read live simulator state, execute commands, or accept training labels.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike

from robustlearn.bc_representation import build_training_representations
from robustlearn.dagger_recovery_expert import (
    RecoveryExpertConfig,
    RecoveryInsertionExpert,
)
from robustlearn.dagger_recovery_screen import (
    RecoveryScreenConfig,
    ScreenedRecoveryExpert,
)
from robustlearn.dagger_recovery_state import RecoveryState
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
    decode_action,
    encode_action,
    validate_absolute_target,
    validate_action,
)
from robustlearn.v2_actuator_context import (
    V2ActuatorContext,
    actuator_context_contract_sha256,
)
from robustlearn.v2_execution import (
    ExecutionBoundary,
    execution_contract_sha256,
)
from robustlearn.v2_observation import (
    V2Observation,
    build_observation,
    observation_contract_sha256,
)
from robustlearn.v2_telemetry import telemetry_contract_sha256
from robustlearn.v2_termination import (
    DEFAULT_TERMINATION_CONFIG,
    EpisodePhase,
    sample_from_telemetry,
)

EXPERT_LABEL_VERSION = "v2_screened_expert_candidate_3"

PROFILE = DEEP_INSERTION_PROFILE

EXPERT_CONFIG = RecoveryExpertConfig()
SCREEN_CONFIG = RecoveryScreenConfig()

Vector = tuple[float, ...]


class V2LabelStatus(StrEnum):
    """Candidate validity is distinct from training acceptance."""

    CANDIDATE = "candidate"
    ABSTAIN = "abstain"


def expert_label_contract() -> dict[str, object]:
    """Describe the V2 candidate-label interface."""

    return {
        "schema_version": 1,
        "expert_label_version": EXPERT_LABEL_VERSION,
        "task_profile_sha256": PROFILE.sha256,
        "telemetry_contract_sha256": telemetry_contract_sha256(),
        "observation_contract_sha256": observation_contract_sha256(),
        "termination_contract_sha256": (
            DEFAULT_TERMINATION_CONFIG.sha256
        ),
        "execution_contract_sha256": execution_contract_sha256(),
        "action_contract_sha256": {
            mode.value: action_contract_sha256(mode)
            for mode in V2ActionMode
        },
        "expert_algorithm": "historical_screened_recovery_expert",
        "expert_configuration": asdict(EXPERT_CONFIG),
        "screening_configuration": asdict(SCREEN_CONFIG),
        "compatibility_representation": "P6_residual_position_only",
        "expert_state_source": "same_detached_execution_boundary",
        "actuator_context_contract_sha256": (
            actuator_context_contract_sha256()
        ),
        "actuator_configuration_binding": "exact_boundary_correspondence",
        "label_actuator_context_sha256": True,
        "privileged_contact_information": "expert_only",
        "query_phase": "approach_only",
        "candidate_semantics": "structural_not_physical_acceptance",
        "training_label_acceptance": False,
        "implicit_clipping": False,
        "live_simulator_access": False,
    }


def expert_label_contract_sha256() -> str:
    payload = json.dumps(
        expert_label_contract(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class V2ExpertLabel:
    """Immutable candidate or action-free abstention."""

    version: str
    contract_sha256: str
    actuator_context_sha256: str

    observation: V2Observation

    status: V2LabelStatus
    reason: str

    expert_phase: str | None

    screening_eligible: bool | None
    screening_reasons: tuple[str, ...]

    action_mode: V2ActionMode
    action_sha256: str

    absolute_target_rad: Vector | None
    represented_action_rad: Vector | None

    policy_interval_ms: int

    @property
    def has_candidate(self) -> bool:
        return self.status is V2LabelStatus.CANDIDATE

    @property
    def accepted_for_training(self) -> bool:
        """Candidate generation cannot approve training data."""
        return False


def _validate_boundary(
    boundary: ExecutionBoundary,
) -> None:
    """Reject inconsistent detached boundary components."""

    telemetry = boundary.telemetry
    observation = boundary.observation
    decision = boundary.decision

    rebuilt = build_observation(telemetry)

    if observation != rebuilt:
        raise ValueError("Observation and telemetry disagree")

    observation.as_array()

    if decision.physics_step != telemetry.physics_step:
        raise ValueError("Decision and telemetry step disagree")

    if (
        decision.phase is not EpisodePhase.APPROACH
        or decision.finished
        or decision.reason is not None
        or decision.qualified_arrival
        or decision.arrival_step is not None
        or decision.dwell_elapsed_steps != 0
        or decision.hold_elapsed_steps != 0
    ):
        raise ValueError("Expert queries require active approach")

    physical = sample_from_telemetry(telemetry)

    config = DEFAULT_TERMINATION_CONFIG

    if physical.physics_step >= config.maximum_episode_steps:
        raise ValueError("Episode budget exhausted")

    if physical.depth_m >= config.maximum_depth_m:
        raise ValueError("Excessive depth")

    if physical.wrist_force_n >= config.maximum_wrist_force_n:
        raise ValueError("Wrist force limit")

    if physical.unintended_loaded_contact:
        raise ValueError("Unintended loaded contact")

    if (
        physical.depth_m > 0.0
        and physical.lateral_error_m
        >= config.failure_lateral_error_m
    ):
        raise ValueError("Lateral task failure")

    if (
        physical.depth_m >= config.target_depth_m
        and physical.lateral_error_m
        <= config.success_lateral_tolerance_m
    ):
        raise ValueError("Geometric arrival requires terminal handling")

    # The legacy expert has no post-target stabilization phase.
    # Do not request further insertion at or beyond target depth.
    if physical.depth_m >= config.target_depth_m:
        raise ValueError("Expert target-depth domain exhausted")


def build_expert_state(
    boundary: ExecutionBoundary,
    *,
    arm_lower_rad: ArrayLike,
    arm_upper_rad: ArrayLike,
    arm_ids: tuple[int, ...],
) -> RecoveryState:
    """Adapt one V2 boundary to the historical physical-state API."""

    _validate_boundary(boundary)

    context = boundary.actuator_context

    context.validate_arm_configuration(
        arm_ids=arm_ids,
        arm_lower_rad=arm_lower_rad,
        arm_upper_rad=arm_upper_rad,
    )

    context.validate_command(
        boundary.telemetry.transition.actuator_controls
    )

    current = boundary.telemetry.current

    transition = boundary.telemetry.transition

    lower = validate_action(arm_lower_rad)
    upper = validate_action(arm_upper_rad)

    if np.any(lower > upper):
        raise ValueError("Invalid arm actuator limits")

    if (
        len(arm_ids) != 7
        or len(set(arm_ids)) != 7
        or any(
            type(index) is not int or index < 0 or index >= 8
            for index in arm_ids
        )
    ):
        raise ValueError("Invalid arm actuator mapping")

    controls = np.asarray(
        transition.actuator_controls,
        dtype=np.float64,
    )

    if (
        controls.shape != (8,)
        or not np.all(np.isfinite(controls))
    ):
        raise ValueError("Invalid recorded actuator controls")

    previous = validate_absolute_target(
        current.previous_arm_targets_rad,
        lower,
        upper,
    )

    if not np.array_equal(
        controls[list(arm_ids)],
        previous,
    ):
        raise ValueError("Previous targets and actuator controls disagree")

    jacobian = np.asarray(
        current.peg_tip_jacobian,
        dtype=np.float64,
    )

    if (
        jacobian.shape != (6, 7)
        or not np.all(np.isfinite(jacobian))
    ):
        raise ValueError("Invalid expert Jacobian")

    axis = np.asarray(
        current.insertion_axis_world,
        dtype=np.float64,
    )

    relative = (
        np.asarray(current.peg_tip_position_m)
        - np.asarray(current.receptacle_position_m)
    )

    expected_lateral = (
        relative
        - float(np.dot(relative, axis)) * axis
    )

    lateral = np.asarray(
        current.lateral_vector_m,
        dtype=np.float64,
    )

    if (
        lateral.shape != (3,)
        or not np.all(np.isfinite(lateral))
        or not np.allclose(
            lateral,
            expected_lateral,
            atol=1e-10,
            rtol=0.0,
        )
    ):
        raise ValueError("Inconsistent lateral vector")

    force = float(
        np.linalg.norm(
            transition.wrist_force_world_n
        )
    )

    if not math.isfinite(force):
        raise ValueError("Invalid wrist force magnitude")

    observation = boundary.observation.as_array()

    return RecoveryState(
        time_s=current.time_s,
        observation=tuple(
            float(value) for value in observation[:23]
        ),
        measured_joints_rad=current.joint_positions_rad,
        previous_arm_targets_rad=current.previous_arm_targets_rad,
        actuator_controls=transition.actuator_controls,
        arm_lower_rad=tuple(float(value) for value in lower),
        arm_upper_rad=tuple(float(value) for value in upper),
        peg_tip_position_m=current.peg_tip_position_m,
        receptacle_position_m=current.receptacle_position_m,
        insertion_axis_world=current.insertion_axis_world,
        lateral_vector_m=current.lateral_vector_m,
        peg_rotation_world=current.peg_rotation_world,
        receptacle_rotation_world=current.receptacle_rotation_world,
        peg_tip_jacobian=current.peg_tip_jacobian,
        wrist_force_world_n=transition.wrist_force_world_n,
        wrist_torque_world_nm=transition.wrist_torque_world_nm,
        insertion_depth_m=current.insertion_depth_m,
        lateral_error_m=current.lateral_error_m,
        success_depth_m=PROFILE.target_depth_m,
        success_lateral_tolerance_m=(
            PROFILE.success_lateral_tolerance_m
        ),
        wrist_force_magnitude_n=force,
        task_success=False,
        task_failure=False,
        contacts=transition.contacts,
    )


class V2ScreenedExpert:
    """Generate detached V2 expert candidates without executing them."""

    def __init__(
        self,
        *,
        arm_lower_rad: ArrayLike,
        arm_upper_rad: ArrayLike,
        arm_ids: tuple[int, ...],
    ) -> None:
        self._lower = validate_action(arm_lower_rad)
        self._upper = validate_action(arm_upper_rad)

        if np.any(self._lower > self._upper):
            raise ValueError("Invalid arm actuator limits")

        if (
            len(arm_ids) != 7
            or len(set(arm_ids)) != 7
            or any(
                type(index) is not int
                or index < 0
                or index >= 8
                for index in arm_ids
            )
        ):
            raise ValueError("Invalid arm actuator mapping")

        self._arm_ids = tuple(arm_ids)

        self._expert = ScreenedRecoveryExpert(
            expert=RecoveryInsertionExpert(
                profile=PROFILE,
                config=EXPERT_CONFIG,
            ),
            config=SCREEN_CONFIG,
        )

        self._representation = next(
            item
            for item in build_training_representations()
            if item.name == "P6_residual_position_only"
        )

    @classmethod
    def from_actuator_context(
        cls,
        context: V2ActuatorContext,
    ) -> V2ScreenedExpert:
        return cls(
            arm_lower_rad=context.arm_lower_rad,
            arm_upper_rad=context.arm_upper_rad,
            arm_ids=context.arm_ids,
        )

    def _label(
        self,
        boundary: ExecutionBoundary,
        mode: V2ActionMode,
        *,
        reason: str,
        phase: str | None = None,
        screening_eligible: bool | None = None,
        screening_reasons: tuple[str, ...] = (),
        target: Vector | None = None,
        represented: Vector | None = None,
    ) -> V2ExpertLabel:

        if (target is None) != (represented is None):
            raise ValueError("Incomplete expert action")

        status = (
            V2LabelStatus.ABSTAIN
            if target is None
            else V2LabelStatus.CANDIDATE
        )

        return V2ExpertLabel(
            version=EXPERT_LABEL_VERSION,
            contract_sha256=expert_label_contract_sha256(),
            actuator_context_sha256=boundary.actuator_context.sha256,
            observation=boundary.observation,
            status=status,
            reason=reason,
            expert_phase=phase,
            screening_eligible=screening_eligible,
            screening_reasons=screening_reasons,
            action_mode=mode,
            action_sha256=action_contract_sha256(mode),
            absolute_target_rad=target,
            represented_action_rad=represented,
            policy_interval_ms=PROFILE.timing.policy_interval_ms,
        )

    def query(
        self,
        boundary: ExecutionBoundary,
        mode: V2ActionMode = V2ActionMode.RESIDUAL,
    ) -> V2ExpertLabel:
        """Return a screened candidate or an explicit abstention."""

        if not isinstance(mode, V2ActionMode):
            raise ValueError("Unsupported expert action mode")

        try:
            state = build_expert_state(
                boundary,
                arm_lower_rad=self._lower,
                arm_upper_rad=self._upper,
                arm_ids=self._arm_ids,
            )

            result = self._expert.query(
                state,
                self._representation,
            )

            proposal = result.proposal

            screening_reasons = tuple(
                str(reason)
                for reason in result.screening.reasons
            )

            if (
                not result.screening.eligible
                or not proposal.label.has_candidate
            ):
                return self._label(
                    boundary,
                    mode,
                    reason=proposal.label.reason,
                    phase=proposal.phase.value,
                    screening_eligible=result.screening.eligible,
                    screening_reasons=screening_reasons,
                )

            if proposal.label.absolute_target_rad is None:
                raise ValueError("Candidate missing absolute target")

            target = validate_absolute_target(
                proposal.label.absolute_target_rad,
                self._lower,
                self._upper,
            )

            represented = encode_action(
                boundary.observation,
                target,
                mode,
            )

            decoded = decode_action(
                boundary.observation,
                represented,
                mode,
            )

            if not np.allclose(
                decoded,
                target,
                atol=1e-12,
                rtol=0.0,
            ):
                raise ValueError("Expert action roundtrip mismatch")

            return self._label(
                boundary,
                mode,
                reason="screened_structural_candidate",
                phase=proposal.phase.value,
                screening_eligible=True,
                screening_reasons=screening_reasons,
                target=tuple(float(value) for value in target),
                represented=tuple(
                    float(value) for value in represented
                ),
            )

        except (
            TypeError,
            ValueError,
            RuntimeError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as error:
            return self._label(
                boundary,
                mode,
                reason=(
                    f"invalid_expert_boundary:"
                    f"{type(error).__name__}:{error}"
                ),
            )
