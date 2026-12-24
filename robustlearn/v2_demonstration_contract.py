"""Versioned structural candidate contract for V2 demonstrations.

Candidate validity is not dataset acceptance. Independent execution,
episode, provenance, coverage and leakage checks remain mandatory.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass

import numpy as np

from robustlearn.v2_action import (
    ACTION_DIM,
    V2ActionMode,
    action_contract_sha256,
    validate_action,
)
from robustlearn.v2_execution import (
    execution_contract,
    execution_contract_sha256,
)
from robustlearn.v2_expert import expert_label_contract_sha256
from robustlearn.v2_observation import (
    JOINT_POSITION_SLICE,
    OBSERVATION_DIM,
    observation_contract_sha256,
    validate_observation,
)
from robustlearn.v2_telemetry import (
    PHYSICS_TIMESTEP_S,
    telemetry_contract_sha256,
)
from robustlearn.v2_termination import DEFAULT_TERMINATION_CONFIG

DEMONSTRATION_SCHEMA_VERSION = "v2_demonstration_schema_1"
DEMONSTRATION_DATASET_VERSION = "v2.0"

ACTION_MODE = V2ActionMode.RESIDUAL

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def require_sha256(value: object, name: str) -> str:
    """Require a canonical lowercase SHA-256 digest."""

    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid SHA-256 digest: {name}")

    return value


def canonical_sha256(payload: object) -> str:
    """Fingerprint a finite, deterministically serialized JSON payload."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def demonstration_contract() -> dict[str, object]:
    """Describe the candidate representation independently of V1."""

    execution = execution_contract()

    termination_digest = require_sha256(
        DEFAULT_TERMINATION_CONFIG.sha256,
        "termination_contract",
    )

    policy_steps = execution["physics_steps_per_policy_update"]

    if type(policy_steps) is not int or policy_steps <= 0:
        raise ValueError("Invalid policy interval in execution contract")

    return {
        "schema_version": DEMONSTRATION_SCHEMA_VERSION,
        "dataset_version": DEMONSTRATION_DATASET_VERSION,
        "task": {
            "profile_sha256": require_sha256(
                execution["task_profile_sha256"],
                "task_profile",
            ),
            "target_depth_m": DEFAULT_TERMINATION_CONFIG.target_depth_m,
            "maximum_depth_m": DEFAULT_TERMINATION_CONFIG.maximum_depth_m,
        },
        "contracts": {
            "observation_sha256": observation_contract_sha256(),
            "action_sha256": action_contract_sha256(ACTION_MODE),
            "execution_sha256": execution_contract_sha256(),
            "expert_sha256": expert_label_contract_sha256(),
            "telemetry_sha256": telemetry_contract_sha256(),
            "termination_sha256": termination_digest,
        },
        "observation": {
            "dimension": OBSERVATION_DIM,
            "dtype": "float32",
            "source": "canonical_v2_decision_boundary",
        },
        "action": {
            "dimension": ACTION_DIM,
            "dtype": "float64",
            "mode": ACTION_MODE.value,
            "reference": "canonical_observed_joint_position",
            "implicit_clipping": False,
        },
        "sampling": {
            "physics_timestep_s": PHYSICS_TIMESTEP_S,
            "physics_steps_per_policy_update": policy_steps,
            "policy_interval_s": policy_steps * PHYSICS_TIMESTEP_S,
            "sample_unit": "screened_expert_decision",
            "physics_transition_duplication": False,
            "terminal_hold_labels": False,
            "generator_command_labels": False,
        },
        "candidate_fields": list(V2DemonstrationCandidate.__dataclass_fields__),
        "candidate_semantics": "structural_candidate_only",
        "independent_dataset_acceptance_required": True,
        "historical_v1_compatible_schema": False,
    }


def demonstration_contract_sha256() -> str:
    """Fingerprint the entire demonstration candidate contract."""

    return canonical_sha256(demonstration_contract())


def _require_index(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid nonnegative index: {name}")


def _require_float_tuple(
    values: object,
    dimension: int,
    name: str,
) -> None:
    if not isinstance(values, tuple) or len(values) != dimension:
        raise ValueError(f"Invalid vector dimension: {name}")

    if any(type(value) is not float or not math.isfinite(value) for value in values):
        raise ValueError(f"Invalid finite float vector: {name}")


@dataclass(frozen=True, slots=True)
class V2DemonstrationCandidate:
    """Immutable expert candidate linked to one execution interval.

    interval_index is zero-based within the collection evidence
    for the source episode.

    This record cannot certify physical success, supported recovery,
    execution integrity, or eligibility for a training split.
    """

    episode_id: str
    interval_index: int
    decision_physics_step: int
    decision_time_s: float

    boundary_sha256: str
    actuator_context_sha256: str
    contract_sha256: str

    observation: tuple[float, ...]
    residual_action_rad: tuple[float, ...]
    requested_absolute_target_rad: tuple[float, ...]

    expert_phase: str
    screening_eligible: bool
    screening_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.episode_id, str) or not _ID_PATTERN.fullmatch(self.episode_id):
            raise ValueError("Invalid episode identity")

        _require_index(self.interval_index, "interval_index")
        _require_index(
            self.decision_physics_step,
            "decision_physics_step",
        )

        if self.decision_physics_step >= (DEFAULT_TERMINATION_CONFIG.maximum_episode_steps):
            raise ValueError("Decision outside episode horizon")

        if (
            type(self.decision_time_s) is not float
            or not math.isfinite(self.decision_time_s)
            or self.decision_time_s < 0.0
            or not math.isclose(
                self.decision_time_s,
                self.decision_physics_step * PHYSICS_TIMESTEP_S,
                rel_tol=0.0,
                abs_tol=1e-8,
            )
        ):
            raise ValueError("Decision timestamp mismatch")

        require_sha256(self.boundary_sha256, "boundary")
        require_sha256(
            self.actuator_context_sha256,
            "actuator_context",
        )
        require_sha256(self.contract_sha256, "demonstration_contract")

        if self.contract_sha256 != demonstration_contract_sha256():
            raise ValueError("Demonstration contract mismatch")

        _require_float_tuple(
            self.observation,
            OBSERVATION_DIM,
            "observation",
        )
        _require_float_tuple(
            self.residual_action_rad,
            ACTION_DIM,
            "residual_action_rad",
        )
        _require_float_tuple(
            self.requested_absolute_target_rad,
            ACTION_DIM,
            "requested_absolute_target_rad",
        )

        # Immutable serialized tuples do not retain NumPy dtype.
        # Reconstruct the canonical dtype before strict validation.
        # The exact-value comparison below rejects silent rounding.
        with np.errstate(over="ignore", invalid="ignore"):
            canonical = np.asarray(self.observation, dtype=np.float32)

        observation = validate_observation(canonical)

        if not np.array_equal(
            observation.astype(np.float64),
            np.asarray(self.observation, dtype=np.float64),
        ):
            raise ValueError("Observation is not canonical float32")

        residual = validate_action(self.residual_action_rad)
        target = validate_action(self.requested_absolute_target_rad)

        measured = observation[JOINT_POSITION_SLICE].astype(np.float64)

        if not np.allclose(
            measured + residual,
            target,
            atol=1e-12,
            rtol=0.0,
        ):
            raise ValueError("Residual action roundtrip mismatch")

        if not isinstance(self.expert_phase, str) or not self.expert_phase.strip():
            raise ValueError("Missing expert phase")

        if self.screening_eligible is not True:
            raise ValueError("Candidate is not screening eligible")

        if not isinstance(self.screening_reasons, tuple) or any(
            not isinstance(reason, str) or not reason.strip() for reason in self.screening_reasons
        ):
            raise ValueError("Invalid screening reasons")

    def to_dict(self) -> dict[str, object]:
        """Serialize candidate fields without claiming acceptance."""

        return asdict(self)

    def sha256(self) -> str:
        """Fingerprint the immutable candidate record."""

        return canonical_sha256(self.to_dict())
