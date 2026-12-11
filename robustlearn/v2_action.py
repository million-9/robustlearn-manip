"""Explicit V2 absolute and measured-position residual action semantics.

Encoding and decoding do not clip commands, apply normalization,
execute physics, or certify expert-label eligibility.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from robustlearn.v2_observation import (
    JOINT_POSITION_SLICE,
    V2Observation,
    observation_contract_sha256,
)

FloatArray = NDArray[np.float64]

ACTION_DIM = 7
ACTION_VERSION = "v2_joint_target_action_1"


class V2ActionMode(StrEnum):
    """Supported physical action representations."""

    ABSOLUTE = "absolute"
    RESIDUAL = "residual"


def action_contract(
    mode: V2ActionMode,
) -> dict[str, object]:
    """Return mode-specific action semantics."""
    if not isinstance(mode, V2ActionMode):
        raise ValueError("Unsupported V2 action mode")

    return {
        "schema_version": 1,
        "action_version": ACTION_VERSION,
        "dimension": ACTION_DIM,
        "unit": "rad",
        "joint_order": "panda_arm_joint_order",
        "mode": mode.value,
        "physical_conversion_dtype": "float64",
        "observation_contract_sha256": observation_contract_sha256(),
        "absolute_target": "seven_arm_actuator_position_targets",
        "residual_reference": (
            "canonical_observation_joint_positions_0_to_6"
            if mode is V2ActionMode.RESIDUAL
            else None
        ),
        "previous_target_is_residual_reference": False,
        "implicit_clipping": False,
        "normalization": "external_training_only_contract",
        "execution": "external_monitored_runtime",
    }


def action_contract_sha256(
    mode: V2ActionMode,
) -> str:
    """Fingerprint a selected physical action representation."""
    payload = json.dumps(
        action_contract(mode),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def validate_action(
    values: ArrayLike,
) -> FloatArray:
    """Validate seven finite numeric physical action values."""
    raw = np.asarray(values)

    if raw.dtype.kind not in "fiu":
        raise ValueError("Invalid action numeric dtype")

    result = np.asarray(raw, dtype=np.float64)

    if result.shape != (ACTION_DIM,):
        raise ValueError("Invalid V2 action dimension")

    if not np.all(np.isfinite(result)):
        raise ValueError("Nonfinite V2 action")

    return result.copy()


def encode_action(
    observation: V2Observation,
    absolute_target_rad: ArrayLike,
    mode: V2ActionMode,
) -> FloatArray:
    """Convert absolute targets into the selected action representation."""
    measured = observation.as_array()[
        JOINT_POSITION_SLICE
    ].astype(np.float64)

    target = validate_action(absolute_target_rad)

    if mode is V2ActionMode.ABSOLUTE:
        return target

    if mode is not V2ActionMode.RESIDUAL:
        raise ValueError("Unsupported V2 action mode")

    with np.errstate(over="ignore", invalid="ignore"):
        residual = target - measured

    return validate_action(residual)


def decode_action(
    observation: V2Observation,
    represented_action_rad: ArrayLike,
    mode: V2ActionMode,
) -> FloatArray:
    """Decode a physical action using the same observation reference."""
    measured = observation.as_array()[
        JOINT_POSITION_SLICE
    ].astype(np.float64)

    action = validate_action(represented_action_rad)

    if mode is V2ActionMode.ABSOLUTE:
        return action

    if mode is not V2ActionMode.RESIDUAL:
        raise ValueError("Unsupported V2 action mode")

    with np.errstate(over="ignore", invalid="ignore"):
        target = measured + action

    return validate_action(target)


def validate_absolute_target(
    target_rad: ArrayLike,
    lower_rad: ArrayLike,
    upper_rad: ArrayLike,
) -> FloatArray:
    """Reject rather than clip targets outside supplied actuator limits."""
    target = validate_action(target_rad)
    lower = validate_action(lower_rad)
    upper = validate_action(upper_rad)

    if np.any(lower > upper):
        raise ValueError("Invalid actuator limits")

    if np.any(target < lower) or np.any(target > upper):
        raise ValueError("Absolute target outside actuator limits")

    return target
