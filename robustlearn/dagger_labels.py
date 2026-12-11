"""Explicit expert-label contract for DAgger recovery investigation.

A structurally valid candidate is not yet a validated training label.
Expert commands remain separate from executed behaviour-policy actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch
from numpy.typing import ArrayLike

from robustlearn.bc_representation import (
    BCRepresentationConfig,
    decode_actions,
    encode_actions,
)
from robustlearn.dagger_recovery_state import (
    RecoveryLimits,
    RecoveryState,
    RecoveryStateKind,
    classify_recovery_state,
)


class ExpertLabelStatus(StrEnum):
    """Structural label status, not a physical recovery guarantee."""

    CANDIDATE = "candidate"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class ExpertLabel:
    """Immutable candidate action or explicit abstention."""

    status: ExpertLabelStatus
    state_kind: RecoveryStateKind
    reason: str
    phase: str | None
    observation: tuple[float, ...]
    absolute_target_rad: tuple[float, ...] | None
    represented_action_rad: tuple[float, ...] | None
    representation_name: str
    action_mode: str
    policy_interval_ms: int

    @property
    def has_candidate(self) -> bool:
        return self.status is ExpertLabelStatus.CANDIDATE


def build_expert_label(
    state: RecoveryState,
    *,
    limits: RecoveryLimits,
    representation: BCRepresentationConfig,
    policy_interval_ms: int,
    absolute_target_rad: ArrayLike | None,
    phase: str | None = None,
    abstention_reason: str | None = None,
) -> ExpertLabel:
    """Validate a proposed expert action without executing it.

    No invalid target is clipped or converted into a zero-action label.
    """

    if type(policy_interval_ms) is not int or policy_interval_ms <= 0:
        raise ValueError("Invalid policy interval")

    kind = classify_recovery_state(state, limits)

    def abstain(reason: str) -> ExpertLabel:
        return ExpertLabel(
            status=ExpertLabelStatus.ABSTAIN,
            state_kind=kind,
            reason=reason,
            phase=phase,
            observation=state.observation,
            absolute_target_rad=None,
            represented_action_rad=None,
            representation_name=representation.name,
            action_mode=representation.action_mode,
            policy_interval_ms=policy_interval_ms,
        )

    if kind is not RecoveryStateKind.CANDIDATE:
        return abstain(kind.value)

    if abstention_reason is not None:
        if not abstention_reason.strip():
            raise ValueError("Empty abstention reason")

        if absolute_target_rad is not None:
            raise ValueError("Abstention cannot include an expert target")

        return abstain(abstention_reason)

    if absolute_target_rad is None:
        return abstain("expert_target_unavailable")

    try:
        target = np.asarray(
            absolute_target_rad,
            dtype=np.float64,
        )
    except (TypeError, ValueError, OverflowError):
        return abstain("malformed_expert_target")

    if target.shape != (7,):
        return abstain("invalid_expert_target_shape")

    if not np.all(np.isfinite(target)):
        return abstain("nonfinite_expert_target")

    lower = np.asarray(state.arm_lower_rad, dtype=np.float64)
    upper = np.asarray(state.arm_upper_rad, dtype=np.float64)

    if np.any(target < lower) or np.any(target > upper):
        return abstain("expert_target_outside_actuator_limits")

    observation = torch.tensor(
        state.observation, dtype=torch.float64
    )

    absolute = torch.tensor(target, dtype=torch.float64)

    encoded = encode_actions(
        observation,
        absolute,
        representation,
    )

    decoded = decode_actions(
        observation,
        encoded,
        representation,
    )

    if not torch.allclose(
        decoded,
        absolute,
        atol=1e-12,
        rtol=0.0,
    ):
        return abstain("action_representation_roundtrip_failure")

    return ExpertLabel(
        status=ExpertLabelStatus.CANDIDATE,
        state_kind=kind,
        reason="structurally_valid_unverified_recovery_candidate",
        phase=phase,
        observation=state.observation,
        absolute_target_rad=tuple(float(value) for value in target),
        represented_action_rad=tuple(
            float(value) for value in encoded.tolist()
        ),
        representation_name=representation.name,
        action_mode=representation.action_mode,
        policy_interval_ms=policy_interval_ms,
    )
