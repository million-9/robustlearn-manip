"""Frozen simulation-only admission and monitoring for cohort D."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from robustlearn.prospective_recovery import PhysicalMeasurement

MAXIMUM_DEPTH_M = 0.045
MAXIMUM_WRIST_FORCE_N = 20.0
MAXIMUM_NORMAL_LOAD_N = 25.0
MAXIMUM_LATERAL_ERROR_M = 0.002
MAXIMUM_TRACKING_ERROR_RAD = 0.03
MINIMUM_REMAINING_STEPS = 2000
MAXIMUM_DIAGNOSTIC_EXECUTIONS = 40
EPISODE_HORIZON_STEPS = 12000

ALLOWED_SCREENING_REASONS = frozenset(
    {
        "unsupported_loaded_depth",
        "unsupported_loaded_lateral_error",
    }
)


class DiagnosticReason(StrEnum):
    INVALID_STATE = "invalid_state"
    NOT_POLICY_QUERYABLE = "not_policy_queryable"
    NOT_CANDIDATE_STATE = "not_candidate_state"
    SCREEN_NOT_UNSUPPORTED = "screen_not_unsupported"
    UNSUPPORTED_REASON_NOT_ALLOWED = "unsupported_reason_not_allowed"
    HANDOFF_REPLAY_MISMATCH = "handoff_replay_mismatch"
    NOT_LOADED = "not_loaded"
    DEPTH_LIMIT = "depth_limit"
    INSUFFICIENT_HORIZON = "insufficient_horizon"
    WRIST_FORCE_LIMIT = "wrist_force_limit"
    NORMAL_LOAD_LIMIT = "normal_load_limit"
    LATERAL_ERROR_LIMIT = "lateral_error_limit"
    TRACKING_ERROR_LIMIT = "tracking_error_limit"
    UNINTENDED_CONTACT = "unintended_contact"
    NONCONTIGUOUS_BOUNDARY = "noncontiguous_boundary"


@dataclass(frozen=True)
class GuardDecision:
    physics_step: int | None
    reasons: tuple[DiagnosticReason, ...]

    @property
    def allowed(self) -> bool:
        return not self.reasons


def monitor_boundary(
    measurement: PhysicalMeasurement | None,
) -> GuardDecision:
    """Evaluate stricter diagnostic limits at one physics boundary.

    The depth threshold and minimum remaining horizon are admission
    restrictions, not continuation restrictions. Recovery must be
    allowed to reach the original 45 mm insertion objective.
    """

    if measurement is None:
        return GuardDecision(
            physics_step=None,
            reasons=(DiagnosticReason.INVALID_STATE,),
        )

    reasons: list[DiagnosticReason] = []

    if measurement.wrist_force_n >= MAXIMUM_WRIST_FORCE_N:
        reasons.append(DiagnosticReason.WRIST_FORCE_LIMIT)

    if measurement.peg_normal_load_n >= MAXIMUM_NORMAL_LOAD_N:
        reasons.append(DiagnosticReason.NORMAL_LOAD_LIMIT)

    if measurement.lateral_error_m >= MAXIMUM_LATERAL_ERROR_M:
        reasons.append(DiagnosticReason.LATERAL_ERROR_LIMIT)

    if measurement.tracking_error_rad > MAXIMUM_TRACKING_ERROR_RAD:
        reasons.append(DiagnosticReason.TRACKING_ERROR_LIMIT)

    if measurement.unintended_loaded_contact:
        reasons.append(DiagnosticReason.UNINTENDED_CONTACT)

    return GuardDecision(
        physics_step=measurement.physics_step,
        reasons=tuple(reasons),
    )


def assess_admission(
    measurement: PhysicalMeasurement | None,
    *,
    policy_queryable: bool,
    state_is_candidate: bool,
    production_screen_status: str,
    screening_reasons: Sequence[str],
    exact_handoff_reproduced: bool,
) -> GuardDecision:
    """Evaluate admission without modifying the production screen."""

    monitored = monitor_boundary(measurement)

    reasons = list(monitored.reasons)

    if not policy_queryable:
        reasons.append(DiagnosticReason.NOT_POLICY_QUERYABLE)

    if not state_is_candidate:
        reasons.append(DiagnosticReason.NOT_CANDIDATE_STATE)

    if production_screen_status != "unsupported":
        reasons.append(DiagnosticReason.SCREEN_NOT_UNSUPPORTED)

    if not screening_reasons or not set(screening_reasons).issubset(ALLOWED_SCREENING_REASONS):
        reasons.append(DiagnosticReason.UNSUPPORTED_REASON_NOT_ALLOWED)

    if not exact_handoff_reproduced:
        reasons.append(DiagnosticReason.HANDOFF_REPLAY_MISMATCH)

    if measurement is not None:
        if not measurement.loaded_peg_contact:
            reasons.append(DiagnosticReason.NOT_LOADED)

        if measurement.depth_m >= MAXIMUM_DEPTH_M:
            reasons.append(DiagnosticReason.DEPTH_LIMIT)

        remaining = EPISODE_HORIZON_STEPS - measurement.physics_step

        if remaining < MINIMUM_REMAINING_STEPS:
            reasons.append(DiagnosticReason.INSUFFICIENT_HORIZON)

    return GuardDecision(
        physics_step=monitored.physics_step,
        reasons=tuple(reasons),
    )


@dataclass
class DiagnosticGuard:
    """Latched per-boundary interruption guard.

    Once a violation is observed, another physics advance is forbidden.
    The executor must call require_can_advance before every advance.
    """

    last_step: int
    stopped: GuardDecision | None = None
    checked_boundaries: int = 0

    @classmethod
    def from_admission(
        cls,
        admission: GuardDecision,
    ) -> DiagnosticGuard:
        if not admission.allowed or admission.physics_step is None:
            raise ValueError("Diagnostic admission did not pass")

        if not 0 <= admission.physics_step <= EPISODE_HORIZON_STEPS:
            raise ValueError("Invalid diagnostic admission step")

        return cls(last_step=admission.physics_step)

    @property
    def can_advance(self) -> bool:
        return self.stopped is None and self.last_step < EPISODE_HORIZON_STEPS

    def require_can_advance(self) -> None:
        if not self.can_advance:
            raise RuntimeError("Diagnostic physics advance forbidden")

    def observe(
        self,
        measurement: PhysicalMeasurement | None,
    ) -> GuardDecision:
        self.require_can_advance()

        decision = monitor_boundary(measurement)

        self.checked_boundaries += 1

        if decision.physics_step is not None and decision.physics_step != self.last_step + 1:
            decision = GuardDecision(
                physics_step=decision.physics_step,
                reasons=(
                    *decision.reasons,
                    DiagnosticReason.NONCONTIGUOUS_BOUNDARY,
                ),
            )

        if decision.physics_step == self.last_step + 1:
            self.last_step += 1

        if not decision.allowed:
            self.stopped = decision

        return decision

    def permits_success(
        self,
        *,
        production_strict_success: bool,
    ) -> bool:
        """A diagnostic violation always overrides production success."""

        return production_strict_success and self.stopped is None and self.checked_boundaries > 0
