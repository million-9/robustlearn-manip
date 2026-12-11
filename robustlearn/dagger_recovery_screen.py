"""Provisional eligibility screening for DAgger recovery supervision."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from robustlearn.bc_representation import BCRepresentationConfig
from robustlearn.dagger_labels import build_expert_label
from robustlearn.dagger_recovery_expert import (
    RecoveryInsertionExpert,
    RecoveryPhase,
    RecoveryProposal,
)
from robustlearn.dagger_recovery_state import (
    RecoveryLimits,
    RecoveryState,
    RecoveryStateKind,
    classify_recovery_state,
)


class RecoveryScreenStatus(StrEnum):
    """Eligibility status, not a physical recovery guarantee."""

    ELIGIBLE = "eligible"
    UNSUPPORTED = "unsupported"
    INELIGIBLE_STATE = "ineligible_state"


@dataclass(frozen=True)
class RecoveryScreenConfig:
    """Retrospectively selected simulation development thresholds."""

    maximum_loaded_depth_m: float = 0.015
    maximum_loaded_lateral_error_m: float = 0.0015
    maximum_peg_normal_load_n: float = 25.0
    loaded_contact_threshold_n: float = 0.01

    def __post_init__(self) -> None:
        for value in (
            self.maximum_loaded_depth_m,
            self.maximum_loaded_lateral_error_m,
            self.maximum_peg_normal_load_n,
            self.loaded_contact_threshold_n,
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    "Recovery screening limits must be finite and positive"
                )


@dataclass(frozen=True)
class RecoveryScreenResult:
    status: RecoveryScreenStatus
    state_kind: RecoveryStateKind
    reasons: tuple[str, ...]
    loaded_peg_contact: bool | None
    peg_normal_load_n: float | None

    @property
    def eligible(self) -> bool:
        return self.status is RecoveryScreenStatus.ELIGIBLE


def screen_recovery_state(
    state: RecoveryState,
    *,
    limits: RecoveryLimits,
    config: RecoveryScreenConfig,
) -> RecoveryScreenResult:
    """Screen a state without advancing physics or declaring recoverability."""

    if (
        config.loaded_contact_threshold_n
        != limits.loaded_contact_threshold_n
    ):
        raise ValueError(
            "Screening and monitoring contact thresholds disagree"
        )

    kind = classify_recovery_state(state, limits)

    if kind is not RecoveryStateKind.CANDIDATE:
        return RecoveryScreenResult(
            status=RecoveryScreenStatus.INELIGIBLE_STATE,
            state_kind=kind,
            reasons=(kind.value,),
            loaded_peg_contact=None,
            peg_normal_load_n=None,
        )

    peg_contacts = tuple(
        contact
        for contact in state.contacts
        if contact.peg_fixture_contact
    )

    normal_load = float(
        sum(
            contact.normal_force_n
            for contact in peg_contacts
        )
    )

    if not math.isfinite(normal_load):
        return RecoveryScreenResult(
            status=RecoveryScreenStatus.INELIGIBLE_STATE,
            state_kind=RecoveryStateKind.INVALID_STATE,
            reasons=("nonfinite_summed_peg_normal_load",),
            loaded_peg_contact=None,
            peg_normal_load_n=None,
        )

    loaded = any(
        contact.force_magnitude_n
        >= config.loaded_contact_threshold_n
        for contact in peg_contacts
    )

    reasons: list[str] = []

    if loaded:
        if (
            state.insertion_depth_m
            > config.maximum_loaded_depth_m
        ):
            reasons.append("unsupported_loaded_depth")

        if (
            state.lateral_error_m
            >= config.maximum_loaded_lateral_error_m
        ):
            reasons.append("unsupported_loaded_lateral_error")

    if normal_load >= config.maximum_peg_normal_load_n:
        reasons.append("unsupported_peg_normal_load")

    return RecoveryScreenResult(
        status=(
            RecoveryScreenStatus.UNSUPPORTED
            if reasons
            else RecoveryScreenStatus.ELIGIBLE
        ),
        state_kind=kind,
        reasons=tuple(reasons),
        loaded_peg_contact=loaded,
        peg_normal_load_n=normal_load,
    )


@dataclass(frozen=True)
class ScreenedRecoveryProposal:
    screening: RecoveryScreenResult
    proposal: RecoveryProposal


class ScreenedRecoveryExpert:
    """Screen candidate states before querying the diagnostic expert."""

    def __init__(
        self,
        *,
        expert: RecoveryInsertionExpert | None = None,
        config: RecoveryScreenConfig | None = None,
    ) -> None:
        self.expert = (
            RecoveryInsertionExpert()
            if expert is None
            else expert
        )

        self.config = (
            RecoveryScreenConfig()
            if config is None
            else config
        )

        limits = self.expert.profile.recovery_limits()

        if (
            self.config.loaded_contact_threshold_n
            != limits.loaded_contact_threshold_n
        ):
            raise ValueError(
                "Screening and expert monitoring thresholds disagree"
            )

    def query(
        self,
        state: RecoveryState,
        representation: BCRepresentationConfig,
    ) -> ScreenedRecoveryProposal:
        """Return a screened candidate or an explicit action-free abstention."""

        profile = self.expert.profile

        limits = profile.recovery_limits()

        screening = screen_recovery_state(
            state,
            limits=limits,
            config=self.config,
        )

        if screening.eligible:
            proposal = self.expert.query(
                state,
                representation,
            )
        else:
            label = build_expert_label(
                state,
                limits=limits,
                representation=representation,
                policy_interval_ms=profile.timing.policy_interval_ms,
                absolute_target_rad=None,
                phase=RecoveryPhase.ABSTAIN.value,
                abstention_reason="+".join(screening.reasons),
            )

            proposal = RecoveryProposal(
                phase=RecoveryPhase.ABSTAIN,
                label=label,
            )

        return ScreenedRecoveryProposal(
            screening=screening,
            proposal=proposal,
        )
