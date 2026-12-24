"""Regression tests for clean collection outcome classification."""

from __future__ import annotations

from typing import Any

import pytest

from robustlearn.prospective_recovery import PhysicalMeasurement
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)
from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
)
from robustlearn.v2_demonstration_validation import (
    CLEAN_COLLECTION_OUTCOMES,
    policy_queryable,
    unloaded_handoff_eligible,
    verify_clean_classification,
    verify_unexecuted_query,
)
from robustlearn.v2_expert import expert_label_contract_sha256


@pytest.fixture
def measurement() -> PhysicalMeasurement:
    return PhysicalMeasurement(
        physics_step=80,
        depth_m=-0.004,
        lateral_error_m=0.0,
        orientation_error_rad=0.0,
        linear_speed_m_s=0.0,
        angular_speed_rad_s=0.0,
        tracking_error_rad=0.0,
        wrist_force_n=0.0,
        peg_normal_load_n=0.0,
        unintended_normal_load_n=0.0,
        loaded_peg_contact=False,
        unintended_loaded_contact=False,
    )


@pytest.fixture
def decision() -> dict[str, Any]:
    return {
        "physics_step": 80,
        "phase": "approach",
        "terminated": False,
        "truncated": False,
        "reason": None,
        "arrival_step": None,
        "qualified_arrival": False,
        "velocity_qualified": True,
        "dwell_elapsed_steps": 0,
        "hold_elapsed_steps": 0,
    }


@pytest.mark.parametrize(
    "outcome",
    [
        "execution_error",
        "integrity_failure",
        "interrupted",
        "unknown",
    ],
)
def test_infrastructure_outcomes_excluded(
    outcome: str,
) -> None:
    assert outcome not in CLEAN_COLLECTION_OUTCOMES


def test_queryable_boundary(
    decision: dict[str, Any],
) -> None:
    assert policy_queryable(decision)

    decision["terminated"] = True

    assert not policy_queryable(decision)


def test_supported_unloaded_handoff(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    assert unloaded_handoff_eligible(
        measurement,
        decision,
    )

    decision["phase"] = "settling"

    assert not unloaded_handoff_eligible(
        measurement,
        decision,
    )


def record_for(
    outcome: str,
    decision: dict[str, Any],
    *,
    reason: str,
    handoff: bool,
) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "reason": reason,
        "scenario": {
            "handoff_regime": "unloaded_approach",
        },
        "handoff": {} if handoff else None,
        "recovery_outcome": outcome if handoff else None,
        "generation_outcome": None if handoff else outcome,
        "screening_eligible": True if handoff else None,
        "incorrect_success_classification": False,
        "terminated": decision["terminated"],
        "truncated": decision["truncated"],
        "termination_reason": decision["reason"],
        "reconstructed_dwell_steps": 0,
    }


def test_clean_timeout(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    decision.update(
        phase="finished",
        truncated=True,
        reason="episode_horizon",
    )

    record = record_for(
        "timeout",
        decision,
        reason="episode_horizon",
        handoff=True,
    )

    verify_clean_classification(
        record,
        decision,
        measurement,
        recovery_steps=80,
        hold_checks=0,
    )


def test_clean_physical_failure(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    decision.update(
        phase="finished",
        terminated=True,
        reason="force_limit",
    )

    record = record_for(
        "physical_termination_failure",
        decision,
        reason="force_limit",
        handoff=True,
    )

    verify_clean_classification(
        record,
        decision,
        measurement,
        recovery_steps=80,
        hold_checks=0,
    )


def test_timeout_not_misclassified_as_success(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    decision.update(
        phase="finished",
        truncated=True,
        reason="episode_horizon",
    )

    record = record_for(
        "strict_success",
        decision,
        reason="strict_v2_settled_success",
        handoff=True,
    )

    with pytest.raises(EvidenceIntegrityError):
        verify_clean_classification(
            record,
            decision,
            measurement,
            recovery_steps=80,
            hold_checks=0,
        )


def test_no_handoff_after_terminal_failure(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    decision.update(
        phase="finished",
        terminated=True,
        reason="force_limit",
    )

    record = record_for(
        "no_handoff",
        decision,
        reason="force_limit",
        handoff=False,
    )

    verify_clean_classification(
        record,
        decision,
        measurement,
        recovery_steps=0,
        hold_checks=0,
    )


def test_no_handoff_cannot_stop_arbitrarily(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    record = record_for(
        "no_handoff",
        decision,
        reason="policy_query_boundary_unavailable",
        handoff=False,
    )

    with pytest.raises(
        EvidenceIntegrityError,
        match="active policy boundary",
    ):
        verify_clean_classification(
            record,
            decision,
            measurement,
            recovery_steps=0,
            hold_checks=0,
        )


def test_generator_rejection(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    record = record_for(
        "generator_command_rejected",
        decision,
        reason="synthetic_rejected_command",
        handoff=False,
    )

    verify_clean_classification(
        record,
        decision,
        measurement,
        recovery_steps=0,
        hold_checks=0,
    )


def test_execution_error_rejected(
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
) -> None:
    record = record_for(
        "execution_error",
        decision,
        reason="synthetic_execution_error",
        handoff=True,
    )

    with pytest.raises(
        EvidenceIntegrityError,
        match="Outcome not eligible",
    ):
        verify_clean_classification(
            record,
            decision,
            measurement,
            recovery_steps=80,
            hold_checks=0,
        )


def make_abstention(
    decision: dict[str, Any],
    *,
    index: int,
    eligible: bool,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    observation = {
        "values": [0.0] * 33,
    }

    boundary = {
        "decision": decision,
        "telemetry": {
            "physics_step": decision["physics_step"],
        },
        "observation": observation,
    }

    label: dict[str, Any] = {
        "version": "v2_screened_expert_candidate_3",
        "status": "abstain",
        "observation": observation,
        "absolute_target_rad": None,
        "represented_action_rad": None,
        "contract_sha256": expert_label_contract_sha256(),
        "actuator_context_sha256": "a" * 64,
        "action_mode": "residual",
        "action_sha256": action_contract_sha256(V2ActionMode.RESIDUAL),
        "policy_interval_ms": 160,
        "screening_eligible": eligible,
        "screening_reasons": [],
        "expert_phase": "approach",
        "reason": "synthetic_abstention",
    }

    query = {
        "query_index": index,
        "physics_step": decision["physics_step"],
        "boundary": boundary,
        "label": label,
        "nonmutating": True,
        "has_candidate": False,
        "expert_accepted_for_training": False,
        "accepted_for_training": False,
    }

    stored = {
        "physics_step": decision["physics_step"],
        "absolute_target_rad": None,
        "phase": "approach",
        "reason": label["reason"],
        "nonmutating": True,
        "has_candidate": False,
        "screening_eligible": eligible,
        "accepted_for_training": False,
        "screening_reasons": [],
    }

    return query, stored, boundary


@pytest.mark.parametrize(
    ("outcome", "index", "eligible"),
    [
        ("screening_excluded", 0, False),
        ("initial_expert_abstention", 0, True),
        ("subsequent_expert_abstention", 4, True),
        ("subsequent_expert_abstention", 4, False),
    ],
)
def test_valid_unexecuted_query(
    decision: dict[str, Any],
    outcome: str,
    index: int,
    eligible: bool,
) -> None:
    query, stored, boundary = make_abstention(
        decision,
        index=index,
        eligible=eligible,
    )

    verify_unexecuted_query(
        query,
        stored,
        boundary,
        expected_index=index,
        context_sha256="a" * 64,
        outcome=outcome,
        candidate_count=index,
        final_reason="synthetic_abstention",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("has_candidate", True),
        ("nonmutating", False),
        ("accepted_for_training", True),
        ("expert_accepted_for_training", True),
    ],
)
def test_invalid_abstention_query(
    decision: dict[str, Any],
    field: str,
    value: bool,
) -> None:
    query, stored, boundary = make_abstention(
        decision,
        index=0,
        eligible=True,
    )

    query[field] = value

    with pytest.raises(
        EvidenceIntegrityError,
        match="Invalid unexecuted query status",
    ):
        verify_unexecuted_query(
            query,
            stored,
            boundary,
            expected_index=0,
            context_sha256="a" * 64,
            outcome="initial_expert_abstention",
            candidate_count=0,
            final_reason="synthetic_abstention",
        )


def test_abstention_cannot_contain_target(
    decision: dict[str, Any],
) -> None:
    query, stored, boundary = make_abstention(
        decision,
        index=0,
        eligible=True,
    )

    query["label"]["absolute_target_rad"] = [0.0] * 7

    with pytest.raises(
        EvidenceIntegrityError,
        match="contains an action target",
    ):
        verify_unexecuted_query(
            query,
            stored,
            boundary,
            expected_index=0,
            context_sha256="a" * 64,
            outcome="initial_expert_abstention",
            candidate_count=0,
            final_reason="synthetic_abstention",
        )


def test_screening_exclusion_not_initial_abstention(
    decision: dict[str, Any],
) -> None:
    query, stored, boundary = make_abstention(
        decision,
        index=0,
        eligible=False,
    )

    with pytest.raises(
        EvidenceIntegrityError,
        match="Initial abstention classification mismatch",
    ):
        verify_unexecuted_query(
            query,
            stored,
            boundary,
            expected_index=0,
            context_sha256="a" * 64,
            outcome="initial_expert_abstention",
            candidate_count=0,
            final_reason="synthetic_abstention",
        )
