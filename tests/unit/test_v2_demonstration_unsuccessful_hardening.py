"""Adversarial semantic checks for unexecuted expert queries."""

from copy import deepcopy
from typing import Any

import pytest

from robustlearn import v2_demonstration_validation as validation
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)
from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
)
from robustlearn.v2_expert import expert_label_contract_sha256

CONTEXT_SHA256 = "a" * 64
REASON = "synthetic_abstention"


def make_case(
    outcome: str,
) -> dict[str, Any]:
    eligible = outcome != "screening_excluded"

    candidate_count = 1 if outcome == "subsequent_expert_abstention" else 0

    reasons = [] if eligible else ["synthetic_screening_exclusion"]

    physics_step = candidate_count * 80

    observation = {
        "physics_step": physics_step,
        "values": [0.0] * 33,
    }

    boundary = {
        "decision": {},
        "telemetry": {
            "physics_step": physics_step,
        },
        "observation": observation,
    }

    label = {
        "version": "v2_screened_expert_candidate_3",
        "status": "abstain",
        "observation": deepcopy(observation),
        "absolute_target_rad": None,
        "represented_action_rad": None,
        "contract_sha256": (expert_label_contract_sha256()),
        "actuator_context_sha256": CONTEXT_SHA256,
        "action_mode": "residual",
        "action_sha256": action_contract_sha256(V2ActionMode.RESIDUAL),
        "policy_interval_ms": 160,
        "screening_eligible": eligible,
        "screening_reasons": reasons,
        "expert_phase": "insert",
        "reason": REASON,
    }

    query = {
        "query_index": candidate_count,
        "physics_step": physics_step,
        "boundary": deepcopy(boundary),
        "label": label,
        "nonmutating": True,
        "has_candidate": False,
        "expert_accepted_for_training": False,
        "accepted_for_training": False,
    }

    stored = {
        "physics_step": physics_step,
        "absolute_target_rad": None,
        "phase": "insert",
        "reason": REASON,
        "nonmutating": True,
        "has_candidate": False,
        "screening_eligible": eligible,
        "screening_reasons": deepcopy(reasons),
        "accepted_for_training": False,
    }

    return {
        "query": query,
        "stored": stored,
        "boundary": boundary,
        "expected_index": candidate_count,
        "context_sha256": CONTEXT_SHA256,
        "outcome": outcome,
        "candidate_count": candidate_count,
        "final_reason": REASON,
    }


@pytest.fixture
def queryable_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolate query semantics from physical decision reconstruction."""

    monkeypatch.setattr(
        validation,
        "policy_queryable",
        lambda decision: True,
    )


@pytest.mark.parametrize(
    "outcome",
    (
        "screening_excluded",
        "initial_expert_abstention",
        "subsequent_expert_abstention",
    ),
)
def test_valid_unexecuted_query(
    queryable_boundary: None,
    outcome: str,
) -> None:
    validation.verify_unexecuted_query(**make_case(outcome))


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (
            "candidate_status",
            "Invalid unexecuted expert label status",
        ),
        (
            "unknown_status",
            "Invalid unexecuted expert label status",
        ),
        (
            "missing_status",
            "Invalid unexecuted expert label status",
        ),
        (
            "absolute_target",
            "Unexecuted query contains an action target",
        ),
        (
            "residual_target",
            "Unexecuted query contains an action target",
        ),
        (
            "false_screening",
            "Initial abstention classification mismatch",
        ),
        (
            "invalid_screening_type",
            "Invalid screening decision",
        ),
        (
            "candidate_count",
            "Initial abstention classification mismatch",
        ),
        (
            "nonmutation",
            "Invalid unexecuted query status",
        ),
        (
            "training_acceptance",
            "Invalid unexecuted query status",
        ),
        (
            "expert_training_acceptance",
            "Invalid unexecuted query status",
        ),
        (
            "candidate_flag",
            "Invalid unexecuted query status",
        ),
        (
            "final_reason",
            "Unexecuted query reason mismatch",
        ),
        (
            "registry_reason",
            "Unexecuted query registry mismatch",
        ),
        (
            "registry_candidate",
            "Unexecuted query registry mismatch",
        ),
        (
            "query_index",
            "Unexecuted query boundary mismatch",
        ),
        (
            "query_step",
            "Unexecuted query boundary mismatch",
        ),
        (
            "context_digest",
            "Unexecuted query contract mismatch",
        ),
        (
            "action_digest",
            "Unexecuted query contract mismatch",
        ),
        (
            "policy_interval",
            "Unexecuted query contract mismatch",
        ),
    ),
)
def test_corrupted_unexecuted_query_rejected(
    queryable_boundary: None,
    mutation: str,
    message: str,
) -> None:
    case = make_case("initial_expert_abstention")

    query = case["query"]
    label = query["label"]
    stored = case["stored"]

    if mutation == "candidate_status":
        label["status"] = "candidate"

    elif mutation == "unknown_status":
        label["status"] = "unknown"

    elif mutation == "missing_status":
        del label["status"]

    elif mutation == "absolute_target":
        label["absolute_target_rad"] = [0.0] * 7

    elif mutation == "residual_target":
        label["represented_action_rad"] = [0.0] * 7

    elif mutation == "false_screening":
        label["screening_eligible"] = False
        stored["screening_eligible"] = False

    elif mutation == "invalid_screening_type":
        label["screening_eligible"] = 1

    elif mutation == "candidate_count":
        case["candidate_count"] = 1

    elif mutation == "nonmutation":
        query["nonmutating"] = False

    elif mutation == "training_acceptance":
        query["accepted_for_training"] = True

    elif mutation == "expert_training_acceptance":
        query["expert_accepted_for_training"] = True

    elif mutation == "candidate_flag":
        query["has_candidate"] = True

    elif mutation == "final_reason":
        case["final_reason"] = "corrupted_reason"

    elif mutation == "registry_reason":
        stored["reason"] = "corrupted_reason"

    elif mutation == "registry_candidate":
        stored["has_candidate"] = True

    elif mutation == "query_index":
        query["query_index"] = 1

    elif mutation == "query_step":
        query["physics_step"] = 80

    elif mutation == "context_digest":
        label["actuator_context_sha256"] = "0" * 64

    elif mutation == "action_digest":
        label["action_sha256"] = "0" * 64

    elif mutation == "policy_interval":
        label["policy_interval_ms"] = 80

    else:
        pytest.fail(f"Unknown mutation: {mutation}")

    with pytest.raises(
        EvidenceIntegrityError,
        match=message,
    ):
        validation.verify_unexecuted_query(**case)


def test_nonqueryable_boundary_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        validation,
        "policy_queryable",
        lambda decision: False,
    )

    case = make_case("initial_expert_abstention")

    with pytest.raises(
        EvidenceIntegrityError,
        match="Unexecuted query is not policy queryable",
    ):
        validation.verify_unexecuted_query(**case)
