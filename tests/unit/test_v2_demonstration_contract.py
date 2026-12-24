"""Regression tests for the separate V2 demonstration contract."""

from dataclasses import FrozenInstanceError, replace
from typing import Any

import numpy as np
import pytest

from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
)
from robustlearn.v2_demonstration_contract import (
    DEMONSTRATION_DATASET_VERSION,
    DEMONSTRATION_SCHEMA_VERSION,
    V2DemonstrationCandidate,
    canonical_sha256,
    demonstration_contract,
    demonstration_contract_sha256,
    require_sha256,
)
from robustlearn.v2_observation import observation_contract_sha256


@pytest.fixture
def candidate() -> V2DemonstrationCandidate:
    return V2DemonstrationCandidate(
        episode_id="v2-demo-000001",
        interval_index=0,
        decision_physics_step=80,
        decision_time_s=0.16,
        boundary_sha256="a" * 64,
        actuator_context_sha256="b" * 64,
        contract_sha256=demonstration_contract_sha256(),
        observation=(0.25,) * 33,
        residual_action_rad=(0.25,) * 7,
        requested_absolute_target_rad=(0.5,) * 7,
        expert_phase="insert",
        screening_eligible=True,
        screening_reasons=(),
    )


def test_contract_identity() -> None:
    contract = demonstration_contract()

    assert contract["schema_version"] == DEMONSTRATION_SCHEMA_VERSION
    assert contract["dataset_version"] == DEMONSTRATION_DATASET_VERSION

    assert contract["historical_v1_compatible_schema"] is False
    assert contract["independent_dataset_acceptance_required"] is True

    assert contract["candidate_semantics"] == "structural_candidate_only"


def test_finalized_contract_bindings() -> None:
    contract = demonstration_contract()
    bindings = contract["contracts"]

    assert isinstance(bindings, dict)
    assert bindings["observation_sha256"] == observation_contract_sha256()

    assert bindings["action_sha256"] == action_contract_sha256(V2ActionMode.RESIDUAL)

    task = contract["task"]
    assert isinstance(task, dict)
    assert task["target_depth_m"] == 0.045
    assert task["maximum_depth_m"] == 0.050

    sampling = contract["sampling"]
    assert isinstance(sampling, dict)

    assert sampling["physics_steps_per_policy_update"] == 80
    assert sampling["policy_interval_s"] == pytest.approx(0.16)
    assert sampling["terminal_hold_labels"] is False
    assert sampling["generator_command_labels"] is False
    assert sampling["physics_transition_duplication"] is False


def test_contract_fingerprint_deterministic() -> None:
    first = demonstration_contract_sha256()
    second = demonstration_contract_sha256()

    assert first == second
    assert len(first) == 64


def test_hash_key_order_independence() -> None:
    assert canonical_sha256({"a": 1, "b": 2}) == canonical_sha256({"b": 2, "a": 1})


@pytest.mark.parametrize(
    "value",
    ["", "a" * 63, "A" * 64, "z" * 64, None],
)
def test_invalid_sha256(value: object) -> None:
    with pytest.raises(ValueError):
        require_sha256(value, "test")


def test_nonfinite_json_rejected() -> None:
    with pytest.raises(ValueError):
        canonical_sha256({"invalid": float("nan")})


def test_valid_candidate(candidate: V2DemonstrationCandidate) -> None:
    assert len(candidate.observation) == 33
    assert len(candidate.residual_action_rad) == 7
    assert len(candidate.sha256()) == 64

    payload = candidate.to_dict()

    assert "accepted_for_training" not in payload


def test_candidate_immutable(candidate: V2DemonstrationCandidate) -> None:
    with pytest.raises(FrozenInstanceError):
        attribute = "episode_id"
        setattr(candidate, attribute, "changed")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("episode_id", "../unsafe"),
        ("episode_id", ""),
        ("interval_index", -1),
        ("interval_index", True),
        ("decision_physics_step", -1),
        ("decision_physics_step", 12000),
        ("decision_time_s", 0.15),
        ("decision_time_s", float("nan")),
        ("boundary_sha256", "invalid"),
        ("actuator_context_sha256", "invalid"),
        ("contract_sha256", "c" * 64),
        ("observation", (0.25,) * 23),
        ("observation", (float("nan"),) * 33),
        ("residual_action_rad", (0.25,) * 6),
        ("residual_action_rad", (float("inf"),) * 7),
        ("requested_absolute_target_rad", (0.6,) * 7),
        ("screening_eligible", False),
        ("expert_phase", ""),
        ("screening_reasons", ("",)),
    ],
)
def test_invalid_candidates(
    candidate: V2DemonstrationCandidate,
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        invalid_fields: dict[str, Any] = {field: value}
        replace(candidate, **invalid_fields)


def test_noncanonical_observation_rejected(
    candidate: V2DemonstrationCandidate,
) -> None:
    with pytest.raises(ValueError, match="canonical float32"):
        replace(
            candidate,
            observation=(0.1,) * 33,
        )


def test_canonical_float32_observation(
    candidate: V2DemonstrationCandidate,
) -> None:
    measured = float(np.float32(0.1))

    valid = replace(
        candidate,
        observation=(measured,) * 33,
        residual_action_rad=(0.5 - measured,) * 7,
    )

    assert valid.observation[0] == measured


def test_candidate_hash_binds_identity(
    candidate: V2DemonstrationCandidate,
) -> None:
    modified = replace(candidate, interval_index=1)

    assert candidate.sha256() != modified.sha256()
