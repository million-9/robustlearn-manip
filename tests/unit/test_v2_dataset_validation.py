import copy
import json
from pathlib import Path
from typing import Any

import pytest

from robustlearn.v2_dataset_validation import (
    V2DatasetValidationError,
    read_json,
    validate_episode_payload,
    validate_inventory,
    validate_release_candidate,
)
from robustlearn.v2_demonstration_contract import (
    canonical_sha256,
    demonstration_contract_sha256,
)
from robustlearn.v2_demonstration_dataset import (
    parse_candidate,
    write_json,
)


def make_episode() -> tuple[
    dict[str, Any],
    dict[str, Any],
]:
    scenario_id = "v2-production-unit_fixture-000"
    contract = demonstration_contract_sha256()

    candidate = {
        "episode_id": scenario_id,
        "interval_index": 0,
        "decision_physics_step": 0,
        "decision_time_s": 0.0,
        "boundary_sha256": "a" * 64,
        "actuator_context_sha256": "b" * 64,
        "contract_sha256": contract,
        "observation": [0.0] * 33,
        "residual_action_rad": [0.001] * 7,
        "requested_absolute_target_rad": [0.001] * 7,
        "expert_phase": "align",
        "screening_eligible": True,
        "screening_reasons": [],
    }

    record = {
        "accepted_for_training": False,
        "candidate": candidate,
        "candidate_index": 0,
        "candidate_sha256": canonical_sha256(candidate),
        "demonstration_contract_sha256": contract,
        "evidence_schema_version": "synthetic_test_fixture",
        "interval_index": 0,
        "plan_sha256": "c" * 64,
        "query_index": 0,
        "scenario_id": scenario_id,
    }

    row = {
        "scenario_id": scenario_id,
        "domain": "near_nominal_translation",
        "condition": "near_nominal_translation",
        "environment_seed": 12345,
        "physical_offsets": [0.0001, 0.0, 0.0],
        "source_manifest_sha256": "d" * 64,
        "candidate_count": 1,
    }

    episode = {
        **row,
        "export_schema_version": "v2_dataset_export_1",
        "dataset_version": "v2.0",
        "source_candidate_schema": "v2_demonstration_schema_1",
        "demonstration_contract_sha256": contract,
        "plan_sha256": "c" * 64,
        "source_final_sha256": "e" * 64,
        "split": "train",
        "expert_phase_counts": {"align": 1},
        "source_outcome": "strict_success",
        "candidate_payloads": [record],
        "dataset_accepted": False,
    }

    return episode, row


def test_candidate_roundtrip() -> None:
    episode, _ = make_episode()

    record = episode["candidate_payloads"][0]

    candidate = parse_candidate(record["candidate"])

    assert candidate.sha256() == record["candidate_sha256"]
    assert len(candidate.observation) == 33
    assert len(candidate.residual_action_rad) == 7


def test_independent_episode_positive_control() -> None:
    episode, row = make_episode()

    identities, phases = validate_episode_payload(
        episode,
        row,
        "train",
        "c" * 64,
    )

    assert len(identities) == 1
    assert phases == {"align": 1}


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_split",
        "wrong_episode",
        "wrong_plan",
        "wrong_candidate_index",
        "wrong_interval",
        "wrong_query",
        "source_accepted",
        "dataset_accepted",
        "wrong_candidate_digest",
        "wrong_observation_dimension",
        "wrong_residual_roundtrip",
        "screening_ineligible",
        "unsupported_phase",
        "wrong_phase_statistics",
        "missing_envelope_field",
        "wrong_schema",
    ],
)
def test_corrupt_episode_rejected(mutation: str) -> None:
    episode, row = make_episode()

    record = episode["candidate_payloads"][0]
    candidate = record["candidate"]

    if mutation == "wrong_split":
        episode["split"] = "test"

    elif mutation == "wrong_episode":
        episode["scenario_id"] = "unexpected"

    elif mutation == "wrong_plan":
        record["plan_sha256"] = "f" * 64

    elif mutation == "wrong_candidate_index":
        record["candidate_index"] = 1

    elif mutation == "wrong_interval":
        record["interval_index"] = 5

    elif mutation == "wrong_query":
        record["query_index"] = -1

    elif mutation == "source_accepted":
        record["accepted_for_training"] = True

    elif mutation == "dataset_accepted":
        episode["dataset_accepted"] = True

    elif mutation == "wrong_candidate_digest":
        record["candidate_sha256"] = "f" * 64

    elif mutation == "wrong_observation_dimension":
        candidate["observation"].pop()
        record["candidate_sha256"] = canonical_sha256(candidate)

    elif mutation == "wrong_residual_roundtrip":
        candidate["residual_action_rad"][0] += 0.01
        record["candidate_sha256"] = canonical_sha256(candidate)

    elif mutation == "screening_ineligible":
        candidate["screening_eligible"] = False
        record["candidate_sha256"] = canonical_sha256(candidate)

    elif mutation == "unsupported_phase":
        candidate["expert_phase"] = "unexpected"
        record["candidate_sha256"] = canonical_sha256(candidate)

    elif mutation == "wrong_phase_statistics":
        episode["expert_phase_counts"] = {"insert": 1}

    elif mutation == "missing_envelope_field":
        del record["query_index"]

    elif mutation == "wrong_schema":
        episode["dataset_version"] = "v0.1"

    else:
        raise AssertionError(mutation)

    with pytest.raises(ValueError):
        validate_episode_payload(
            episode,
            row,
            "train",
            "c" * 64,
        )


def test_duplicate_candidate_rejected() -> None:
    episode, row = make_episode()

    duplicate = copy.deepcopy(episode["candidate_payloads"][0])

    duplicate["candidate_index"] = 1

    episode["candidate_payloads"].append(duplicate)
    episode["candidate_count"] = 2
    row["candidate_count"] = 2

    with pytest.raises(
        V2DatasetValidationError,
        match="Duplicate candidate",
    ):
        validate_episode_payload(
            episode,
            row,
            "train",
            "c" * 64,
        )


def test_exclusive_export_write(tmp_path: Path) -> None:
    destination = tmp_path / "example.json"

    write_json(destination, {"value": 1})

    original = destination.read_bytes()

    with pytest.raises(FileExistsError):
        write_json(destination, {"value": 2})

    assert destination.read_bytes() == original


def test_duplicate_json_key_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"

    path.write_text('{"value":1,"value":2}')

    with pytest.raises(
        V2DatasetValidationError,
        match="Duplicate JSON key",
    ):
        read_json(path)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_rejected(
    tmp_path: Path,
    value: str,
) -> None:
    path = tmp_path / "nonfinite.json"

    path.write_text('{"value":' + value + "}")

    with pytest.raises(
        V2DatasetValidationError,
        match="Nonfinite JSON",
    ):
        read_json(path)


def test_inventory_positive_control(tmp_path: Path) -> None:
    (tmp_path / "episodes").mkdir()

    (tmp_path / "episodes" / "episode.json").write_text("{}")

    validate_inventory(
        tmp_path,
        {"episodes/episode.json"},
    )


def test_additional_file_rejected(tmp_path: Path) -> None:
    (tmp_path / "episodes").mkdir()
    (tmp_path / "unexpected.json").write_text("{}")

    with pytest.raises(
        V2DatasetValidationError,
        match="file inventory",
    ):
        validate_inventory(tmp_path, set())


def test_additional_directory_rejected(
    tmp_path: Path,
) -> None:
    (tmp_path / "episodes").mkdir()
    (tmp_path / "unexpected").mkdir()

    with pytest.raises(
        V2DatasetValidationError,
        match="directory inventory",
    ):
        validate_inventory(tmp_path, set())


def test_symlink_rejected(tmp_path: Path) -> None:
    (tmp_path / "episodes").mkdir()

    original = tmp_path / "original.json"
    original.write_text("{}")

    (tmp_path / "episodes" / "link.json").symlink_to(original)

    with pytest.raises(
        V2DatasetValidationError,
        match="symlink",
    ):
        validate_inventory(
            tmp_path,
            {"original.json", "episodes/link.json"},
        )


def test_wrong_external_fingerprint_rejected(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "dataset_manifest.json"

    manifest.write_text(json.dumps({"dataset_sha256": "a" * 64}))

    with pytest.raises(
        V2DatasetValidationError,
        match="External dataset fingerprint",
    ):
        validate_release_candidate(
            tmp_path,
            expected_dataset_sha256="b" * 64,
            expected_split_sha256="c" * 64,
        )
