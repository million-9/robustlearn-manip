"""Read-only independent verification of V2 demonstration evidence."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from robustlearn.prospective_recovery import PhysicalMeasurement
from robustlearn.prospective_recovery_evidence import (
    fingerprint,
    verify_actuator_boundary,
    verify_outcome,
    verify_transition_timing,
)
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
    count,
    require,
)
from robustlearn.prospective_recovery_physical_integrity import (
    IndependentTermination,
    compare_measurement,
    physical_array,
    reconstruct_measurement,
)
from robustlearn.prospective_recovery_protocol import array_digest
from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
)
from robustlearn.v2_demonstration_contract import (
    V2DemonstrationCandidate,
    demonstration_contract_sha256,
)
from robustlearn.v2_demonstration_schedule import verify_interval_schedule
from robustlearn.v2_expert import EXPERT_LABEL_VERSION, expert_label_contract_sha256
from robustlearn.v2_observation import observation_contract_sha256
from robustlearn.v2_telemetry import telemetry_contract_sha256
from robustlearn.v2_termination import DEFAULT_TERMINATION_CONFIG

CONFIG = DEFAULT_TERMINATION_CONFIG

CLEAN_COLLECTION_OUTCOMES = frozenset(
    {
        "strict_success",
        "no_handoff",
        "screening_excluded",
        "initial_expert_abstention",
        "subsequent_expert_abstention",
        "physical_termination_failure",
        "timeout",
        "generator_command_rejected",
    }
)

UNEXECUTED_QUERY_OUTCOMES = frozenset(
    {
        "screening_excluded",
        "initial_expert_abstention",
        "subsequent_expert_abstention",
    }
)


def reject_constant(value: str) -> None:
    raise EvidenceIntegrityError(f"Invalid JSON constant: {value}")


def unique_object(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in pairs:
        require(
            key not in result,
            f"Duplicate JSON key: {key}",
        )
        result[key] = value

    return result


def read_evidence(path: Path) -> dict[str, Any]:
    require(
        path.is_file() and not path.is_symlink(),
        f"Invalid evidence file: {path}",
    )

    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            raw = json.load(
                stream,
                parse_constant=reject_constant,
                object_pairs_hook=unique_object,
            )
    else:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )

    if not isinstance(raw, dict):
        raise EvidenceIntegrityError("Expected evidence object")

    return raw


def verify_manifest(root: Path) -> dict[str, Any]:
    require(
        root.is_dir() and not root.is_symlink(),
        "Invalid evidence directory",
    )

    manifest_path = root / "integrity-manifest.json"
    manifest = read_evidence(manifest_path)

    actual_files: set[str] = set()

    for path in root.rglob("*"):
        require(
            not path.is_symlink(),
            f"Symlink inside evidence: {path}",
        )

        if path.is_file() and path != manifest_path:
            actual_files.add(path.relative_to(root).as_posix())

    rows = manifest["files"]

    require(
        isinstance(rows, list),
        "Invalid manifest file registry",
    )

    require(
        count(manifest["file_count"]) == len(rows),
        "Manifest count mismatch",
    )

    listed_files: set[str] = set()

    for row in rows:
        name = row["relative_path"]

        require(
            isinstance(name, str) and name in actual_files,
            f"Unexpected manifest path: {name}",
        )

        require(
            name not in listed_files,
            "Duplicate manifest path",
        )

        listed_files.add(name)

        path = root / name
        payload = path.read_bytes()

        require(
            len(payload) == count(row["size_bytes"]),
            f"Evidence size mismatch: {name}",
        )

        require(
            hashlib.sha256(payload).hexdigest() == row["sha256"],
            f"Evidence checksum mismatch: {name}",
        )

    require(
        actual_files == listed_files,
        "Unlisted or missing evidence files",
    )

    return manifest


def verify_envelope(
    payload: dict[str, Any],
    *,
    scenario_id: str,
    plan_sha256: str,
    schema_version: str,
) -> None:
    require(
        payload["scenario_id"] == scenario_id,
        "Scenario identity mismatch",
    )

    require(
        payload["plan_sha256"] == plan_sha256,
        "Collection plan fingerprint mismatch",
    )

    require(
        payload["evidence_schema_version"] == schema_version,
        "Evidence schema mismatch",
    )

    require(
        payload["demonstration_contract_sha256"] == demonstration_contract_sha256(),
        "Demonstration contract mismatch",
    )

    for key in (
        "accepted_for_training",
        "dataset_accepted",
    ):
        if key in payload:
            require(
                payload[key] is False,
                "Premature dataset acceptance",
            )


def verify_boundary_contracts(
    boundary: dict[str, Any],
) -> None:
    telemetry = boundary["telemetry"]
    observation = boundary["observation"]
    decision = boundary["decision"]

    step = count(telemetry["physics_step"])

    require(
        count(observation["physics_step"]) == step and count(decision["physics_step"]) == step,
        "Boundary physics-step mismatch",
    )

    require(
        telemetry["contract_sha256"] == telemetry_contract_sha256(),
        "Telemetry contract mismatch",
    )

    require(
        observation["contract_sha256"] == observation_contract_sha256(),
        "Observation contract mismatch",
    )

    require(
        observation["telemetry_sha256"] == telemetry["contract_sha256"],
        "Observation telemetry binding mismatch",
    )


def verify_reset(
    payload: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    boundary = payload["boundary"]

    verify_boundary_contracts(boundary)

    require(
        boundary["telemetry"]["physics_step"] == 0,
        "Reset step is not zero",
    )

    actual = payload["actual_reset"]

    for key in (
        "fingerprints",
        "boundary_sha256",
        "simulator_sha256",
    ):
        require(
            actual[key] == expected[key],
            f"Frozen reset reference mismatch: {key}",
        )

    require(
        fingerprint(boundary) == actual["boundary_sha256"],
        "Reset boundary digest mismatch",
    )

    telemetry = boundary["telemetry"]
    current = telemetry["current"]
    transition = telemetry["transition"]

    integration = np.asarray(
        payload["integration_state"],
        dtype=np.float64,
    )

    require(
        integration.ndim == 1 and integration.size > 0 and bool(np.all(np.isfinite(integration))),
        "Invalid reset integration state",
    )

    observation = physical_array(
        boundary["observation"]["values"],
        (33,),
    )

    robot = np.concatenate(
        (
            physical_array(
                current["joint_positions_rad"],
                (7,),
            ),
            physical_array(
                current["joint_velocities_rad_s"],
                (7,),
            ),
            physical_array(
                transition["actuator_controls"],
                (8,),
            ),
        )
    )

    physical = np.concatenate(
        (
            integration,
            physical_array(
                current["receptacle_position_m"],
                (3,),
            ),
            physical_array(
                current["receptacle_rotation_world"],
                (3, 3),
            ).ravel(),
            robot,
        )
    )

    reconstructed = {
        "integration_state_sha256": array_digest(integration),
        "physical_configuration_sha256": array_digest(physical),
        "observation_sha256": array_digest(
            observation,
            dtype="<f4",
        ),
        "robot_configuration_sha256": array_digest(robot),
    }

    for key, digest in reconstructed.items():
        require(
            actual["fingerprints"][key] == digest,
            f"Independent reset digest mismatch: {key}",
        )

    decision = boundary["decision"]

    require(
        decision["phase"] == "approach"
        and decision["terminated"] is False
        and decision["truncated"] is False
        and decision["arrival_step"] is None,
        "Reset is not policy queryable",
    )

    require(
        float(current["time_s"]) == 0.0 and float(boundary["observation"]["time_s"]) == 0.0,
        "Reset time mismatch",
    )

    reconstruct_measurement(boundary)

    verify_actuator_boundary(
        boundary,
        transition["actuator_controls"],
        boundary["actuator_context"],
    )


def verify_residual_target(
    observation: Any,
    residual: Any,
    target: Any,
) -> None:
    obs = physical_array(observation, (33,))
    action = physical_array(residual, (7,))
    absolute = physical_array(target, (7,))

    require(
        bool(
            np.array_equal(
                absolute - obs[:7],
                action,
            )
        ),
        "Residual is not encoded from measured joints",
    )

    require(
        bool(
            np.allclose(
                obs[:7] + action,
                absolute,
                atol=1e-12,
                rtol=0.0,
            )
        ),
        "Residual action roundtrip mismatch",
    )


def verify_candidate(
    payload: dict[str, Any],
    query: dict[str, Any],
    boundary: dict[str, Any],
    result: dict[str, Any],
    *,
    scenario_id: str,
    interval_index: int,
    context_sha256: str,
) -> str:
    raw = payload["candidate"]
    label = query["label"]

    require(
        query.get("accepted_for_training") is False,
        "Missing or invalid executed query acceptance decision",
    )

    require(
        label.get("version") == EXPERT_LABEL_VERSION,
        "Expert label version mismatch",
    )

    require(
        label.get("status") == "candidate",
        "Invalid executed expert label status",
    )

    require(
        query["boundary"] == boundary and label["observation"] == boundary["observation"],
        "Expert query boundary correspondence mismatch",
    )

    require(
        query["nonmutating"] is True
        and query["has_candidate"] is True
        and query["expert_accepted_for_training"] is False
        and label["screening_eligible"] is True,
        "Invalid expert candidate status",
    )

    require(
        label["contract_sha256"] == expert_label_contract_sha256(),
        "Expert contract mismatch",
    )

    require(
        label["action_mode"] == "residual"
        and label["action_sha256"] == action_contract_sha256(V2ActionMode.RESIDUAL),
        "Expert residual action contract mismatch",
    )

    require(
        label["policy_interval_ms"] == 160,
        "Expert policy interval mismatch",
    )

    require(
        raw["episode_id"] == scenario_id
        and raw["interval_index"] == interval_index
        and payload["interval_index"] == interval_index,
        "Candidate identity mismatch",
    )

    require(
        raw["contract_sha256"] == demonstration_contract_sha256(),
        "Candidate contract mismatch",
    )

    require(
        raw["boundary_sha256"] == fingerprint(boundary)
        and raw["decision_physics_step"]
        == query["physics_step"]
        == result["start_step"]
        == boundary["telemetry"]["physics_step"],
        "Candidate decision boundary mismatch",
    )

    require(
        raw["decision_time_s"] == boundary["observation"]["time_s"],
        "Candidate decision timestamp mismatch",
    )

    require(
        raw["actuator_context_sha256"] == label["actuator_context_sha256"] == context_sha256,
        "Candidate actuator context mismatch",
    )

    require(
        raw["observation"] == boundary["observation"]["values"],
        "Candidate observation mismatch",
    )

    require(
        raw["expert_phase"] == label["expert_phase"]
        and raw["screening_eligible"] is True
        and raw["screening_reasons"] == label["screening_reasons"],
        "Candidate expert metadata mismatch",
    )

    require(
        raw["residual_action_rad"]
        == label["represented_action_rad"]
        == result["requested_action_rad"]
        and raw["requested_absolute_target_rad"] == label["absolute_target_rad"],
        "Candidate requested action mismatch",
    )

    verify_residual_target(
        raw["observation"],
        raw["residual_action_rad"],
        raw["requested_absolute_target_rad"],
    )

    require(
        bool(
            np.allclose(
                physical_array(
                    raw["requested_absolute_target_rad"],
                    (7,),
                ),
                physical_array(
                    result["requested_absolute_target_rad"],
                    (7,),
                ),
                atol=1e-12,
                rtol=0.0,
            )
        ),
        "Executed request differs from expert target",
    )

    parsed = dict(raw)

    for name in (
        "observation",
        "residual_action_rad",
        "requested_absolute_target_rad",
        "screening_reasons",
    ):
        parsed[name] = tuple(parsed[name])

    candidate = V2DemonstrationCandidate(**parsed)
    digest = candidate.sha256()

    require(
        digest == payload["candidate_sha256"],
        "Candidate fingerprint mismatch",
    )

    return digest


def policy_queryable(decision: dict[str, Any]) -> bool:
    return (
        decision["phase"] == "approach"
        and decision["terminated"] is False
        and decision["truncated"] is False
        and decision["arrival_step"] is None
    )


def unloaded_handoff_eligible(
    measurement: PhysicalMeasurement,
    decision: dict[str, Any],
) -> bool:
    return (
        policy_queryable(decision)
        and not measurement.loaded_peg_contact
        and not measurement.unintended_loaded_contact
        and -0.008 <= measurement.depth_m < 0.0
    )


def verify_handoff_boundary(
    record: dict[str, Any],
    boundary: dict[str, Any],
    measurement: PhysicalMeasurement,
    step: int,
) -> None:
    handoff = record["handoff"]

    require(
        handoff is not None,
        "Recovery lacks handoff evidence",
    )

    require(
        step == handoff["measurement"]["physics_step"]
        and fingerprint(boundary) == handoff["boundary_sha256"],
        "Handoff boundary mismatch",
    )

    compare_measurement(
        measurement,
        handoff["measurement"],
    )

    require(
        policy_queryable(boundary["decision"]),
        "Handoff is not policy queryable",
    )

    require(
        handoff["remaining_episode_steps"] == CONFIG.maximum_episode_steps - step,
        "Handoff remaining horizon mismatch",
    )

    regime = record["scenario"]["handoff_regime"]

    if regime is None:
        require(
            step == 0,
            "Initial-state collection has nonzero handoff",
        )
    else:
        require(
            regime == "unloaded_approach"
            and unloaded_handoff_eligible(
                measurement,
                boundary["decision"],
            ),
            "Unsupported controlled handoff",
        )


def verify_unexecuted_query(
    query: dict[str, Any],
    stored: dict[str, Any],
    boundary: dict[str, Any],
    *,
    expected_index: int,
    context_sha256: str,
    outcome: str,
    candidate_count: int,
    final_reason: str,
) -> None:
    """Verify recorded abstention or exclusion without creating a label."""

    label = query["label"]

    require(
        label.get("version") == EXPERT_LABEL_VERSION,
        "Expert label version mismatch",
    )

    require(
        label.get("status") == "abstain",
        "Invalid unexecuted expert label status",
    )

    require(
        outcome in UNEXECUTED_QUERY_OUTCOMES,
        "Unexpected unexecuted expert query",
    )

    require(
        policy_queryable(boundary["decision"]),
        "Unexecuted query is not policy queryable",
    )

    require(
        query["query_index"] == expected_index
        and query["physics_step"] == boundary["telemetry"]["physics_step"]
        and query["boundary"] == boundary
        and label["observation"] == boundary["observation"],
        "Unexecuted query boundary mismatch",
    )

    require(
        query["nonmutating"] is True
        and query["has_candidate"] is False
        and query["expert_accepted_for_training"] is False
        and query["accepted_for_training"] is False,
        "Invalid unexecuted query status",
    )

    require(
        label["absolute_target_rad"] is None and label["represented_action_rad"] is None,
        "Unexecuted query contains an action target",
    )

    require(
        label["contract_sha256"] == expert_label_contract_sha256()
        and label["actuator_context_sha256"] == context_sha256
        and label["action_mode"] == "residual"
        and label["action_sha256"] == action_contract_sha256(V2ActionMode.RESIDUAL)
        and label["policy_interval_ms"] == 160,
        "Unexecuted query contract mismatch",
    )

    eligible = label["screening_eligible"]

    require(
        type(eligible) is bool,
        "Invalid screening decision",
    )

    if outcome == "screening_excluded":
        require(
            expected_index == 0 and candidate_count == 0 and eligible is False,
            "Screening exclusion classification mismatch",
        )

    elif outcome == "initial_expert_abstention":
        require(
            expected_index == 0 and candidate_count == 0 and eligible is True,
            "Initial abstention classification mismatch",
        )

    else:
        require(
            expected_index == candidate_count and candidate_count > 0,
            "Subsequent abstention classification mismatch",
        )

    require(
        isinstance(label["reason"], str)
        and bool(label["reason"])
        and label["reason"] == final_reason,
        "Unexecuted query reason mismatch",
    )

    require(
        stored["physics_step"] == query["physics_step"]
        and stored["absolute_target_rad"] is None
        and stored["phase"] == label["expert_phase"]
        and stored["reason"] == label["reason"]
        and stored["nonmutating"] is True
        and stored["has_candidate"] is False
        and stored["screening_eligible"] is eligible
        and stored["accepted_for_training"] is False
        and stored["screening_reasons"] == label["screening_reasons"],
        "Unexecuted query registry mismatch",
    )


def verify_clean_classification(
    record: dict[str, Any],
    decision: dict[str, Any],
    measurement: PhysicalMeasurement,
    *,
    recovery_steps: int,
    hold_checks: int,
) -> None:
    """Verify outcome consistency; do not authorize dataset acceptance."""

    outcome = record["outcome"]

    require(
        outcome in CLEAN_COLLECTION_OUTCOMES,
        "Outcome not eligible for clean evidence",
    )

    require(
        record["incorrect_success_classification"] is False
        and record["terminated"] is decision["terminated"]
        and record["truncated"] is decision["truncated"]
        and record["termination_reason"] == decision["reason"],
        "Final termination metadata mismatch",
    )

    reason = record["reason"]

    require(
        isinstance(reason, str) and bool(reason),
        "Missing outcome reason",
    )

    if outcome == "strict_success":
        require(
            reason == "strict_v2_settled_success",
            "Strict success reason mismatch",
        )

    elif outcome in {"timeout", "physical_termination_failure"}:
        require(
            reason == decision["reason"],
            "Terminal outcome reason mismatch",
        )

    elif outcome in UNEXECUTED_QUERY_OUTCOMES:
        require(
            policy_queryable(decision),
            "Abstention occurred after policy execution stopped",
        )

    elif outcome == "no_handoff":
        require(
            not policy_queryable(decision),
            "No-handoff attempt stopped at an active policy boundary",
        )

        require(
            reason
            == (
                decision["reason"]
                if decision["reason"] is not None
                else "policy_query_boundary_unavailable"
            ),
            "No-handoff reason mismatch",
        )

    elif outcome == "generator_command_rejected":
        require(
            policy_queryable(decision),
            "Generator rejection occurred outside an active policy boundary",
        )

    if record["handoff"] is None:
        require(
            record["scenario"]["handoff_regime"] == "unloaded_approach"
            and record["generation_outcome"] == outcome
            and record["recovery_outcome"] is None,
            "Generation outcome registry mismatch",
        )
    else:
        require(
            record["recovery_outcome"] == outcome,
            "Recovery outcome registry mismatch",
        )

    verify_outcome(
        record,
        decision,
        measurement,
        recovery_steps=recovery_steps,
        hold_checks=hold_checks,
    )


@dataclass(frozen=True)
class IndependentDemonstrationReport:
    scenario_id: str
    outcome: str
    verified_files: int
    queries: int
    candidates: int
    independently_verified_candidates: int
    generation_steps: int
    recovery_steps: int
    reconstructed_physics_steps: int
    frozen_hold_checks: int
    final_depth_m: float
    final_orientation_error_rad: float
    final_dwell_steps: int
    integrity_passed: bool
    dataset_accepted: bool = False


def verify_phase_peaks(
    stored: Any,
    measurements: list[PhysicalMeasurement],
    *,
    phase: str,
) -> None:
    """Independently aggregate actual reconstructed measurements."""

    expected: dict[str, int | float | None] = {
        "samples": len(measurements),
        "peak_wrist_force_n": max(
            (float(item.wrist_force_n) for item in measurements),
            default=None,
        ),
        "peak_peg_normal_load_n": max(
            (float(item.peg_normal_load_n) for item in measurements),
            default=None,
        ),
        "peak_unintended_normal_load_n": max(
            (float(item.unintended_normal_load_n) for item in measurements),
            default=None,
        ),
        "maximum_depth_m": max(
            (float(item.depth_m) for item in measurements),
            default=None,
        ),
        "minimum_depth_m": min(
            (float(item.depth_m) for item in measurements),
            default=None,
        ),
        "peak_tracking_error_rad": max(
            (float(item.tracking_error_rad) for item in measurements),
            default=None,
        ),
        "peak_linear_speed_m_s": max(
            (float(item.linear_speed_m_s) for item in measurements),
            default=None,
        ),
        "peak_angular_speed_rad_s": max(
            (float(item.angular_speed_rad_s) for item in measurements),
            default=None,
        ),
        "loaded_peg_samples": sum(int(item.loaded_peg_contact) for item in measurements),
        "unintended_loaded_samples": sum(
            int(item.unintended_loaded_contact) for item in measurements
        ),
    }

    require(
        isinstance(stored, dict) and set(stored) == set(expected),
        f"Invalid {phase} load-peak fields",
    )

    for field, value in expected.items():
        actual = stored[field]
        message = f"Phase peak mismatch: {phase}.{field}"

        if value is None:
            require(
                actual is None,
                message,
            )

        elif type(value) is int:
            require(
                type(actual) is int and actual == value,
                message,
            )

        else:
            require(
                type(actual) in (int, float)
                and bool(np.isfinite(actual))
                and bool(np.isfinite(value))
                and bool(
                    np.isclose(
                        actual,
                        value,
                        atol=1e-9,
                        rtol=1e-9,
                    )
                ),
                message,
            )


def verify_collection_episode(
    root: Path,
    *,
    scenario_id: str,
    plan_sha256: str,
    expected_reset: dict[str, Any],
) -> IndependentDemonstrationReport:
    """Verify a clean collection attempt without simulator execution."""

    manifest = verify_manifest(root)

    schema = manifest["evidence_schema_version"]

    require(
        schema == "v2_demonstration_evidence_1",
        "Unsupported evidence schema version",
    )

    def load(relative: str) -> dict[str, Any]:
        payload = read_evidence(root / relative)

        verify_envelope(
            payload,
            scenario_id=scenario_id,
            plan_sha256=plan_sha256,
            schema_version=schema,
        )

        return payload

    verify_envelope(
        manifest,
        scenario_id=scenario_id,
        plan_sha256=plan_sha256,
        schema_version=schema,
    )

    start = load("start.json")
    reset = load("reset.json")
    final = load("final.json")

    require(
        final.get("dataset_accepted") is False,
        "Missing or invalid final dataset acceptance decision",
    )
    progress = load("progress.json")

    record = final["record"]

    require(
        record.get("historical_predictions") == [],
        "Unexpected historical prediction registry",
    )

    outcome = record["outcome"]

    require(
        outcome in CLEAN_COLLECTION_OUTCOMES,
        "Outcome not eligible for clean evidence",
    )

    has_unexecuted_query = outcome in UNEXECUTED_QUERY_OUTCOMES

    require(
        final["evidence_complete"] is True
        and final["reset_verified"] is True
        and final["unresolved_interval"] is False
        and final["dataset_accepted"] is False,
        "Incomplete or prematurely accepted evidence",
    )

    require(
        start["scenario"] == record["scenario"]
        and record["scenario"]["scenario_id"] == scenario_id
        and record["scenario"]["reserved_confirmatory"] is False,
        "Collection scenario mismatch",
    )

    for name in (
        "pending_interval_start_step",
        "pending_interval_phase",
        "pending_absolute_target_rad",
    ):
        require(
            record[name] is None,
            f"Unresolved interval field: {name}",
        )

    verify_reset(reset, expected_reset)

    boundary = reset["boundary"]
    context = boundary["actuator_context"]

    context_sha256 = reset["actual_reset"]["fingerprints"]["actuator_context_sha256"]

    require(
        record["actuator_context_sha256"] == context_sha256
        and record["initial_boundary_sha256"] == expected_reset["boundary_sha256"]
        and record["initial_simulator_sha256"] == expected_reset["simulator_sha256"],
        "Final reset correspondence mismatch",
    )

    query_count = count(final["query_count"])
    candidate_count = count(final["candidate_count"])
    interval_count = count(final["interval_count"])

    require(
        query_count == candidate_count + int(has_unexecuted_query)
        and query_count == len(record["expert_queries"])
        and interval_count == len(record["commands"]),
        "Final evidence count mismatch",
    )

    if outcome == "strict_success":
        require(
            candidate_count > 0,
            "Successful episode contains no candidates",
        )

    for name, total in (
        ("queries", query_count),
        ("candidates", candidate_count),
        ("intervals", interval_count),
    ):
        suffix = ".json.gz" if name == "intervals" else ".json"

        expected_names = {f"{index:06d}{suffix}" for index in range(total)}

        actual_names = {path.name for path in (root / name).iterdir()}

        require(
            actual_names == expected_names,
            f"Invalid evidence sequence: {name}",
        )

        # A final abstention is persisted before returning,
        # without another interval checkpoint.
        expected_progress = total

        if name == "queries" and has_unexecuted_query:
            expected_progress -= 1

        require(
            progress[f"persisted_{name}"] == expected_progress,
            f"Progress count mismatch: {name}",
        )

    queries = [load(f"queries/{index:06d}.json") for index in range(query_count)]

    candidates: dict[int, dict[str, Any]] = {}

    for index in range(candidate_count):
        candidate = load(f"candidates/{index:06d}.json")

        require(
            count(candidate["candidate_index"]) == index,
            "Candidate sequence mismatch",
        )

        interval = count(candidate["interval_index"])

        require(
            interval < interval_count and interval not in candidates,
            "Duplicate or invalid candidate interval",
        )

        candidates[interval] = candidate

    monitor = IndependentTermination()

    last_measurement = reconstruct_measurement(boundary)

    generation_measurements: list[PhysicalMeasurement] = []
    recovery_measurements: list[PhysicalMeasurement] = []

    # Controlled generation starts with its reset sample.
    # Initial-state scenarios do not execute generation.
    if record["scenario"]["handoff_regime"] is not None:
        generation_measurements.append(last_measurement)
    last_decision = boundary["decision"]

    verified_digests: list[str] = []
    used_queries: set[int] = set()

    generation_steps = 0
    recovery_steps = 0
    hold_checks = 0

    step = 0
    hold_command: list[float] | None = None

    handoff = record["handoff"]

    handoff_verified = False

    if queries:
        require(
            record["screening_eligible"] is queries[0]["label"]["screening_eligible"]
            and record["screening_reasons"] == queries[0]["label"]["screening_reasons"],
            "Initial screening registry mismatch",
        )
    else:
        require(
            record["screening_eligible"] is None and record["screening_reasons"] == [],
            "Screening metadata exists without expert queries",
        )

    accounting: dict[str, dict[str, int]] = {
        phase: {
            "results": 0,
            "planned_steps": 0,
            "attempted_steps": 0,
            "observed_completed_steps": 0,
            "captured_steps": 0,
        }
        for phase in ("generation", "recovery")
    }

    for index in range(interval_count):
        interval_payload = load(f"intervals/{index:06d}.json.gz")

        require(
            count(interval_payload["interval_index"]) == index,
            "Execution interval index mismatch",
        )

        result = interval_payload["execution_result"]
        command_record = interval_payload["command_record"]
        phase = interval_payload["phase"]
        mode = result["requested_action_mode"]

        require(
            phase in ("generation", "recovery") and command_record["phase"] == phase,
            "Invalid execution phase",
        )

        require(
            command_record == record["commands"][index],
            "Final command registry mismatch",
        )

        require(
            result["start_step"] == command_record["start_step"] == step,
            "Execution interval start mismatch",
        )

        if phase == "recovery" and not handoff_verified:
            verify_handoff_boundary(
                record,
                boundary,
                last_measurement,
                step,
            )

            recovery_measurements.append(last_measurement)
            handoff_verified = True

        if mode == "residual":
            require(
                phase == "recovery" and index in candidates and hold_command is None,
                "Invalid residual execution phase",
            )

            candidate = candidates[index]
            query_index = count(candidate["query_index"])

            require(
                query_index < query_count
                and query_index not in used_queries
                and query_index == len(used_queries),
                "Candidate query sequence mismatch",
            )

            query = queries[query_index]

            require(
                query["query_index"] == query_index,
                "Stored query index mismatch",
            )

            verified_digests.append(
                verify_candidate(
                    candidate,
                    query,
                    boundary,
                    result,
                    scenario_id=scenario_id,
                    interval_index=index,
                    context_sha256=context_sha256,
                )
            )

            stored_query = record["expert_queries"][query_index]

            label = query["label"]

            require(
                stored_query["physics_step"] == query["physics_step"]
                and stored_query["absolute_target_rad"] == label["absolute_target_rad"]
                and stored_query["phase"] == label["expert_phase"]
                and stored_query["reason"] == label["reason"]
                and stored_query["nonmutating"] is True
                and stored_query["has_candidate"] is True
                and stored_query["screening_eligible"] is True
                and stored_query["accepted_for_training"] is False
                and stored_query["screening_reasons"] == label["screening_reasons"],
                "Final expert query registry mismatch",
            )

            used_queries.add(query_index)

        elif mode == "absolute":
            require(
                phase == "generation"
                and not handoff_verified
                and index not in candidates
                and hold_command is None,
                "Generation interval contains expert candidate",
            )

            require(
                record["scenario"]["handoff_regime"] == "unloaded_approach"
                and not unloaded_handoff_eligible(
                    last_measurement,
                    boundary["decision"],
                ),
                "Generation continued past an eligible handoff",
            )

            require(
                bool(
                    np.array_equal(
                        physical_array(
                            result["requested_action_rad"],
                            (7,),
                        ),
                        physical_array(
                            result["requested_absolute_target_rad"],
                            (7,),
                        ),
                    )
                ),
                "Absolute generation request mismatch",
            )

        else:
            require(
                mode is None
                and phase == "recovery"
                and index not in candidates
                and hold_command is not None
                and result["requested_action_rad"] is None
                and result["requested_absolute_target_rad"] is None,
                "Invalid terminal hold interval",
            )

        verify_interval_schedule(
            boundary,
            result,
            schedule_completed=interval_payload["schedule_completed"],
        )

        transitions = result["transitions"]

        observed = count(result["observed_completed_physics_steps"])

        planned = count(result["planned_steps"])
        attempted = count(result["attempted_steps"])

        require(
            0 < observed == attempted == len(transitions) and observed <= planned,
            "Execution accounting mismatch",
        )

        require(
            interval_payload["captured_steps"] == observed
            and interval_payload["uncaptured_attempts"] == 0
            and interval_payload["physics_accounting_complete"] is True
            and result["accounting_uncertain_attempts"] == 0
            and result["error"] is None,
            "Incomplete or uncertain execution",
        )

        require(
            command_record["observed_completed_steps"] == observed
            and command_record["captured_steps"] == observed
            and command_record["accounting_uncertain_attempts"] == 0
            and command_record["error"] is None
            and command_record["requested_absolute_target_rad"]
            == result["requested_absolute_target_rad"],
            "Command execution accounting mismatch",
        )

        require(
            planned <= (CONFIG.maximum_hold_steps if mode is None else 80),
            "Interval exceeds execution budget",
        )

        totals = accounting[phase]

        totals["results"] += 1
        totals["planned_steps"] += planned
        totals["attempted_steps"] += attempted
        totals["observed_completed_steps"] += observed
        totals["captured_steps"] += observed

        for transition in transitions:
            step += 1

            boundary = transition["boundary"]
            command = transition["command"]

            verify_boundary_contracts(boundary)
            verify_transition_timing(boundary)
            verify_actuator_boundary(
                boundary,
                command,
                context,
            )

            require(
                boundary["telemetry"]["physics_step"] == step,
                "Physics-step discontinuity",
            )

            require(
                command == boundary["telemetry"]["transition"]["actuator_controls"],
                "Recorded and applied actuator commands differ",
            )

            last_measurement = reconstruct_measurement(boundary)

            if phase == "generation":
                generation_measurements.append(last_measurement)
            else:
                recovery_measurements.append(last_measurement)

            last_decision = monitor.update(last_measurement)

            require(
                last_decision == boundary["decision"],
                f"Independent termination mismatch at step {step}",
            )

            if hold_command is not None:
                require(
                    command == hold_command,
                    "Terminal hold command changed",
                )

                hold_checks += 1

            elif last_decision["arrival_step"] is not None:
                hold_command = list(command)

            if phase == "generation":
                generation_steps += 1
            else:
                recovery_steps += 1

        require(
            result["decision"] == last_decision,
            "Interval terminal decision mismatch",
        )

        if observed < planned:
            require(
                last_decision["terminated"]
                or last_decision["truncated"]
                or last_decision["arrival_step"] is not None,
                "Unexplained early interval interruption",
            )

    if handoff is not None and not handoff_verified:
        # Handles exclusion or abstention before recovery execution.
        verify_handoff_boundary(
            record,
            boundary,
            last_measurement,
            step,
        )

        recovery_measurements.append(last_measurement)
        handoff_verified = True

    if handoff is None:
        require(
            not handoff_verified
            and recovery_steps == 0
            and query_count == 0
            and candidate_count == 0,
            "Recovery evidence exists without a handoff",
        )

        require(
            not unloaded_handoff_eligible(
                last_measurement,
                last_decision,
            ),
            "Eligible controlled handoff was discarded",
        )
    else:
        require(
            handoff_verified,
            "Handoff evidence was not independently verified",
        )

    require(
        len(used_queries) == len(verified_digests) == candidate_count,
        "Unused expert queries or candidates",
    )

    if has_unexecuted_query:
        query_index = candidate_count

        require(
            query_index not in used_queries and handoff_verified,
            "Unexpected final unexecuted query",
        )

        verify_unexecuted_query(
            queries[query_index],
            record["expert_queries"][query_index],
            boundary,
            expected_index=query_index,
            context_sha256=context_sha256,
            outcome=outcome,
            candidate_count=candidate_count,
            final_reason=record["reason"],
        )

        used_queries.add(query_index)

    require(
        len(used_queries) == query_count,
        "Unaccounted expert queries",
    )

    require(
        verified_digests == final["candidate_sha256"]
        and verified_digests == final["execution_verified_candidate_sha256"]
        and len(set(verified_digests)) == candidate_count,
        "Final candidate digest registry mismatch",
    )

    for phase, totals in accounting.items():
        stored = record[f"{phase}_accounting"]

        if stored is None:
            require(
                phase == "recovery"
                and handoff is None
                and all(total == 0 for total in totals.values()),
                "Missing execution accounting",
            )
            continue

        for name, total in totals.items():
            require(
                stored[name] == total,
                f"{phase} accounting mismatch: {name}",
            )

        for name in (
            "accounting_uncertain_attempts",
            "uncaptured_attempts",
            "uncaptured_physics_steps",
        ):
            require(
                stored[name] == 0,
                f"Unresolved {phase} accounting: {name}",
            )

        require(
            stored["errors"] == [] and stored["integrity_violations"] == [],
            f"{phase} execution integrity failure",
        )

    require(
        record["generator_mutations"] == 0
        and record["generator_nonmutation_checks"]
        == accounting["generation"]["results"] + int(outcome == "generator_command_rejected"),
        "Generator accounting mismatch",
    )

    verify_phase_peaks(
        record["generation_peaks"],
        generation_measurements,
        phase="generation",
    )

    verify_phase_peaks(
        record["recovery_peaks"],
        recovery_measurements,
        phase="recovery",
    )

    compare_measurement(
        last_measurement,
        record["final_measurement"],
    )

    if outcome == "strict_success":
        require(
            record["reconstructed_dwell_start_step"] == monitor.dwell_start_step,
            "Independent dwell start mismatch",
        )

    verify_clean_classification(
        record,
        last_decision,
        last_measurement,
        recovery_steps=recovery_steps,
        hold_checks=hold_checks,
    )

    require(
        step == generation_steps + recovery_steps,
        "Total reconstructed step count mismatch",
    )

    return IndependentDemonstrationReport(
        scenario_id=scenario_id,
        outcome=outcome,
        verified_files=count(manifest["file_count"]),
        queries=query_count,
        candidates=candidate_count,
        independently_verified_candidates=len(verified_digests),
        generation_steps=generation_steps,
        recovery_steps=recovery_steps,
        reconstructed_physics_steps=step,
        frozen_hold_checks=hold_checks,
        final_depth_m=last_measurement.depth_m,
        final_orientation_error_rad=(last_measurement.orientation_error_rad),
        final_dwell_steps=count(last_decision["dwell_elapsed_steps"]),
        integrity_passed=True,
    )


def verify_successful_episode(
    root: Path,
    *,
    scenario_id: str,
    plan_sha256: str,
    expected_reset: dict[str, Any],
) -> IndependentDemonstrationReport:
    """Preserve the strict-success-only verification interface."""

    report = verify_collection_episode(
        root,
        scenario_id=scenario_id,
        plan_sha256=plan_sha256,
        expected_reset=expected_reset,
    )

    require(
        report.outcome == "strict_success",
        "This verifier requires strict success",
    )

    return report
