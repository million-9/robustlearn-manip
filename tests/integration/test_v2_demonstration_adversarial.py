"""Adversarial verification against real, externally collected V2 evidence."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)
from robustlearn.v2_demonstration_validation import (
    read_evidence,
    verify_manifest,
    verify_successful_episode,
)

PLAN_SHA256 = "4c364741fb3f88402a93cb6985ad50a74321cb781e919bd39e1af5fb12f4e279"

SCENARIO_ID = "v2-pilot-unloaded_approach-000"

Mutation = Callable[[Path], Path]


def write_payload(
    path: Path,
    payload: dict[str, Any],
) -> None:
    encoded = (
        json.dumps(
            payload,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode()

    if path.suffix == ".gz":
        path.write_bytes(
            gzip.compress(
                encoded,
                compresslevel=3,
                mtime=0,
            )
        )
    else:
        path.write_bytes(encoded)


def refresh_manifest(
    root: Path,
    changed: Path,
) -> None:
    """Rehash modified evidence to bypass simple checksum rejection."""

    path = root / "integrity-manifest.json"
    manifest = read_evidence(path)

    relative = changed.relative_to(root).as_posix()
    payload = changed.read_bytes()

    matches = [row for row in manifest["files"] if row["relative_path"] == relative]

    assert len(matches) == 1

    matches[0]["size_bytes"] = len(payload)

    matches[0]["sha256"] = hashlib.sha256(payload).hexdigest()

    write_payload(path, manifest)


def mutate_reset(root: Path) -> Path:
    path = root / "reset.json"
    payload = read_evidence(path)

    payload["integration_state"][0] += 0.125

    write_payload(path, payload)

    return path


def mutate_observation(root: Path) -> Path:
    path = root / "candidates/000000.json"
    payload = read_evidence(path)

    payload["candidate"]["observation"][0] += 0.125

    write_payload(path, payload)

    return path


def mutate_expert_query(root: Path) -> Path:
    path = root / "queries/000000.json"
    payload = read_evidence(path)

    payload["nonmutating"] = False

    write_payload(path, payload)

    return path


def mutate_generator_candidate(root: Path) -> Path:
    path = root / "candidates/000000.json"
    payload = read_evidence(path)

    payload["interval_index"] = 0

    payload["candidate"]["interval_index"] = 0

    write_payload(path, payload)

    return path


def mutate_physics_observation(root: Path) -> Path:
    path = root / "intervals/000000.json.gz"
    payload = read_evidence(path)

    boundary = payload["execution_result"]["transitions"][0]["boundary"]

    boundary["observation"]["values"][0] += 0.125

    write_payload(path, payload)

    return path


def mutate_termination_decision(root: Path) -> Path:
    path = root / "intervals/000000.json.gz"
    payload = read_evidence(path)

    decision = payload["execution_result"]["transitions"][0]["boundary"]["decision"]

    decision["velocity_qualified"] = not decision["velocity_qualified"]

    write_payload(path, payload)

    return path


def mutate_hold_command(root: Path) -> Path:
    for path in sorted((root / "intervals").glob("*.json.gz")):
        payload = read_evidence(path)

        result = payload["execution_result"]

        if result["requested_action_mode"] is not None:
            continue

        transition = result["transitions"][0]
        boundary = transition["boundary"]
        context = boundary["actuator_context"]

        non_arm_ids = set(range(8)) - set(context["arm_ids"])

        assert len(non_arm_ids) == 1

        actuator = non_arm_ids.pop()

        original = transition["command"][actuator]

        lower = context["lower"][actuator]
        upper = context["upper"][actuator]

        replacement = lower if original != lower else upper

        assert replacement != original

        # Change only the non-arm actuator.
        # Preserve internal command/telemetry correspondence.
        # Frozen-hold reconstruction must detect this.

        transition["command"][actuator] = replacement

        boundary["telemetry"]["transition"]["actuator_controls"][actuator] = replacement

        write_payload(path, payload)

        return path

    raise AssertionError("Terminal hold interval missing")


def mutate_dwell(root: Path) -> Path:
    path = root / "final.json"
    payload = read_evidence(path)

    payload["record"]["reconstructed_dwell_steps"] -= 1

    write_payload(path, payload)

    return path


def mutate_candidate_registry(root: Path) -> Path:
    path = root / "final.json"
    payload = read_evidence(path)

    payload["execution_verified_candidate_sha256"][0] = "0" * 64

    write_payload(path, payload)

    return path


@pytest.fixture
def frozen_evidence() -> tuple[Path, dict[str, Any]]:
    collection = os.environ.get("V2_COLLECTION_ROOT")

    pilot = os.environ.get("V2_PILOT_ROOT")

    if collection is None or pilot is None:
        pytest.skip("External frozen V2 evidence not configured")

    source = Path(collection) / "episodes" / SCENARIO_ID

    reference = Path(pilot) / "reset-records" / f"{SCENARIO_ID}.json"

    expected = read_evidence(reference)["repetitions"][0]

    assert source.is_dir()

    return source, expected


def mutate_policy_schedule(root: Path) -> Path:
    path = root / "intervals/000000.json.gz"
    payload = read_evidence(path)

    transition = payload["execution_result"]["transitions"][0]

    boundary = transition["boundary"]
    context = boundary["actuator_context"]

    non_arm_ids = set(range(8)) - set(context["arm_ids"])

    assert len(non_arm_ids) == 1

    actuator = non_arm_ids.pop()

    original = transition["command"][actuator]

    lower = context["lower"][actuator]
    upper = context["upper"][actuator]

    replacement = lower if original != lower else upper

    assert replacement != original

    transition["command"][actuator] = replacement

    boundary["telemetry"]["transition"]["actuator_controls"][actuator] = replacement

    write_payload(path, payload)

    return path


def mutate_executed_label_version(root: Path) -> Path:
    path = root / "queries/000000.json"
    payload = read_evidence(path)

    payload["label"]["version"] = "unsupported_expert_version"

    write_payload(path, payload)

    return path


def mutate_executed_label_status(root: Path) -> Path:
    path = root / "queries/000000.json"
    payload = read_evidence(path)

    payload["label"]["status"] = "abstain"

    write_payload(path, payload)

    return path


def mutate_phase_peak(
    root: Path,
    phase: str,
    field: str,
    delta: int | float,
) -> Path:
    path = root / "final.json"
    payload = read_evidence(path)

    payload["record"][f"{phase}_peaks"][field] += delta

    write_payload(path, payload)

    return path


def mutate_generation_peak_count(root: Path) -> Path:
    return mutate_phase_peak(
        root,
        "generation",
        "samples",
        1,
    )


def mutate_recovery_peak_force(root: Path) -> Path:
    return mutate_phase_peak(
        root,
        "recovery",
        "peak_wrist_force_n",
        -0.01,
    )


def mutate_recovery_contact_count(root: Path) -> Path:
    return mutate_phase_peak(
        root,
        "recovery",
        "loaded_peg_samples",
        1,
    )


def mutate_generation_minimum_depth(root: Path) -> Path:
    return mutate_phase_peak(
        root,
        "generation",
        "minimum_depth_m",
        0.001,
    )


CASES = (
    (
        mutate_generation_peak_count,
        "Phase peak mismatch: generation.samples",
    ),
    (
        mutate_recovery_peak_force,
        "Phase peak mismatch: recovery.peak_wrist_force_n",
    ),
    (
        mutate_recovery_contact_count,
        "Phase peak mismatch: recovery.loaded_peg_samples",
    ),
    (
        mutate_generation_minimum_depth,
        "Phase peak mismatch: generation.minimum_depth_m",
    ),
    (
        mutate_executed_label_version,
        "Expert label version mismatch",
    ),
    (
        mutate_executed_label_status,
        "Invalid executed expert label status",
    ),
    (
        mutate_policy_schedule,
        "Reconstructed actuator schedule mismatch",
    ),
    (
        mutate_reset,
        "Independent reset digest mismatch",
    ),
    (
        mutate_observation,
        "Candidate observation mismatch",
    ),
    (
        mutate_expert_query,
        "Invalid expert candidate status",
    ),
    (
        mutate_generator_candidate,
        "Generation interval contains expert candidate",
    ),
    (
        mutate_physics_observation,
        "O33 reconstruction mismatch",
    ),
    (
        mutate_termination_decision,
        "Independent termination mismatch",
    ),
    (
        mutate_hold_command,
        "Terminal hold command changed",
    ),
    (
        mutate_dwell,
        "Stored success dwell mismatch",
    ),
    (
        mutate_candidate_registry,
        "Final candidate digest registry mismatch",
    ),
)


def test_real_evidence_positive_control(
    frozen_evidence: tuple[Path, dict[str, Any]],
) -> None:
    source, expected = frozen_evidence

    report = verify_successful_episode(
        source,
        scenario_id=SCENARIO_ID,
        plan_sha256=PLAN_SHA256,
        expected_reset=expected,
    )

    assert report.integrity_passed
    assert report.independently_verified_candidates == 56
    assert report.reconstructed_physics_steps == 5208
    assert not report.dataset_accepted


@pytest.mark.parametrize(
    ("mutation", "message"),
    CASES,
    ids=[mutation.__name__ for mutation, _ in CASES],
)
def test_rehashed_corrupted_evidence_rejected(
    tmp_path: Path,
    frozen_evidence: tuple[Path, dict[str, Any]],
    mutation: Mutation,
    message: str,
) -> None:
    source, expected = frozen_evidence

    working = tmp_path / "episode"

    shutil.copytree(source, working)

    changed = mutation(working)

    refresh_manifest(working, changed)

    # Cryptographic integrity alone must pass.
    # Semantic reconstruction must reject the mutation.

    verify_manifest(working)

    with pytest.raises(
        EvidenceIntegrityError,
        match=message,
    ):
        verify_successful_episode(
            working,
            scenario_id=SCENARIO_ID,
            plan_sha256=PLAN_SHA256,
            expected_reset=expected,
        )
