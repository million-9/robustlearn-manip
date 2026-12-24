"""Test-only physical generation failures and independent evidence checks."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from robustlearn.prospective_recovery_fingerprint import fingerprint_file
from robustlearn.prospective_recovery_integrity import EvidenceIntegrityError
from robustlearn.prospective_recovery_runner import ClassicalGenerator, Outcome
from robustlearn.v2_demonstration_collection import (
    ExpectedCollectionReset,
    run_collection_episode,
)
from robustlearn.v2_demonstration_contract import canonical_sha256
from robustlearn.v2_demonstration_evidence import (
    FilesystemCollectionSink,
    collection_evidence_status,
)
from robustlearn.v2_demonstration_isolation import load_protected_registry
from robustlearn.v2_demonstration_protocol import (
    CollectionScenario,
    CollectionStage,
    generate_collection_plan,
)
from robustlearn.v2_demonstration_reset import PhysicalResetFingerprint
from robustlearn.v2_demonstration_validation import (
    verify_collection_episode,
    verify_manifest,
    verify_successful_episode,
)

SCENARIO_ID = "v2-pilot-unloaded_approach-000"

FROZEN_PLAN_SHA256 = "4c364741fb3f88402a93cb6985ad50a74321cb781e919bd39e1af5fb12f4e279"

TEST_PLAN_SHA256 = hashlib.sha256(
    b"issue141-generation-failure-regression-fixtures-only"
).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    assert isinstance(payload, dict)
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            payload,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


@pytest.fixture
def controlled_reference() -> tuple[
    CollectionScenario,
    ExpectedCollectionReset,
    dict[str, Any],
]:
    configured = os.environ.get("V2_PILOT_ROOT")

    if configured is None:
        pytest.skip("Frozen Issue 141 preflight not configured")

    pilot_root = Path(configured)
    assert pilot_root.is_dir()

    frozen_plan = read_json(pilot_root / "pilot-plan.json")

    assert canonical_sha256(frozen_plan) == FROZEN_PLAN_SHA256

    preflight = read_json(pilot_root / "preflight-summary.json")

    assert preflight["preflight_passed"] is True
    assert preflight["verified_scenarios"] == 24
    assert preflight["failed_scenarios"] == 0

    experiments = pilot_root.parents[2]

    registry = load_protected_registry(
        experiments / "week13/issue127/frozen-protocol/scenarios.json",
        experiments / "week14/issue140" / "frozen-prospective-protocol-6VlyCU",
    )

    plan = generate_collection_plan(
        CollectionStage.PILOT,
        registry,
        development_exclusions=(),
    )

    assert plan.sha256() == FROZEN_PLAN_SHA256
    assert len(plan.scenarios) == 24

    collection = next(
        scenario for scenario in plan.scenarios if scenario.identity.scenario_id == SCENARIO_ID
    )

    reset_row = read_json(pilot_root / "reset-records" / f"{SCENARIO_ID}.json")

    assert reset_row["status"] == "verified"
    assert reset_row["scenario_id"] == SCENARIO_ID
    assert reset_row["environment_seed"] == collection.identity.environment_seed
    assert reset_row["domain"] == collection.domain
    assert reset_row["condition"] == collection.condition

    first, second = reset_row["repetitions"]

    assert first["repetition"] == 0
    assert second["repetition"] == 1

    reference = {key: value for key, value in first.items() if key != "repetition"}

    assert reference == {key: value for key, value in second.items() if key != "repetition"}

    expected_reset = ExpectedCollectionReset(
        fingerprints=PhysicalResetFingerprint(**reference["fingerprints"]),
        boundary_sha256=reference["boundary_sha256"],
        simulator_sha256=reference["simulator_sha256"],
    )

    return collection, expected_reset, reference


def rehash_manifest(root: Path) -> None:
    manifest_path = root / "integrity-manifest.json"
    manifest = read_json(manifest_path)

    files = [
        asdict(
            fingerprint_file(
                path,
                relative_to=root,
            )
        )
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "integrity-manifest.json"
    ]

    manifest["files"] = files
    manifest["file_count"] = len(files)

    write_json(manifest_path, manifest)


@pytest.mark.parametrize(
    ("expected_outcome", "reject_after"),
    [
        (Outcome.GENERATOR_COMMAND_REJECTED, 0),
        (Outcome.GENERATOR_COMMAND_REJECTED, 1),
        (Outcome.NO_HANDOFF, None),
    ],
    ids=[
        "initial_generator_rejection",
        "subsequent_generator_rejection",
        "stationary_generator_no_handoff",
    ],
)
def test_complete_generation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    controlled_reference: tuple[
        CollectionScenario,
        ExpectedCollectionReset,
        dict[str, Any],
    ],
    expected_outcome: Outcome,
    reject_after: int | None,
) -> None:
    collection, expected_reset, reference = controlled_reference

    original_target = ClassicalGenerator.target

    calls = 0

    stationary_target: NDArray[np.float64] | None = None

    def controlled_target(
        self: ClassicalGenerator,
        env: Any,
        boundary: Any,
    ) -> NDArray[np.float64]:
        nonlocal calls, stationary_target

        calls += 1

        if reject_after is not None:
            if calls > reject_after:
                raise ValueError("synthetic_generator_rejection")

            return original_target(self, env, boundary)

        # Test-only stationary controller. The actual physical
        # termination monitor, runtime and accounting remain active.
        if stationary_target is None:
            stationary_target = np.asarray(
                boundary.telemetry.current.previous_arm_targets_rad,
                dtype=np.float64,
            ).copy()

        assert stationary_target.shape == (7,)

        return stationary_target.copy()

    monkeypatch.setattr(
        ClassicalGenerator,
        "target",
        controlled_target,
    )

    # Never use the official collection root for injected tests.
    sink = FilesystemCollectionSink(
        tmp_path,
        scenario_id=SCENARIO_ID,
        plan_sha256=TEST_PLAN_SHA256,
    )

    collected = run_collection_episode(
        collection,
        expected_reset=expected_reset,
        sink=sink,
    )

    record = collected.record

    print(
        f"Observed outcome={record.outcome}; "
        f"reason={record.reason}; "
        f"generator_calls={calls}; "
        f"generation_steps="
        f"{record.generation_accounting.observed_completed_steps}",
        flush=True,
    )

    assert collected.reset_verified
    assert record.outcome is expected_outcome
    assert record.handoff is None
    assert record.recovery_accounting is None
    assert not record.expert_queries
    assert not collected.candidates
    assert not collected.execution_verified_candidate_sha256

    generation_steps = record.generation_accounting.observed_completed_steps

    assert record.generator_mutations == 0
    assert record.generator_nonmutation_checks == calls
    assert record.generation_peaks.samples == generation_steps + 1
    assert record.recovery_peaks.samples == 0

    if reject_after is not None:
        assert calls == reject_after + 1
        assert len(record.commands) == reject_after
        assert generation_steps == reject_after * 80
        assert record.reason == "ValueError:synthetic_generator_rejection"
    else:
        assert generation_steps > 0
        assert len(record.commands) == calls

    root = sink.episode_root

    assert collection_evidence_status(root) == "finalized_unverified"

    verify_manifest(root)

    independent = verify_collection_episode(
        root,
        scenario_id=SCENARIO_ID,
        plan_sha256=TEST_PLAN_SHA256,
        expected_reset=reference,
    )

    assert independent.integrity_passed
    assert independent.outcome == expected_outcome.value
    assert independent.queries == 0
    assert independent.candidates == 0
    assert independent.independently_verified_candidates == 0
    assert independent.generation_steps == generation_steps
    assert independent.recovery_steps == 0
    assert independent.reconstructed_physics_steps == generation_steps
    assert independent.dataset_accepted is False

    with pytest.raises(EvidenceIntegrityError):
        verify_successful_episode(
            root,
            scenario_id=SCENARIO_ID,
            plan_sha256=TEST_PLAN_SHA256,
            expected_reset=reference,
        )

    print(
        f"PASS: {expected_outcome.value}; "
        f"generation={generation_steps}; "
        f"recovery=0; candidates=0; "
        "independent verification passed",
        flush=True,
    )

    # Avoid copying a potentially large horizon-length episode.
    # The short rejection fixtures are sufficient for these
    # specific rehashed corruption checks.
    if reject_after is None:
        return

    corruptions = (
        (
            "generator_nonmutation_checks",
            record.generator_nonmutation_checks + 1,
        ),
        (
            "generator_mutations",
            1,
        ),
        (
            "generation_outcome",
            "strict_success",
        ),
    )

    for field, value in corruptions:
        working = tmp_path / f"corrupted-{field}"
        shutil.copytree(root, working)

        final_path = working / "final.json"
        payload = read_json(final_path)

        assert payload["record"][field] != value

        payload["record"][field] = value

        write_json(final_path, payload)
        rehash_manifest(working)

        # The modified evidence must pass checksum validation.
        verify_manifest(working)

        # The independently reconstructed evidence must reject it.
        with pytest.raises(EvidenceIntegrityError):
            verify_collection_episode(
                working,
                scenario_id=SCENARIO_ID,
                plan_sha256=TEST_PLAN_SHA256,
                expected_reset=reference,
            )

        print(
            f"PASS: Rehashed {field} corruption rejected",
            flush=True,
        )

    assert verify_collection_episode(
        root,
        scenario_id=SCENARIO_ID,
        plan_sha256=TEST_PLAN_SHA256,
        expected_reset=reference,
    ).integrity_passed
