"""Writer-to-verifier regression tests for unsuccessful collection."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Never

import pytest

from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
)
from robustlearn.prospective_recovery_runner import Outcome
from robustlearn.v2_action import V2ActionMode
from robustlearn.v2_demonstration_collection import (
    ExpectedCollectionReset,
    run_collection_episode,
)
from robustlearn.v2_demonstration_evidence import (
    FilesystemCollectionSink,
    collection_evidence_status,
)
from robustlearn.v2_demonstration_isolation import (
    PhysicalOffsets,
    ScenarioIdentity,
)
from robustlearn.v2_demonstration_protocol import (
    CollectionScenario,
    CollectionStage,
)
from robustlearn.v2_demonstration_reset import (
    PhysicalResetFingerprint,
)
from robustlearn.v2_demonstration_validation import (
    IndependentDemonstrationReport,
    read_evidence,
    verify_collection_episode,
    verify_manifest,
    verify_successful_episode,
)
from robustlearn.v2_execution import ExecutionBoundary
from robustlearn.v2_expert import (
    V2ExpertLabel,
    V2LabelStatus,
    V2ScreenedExpert,
)

SCENARIO_ID = "v2-pilot-near_nominal_translation-000"

# Deliberately separate synthetic test provenance from the
# authorized frozen pilot plan.
TEST_PLAN_SHA256 = hashlib.sha256(b"issue141-unsuccessful-regression-fixtures-only").hexdigest()


@pytest.fixture
def frozen_reference() -> tuple[
    CollectionScenario,
    ExpectedCollectionReset,
    dict[str, Any],
]:
    pilot_root = os.environ.get("V2_PILOT_ROOT")
    collection_root = os.environ.get("V2_COLLECTION_ROOT")

    if pilot_root is None or collection_root is None:
        pytest.skip("External frozen reference not configured")

    source = Path(collection_root) / "episodes" / SCENARIO_ID

    scenario = read_evidence(source / "start.json")["scenario"]

    reference = read_evidence(Path(pilot_root) / "reset-records" / f"{SCENARIO_ID}.json")[
        "repetitions"
    ][0]

    collection = CollectionScenario(
        identity=ScenarioIdentity(
            scenario_id=SCENARIO_ID,
            environment_seed=scenario["environment_seed"],
            offsets=PhysicalOffsets(
                scenario["x_m"],
                scenario["y_m"],
                scenario["yaw_rad"],
            ),
            population="pilot",
        ),
        stage=CollectionStage.PILOT,
        domain="near_nominal_translation",
        condition=scenario["condition"],
    )

    expected = ExpectedCollectionReset(
        fingerprints=PhysicalResetFingerprint(**reference["fingerprints"]),
        boundary_sha256=reference["boundary_sha256"],
        simulator_sha256=reference["simulator_sha256"],
    )

    return collection, expected, reference


def write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.write_text(
        json.dumps(
            payload,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


def rehash_file(
    root: Path,
    changed: Path,
) -> None:
    path = root / "integrity-manifest.json"
    manifest = read_evidence(path)

    relative = changed.relative_to(root).as_posix()
    data = changed.read_bytes()

    rows = [item for item in manifest["files"] if item["relative_path"] == relative]

    assert len(rows) == 1

    rows[0]["size_bytes"] = len(data)
    rows[0]["sha256"] = hashlib.sha256(data).hexdigest()

    write_json(path, manifest)


def verify(
    root: Path,
    reference: dict[str, Any],
) -> IndependentDemonstrationReport:
    return verify_collection_episode(
        root,
        scenario_id=SCENARIO_ID,
        plan_sha256=TEST_PLAN_SHA256,
        expected_reset=reference,
    )


@pytest.mark.parametrize(
    ("expected_outcome", "allowed_candidates", "eligible"),
    (
        (Outcome.SCREENING_EXCLUDED, 0, False),
        (Outcome.INITIAL_EXPERT_ABSTENTION, 0, True),
        (Outcome.SUBSEQUENT_EXPERT_ABSTENTION, 1, True),
    ),
)
def test_complete_unsuccessful_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frozen_reference: tuple[
        CollectionScenario,
        ExpectedCollectionReset,
        dict[str, Any],
    ],
    expected_outcome: Outcome,
    allowed_candidates: int,
    eligible: bool,
) -> None:
    collection, expected_reset, reference = frozen_reference

    original_query = V2ScreenedExpert.query

    calls = 0

    def controlled_query(
        self: V2ScreenedExpert,
        boundary: ExecutionBoundary,
        mode: V2ActionMode = V2ActionMode.RESIDUAL,
    ) -> V2ExpertLabel:
        nonlocal calls

        calls += 1

        original = original_query(
            self,
            boundary,
            mode,
        )

        if calls <= allowed_candidates:
            assert original.has_candidate
            return original

        label = replace(
            original,
            status=V2LabelStatus.ABSTAIN,
            absolute_target_rad=None,
            represented_action_rad=None,
            screening_eligible=eligible,
            screening_reasons=(() if eligible else ("synthetic_screening_exclusion",)),
            reason=("synthetic_abstention" if eligible else "synthetic_screening_exclusion"),
        )

        assert not label.has_candidate
        assert not label.accepted_for_training

        return label

    monkeypatch.setattr(
        V2ScreenedExpert,
        "query",
        controlled_query,
    )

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

    assert collected.reset_verified
    assert collected.record.outcome is expected_outcome

    assert len(collected.candidates) == allowed_candidates

    assert len(collected.execution_verified_candidate_sha256) == allowed_candidates

    assert calls == allowed_candidates + 1

    root = sink.episode_root

    assert collection_evidence_status(root) == "finalized_unverified"

    verify_manifest(root)

    independent = verify(
        root,
        reference,
    )

    assert independent.integrity_passed
    assert independent.outcome == expected_outcome.value
    assert independent.queries == allowed_candidates + 1
    assert independent.candidates == allowed_candidates

    assert independent.independently_verified_candidates == allowed_candidates

    assert independent.generation_steps == 0

    assert independent.reconstructed_physics_steps == independent.recovery_steps

    assert independent.recovery_steps == allowed_candidates * 80
    assert not independent.dataset_accepted

    # A clean unsuccessful attempt must not pass the
    # strict-success-only verification interface.
    with pytest.raises(EvidenceIntegrityError):
        verify_successful_episode(
            root,
            scenario_id=SCENARIO_ID,
            plan_sha256=TEST_PLAN_SHA256,
            expected_reset=reference,
        )

    final_query = f"queries/{allowed_candidates:06d}.json"

    mutations = (
        (
            "query_nonmutation",
            final_query,
            "nonmutating",
            False,
        ),
        (
            "query_candidate_status",
            final_query,
            "has_candidate",
            True,
        ),
        (
            "premature_dataset_acceptance",
            "final.json",
            "dataset_accepted",
            True,
        ),
        (
            "incorrect_progress_count",
            "progress.json",
            "persisted_queries",
            allowed_candidates + 1,
        ),
    )

    for name, relative, field, value in mutations:
        working = tmp_path / name

        shutil.copytree(
            root,
            working,
        )

        changed = working / relative
        payload = read_evidence(changed)

        assert payload[field] != value

        payload[field] = value

        write_json(
            changed,
            payload,
        )

        rehash_file(
            working,
            changed,
        )

        # A valid checksum manifest must not conceal
        # invalid semantic evidence.
        verify_manifest(working)

        with pytest.raises(EvidenceIntegrityError):
            verify(
                working,
                reference,
            )

    # Also reject an unsuccessful attempt relabeled as success.
    working = tmp_path / "forged_success"

    shutil.copytree(
        root,
        working,
    )

    changed = working / "final.json"
    payload = read_evidence(changed)

    payload["record"]["outcome"] = "strict_success"

    write_json(
        changed,
        payload,
    )

    rehash_file(
        working,
        changed,
    )

    verify_manifest(working)

    with pytest.raises(EvidenceIntegrityError):
        verify(
            working,
            reference,
        )

    # Confirm that mutation tests did not modify the original.
    # Additional rehashed label corruption cases.
    # Each case starts from independently verified evidence.

    additional_mutations = (
        (
            "label_version_mismatch",
            ("label", "version"),
            "unsupported_expert_version",
            "Expert label version mismatch",
        ),
        (
            "label_candidate_status",
            ("label", "status"),
            "candidate",
            "Invalid unexecuted expert label status",
        ),
        (
            "label_unknown_status",
            ("label", "status"),
            "unknown_status",
            "Invalid unexecuted expert label status",
        ),
        (
            "label_absolute_target",
            ("label", "absolute_target_rad"),
            [0.0] * 7,
            "Unexecuted query contains an action target",
        ),
        (
            "label_residual_target",
            ("label", "represented_action_rad"),
            [0.0] * 7,
            "Unexecuted query contains an action target",
        ),
        (
            "query_training_acceptance",
            ("accepted_for_training",),
            True,
            "Premature dataset acceptance",
        ),
        (
            "expert_training_acceptance",
            ("expert_accepted_for_training",),
            True,
            "Invalid unexecuted query status",
        ),
        (
            "label_contract_digest",
            ("label", "contract_sha256"),
            "0" * 64,
            "Unexecuted query contract mismatch",
        ),
        (
            "label_context_digest",
            ("label", "actuator_context_sha256"),
            "0" * 64,
            "Unexecuted query contract mismatch",
        ),
        (
            "label_reason_mismatch",
            ("label", "reason"),
            "forged_abstention_reason",
            "Unexecuted query reason mismatch",
        ),
    )

    for name, keys, replacement, message in additional_mutations:
        working = tmp_path / name

        shutil.copytree(root, working)

        changed = working / final_query
        payload = read_evidence(changed)

        target = payload

        for key in keys[:-1]:
            target = target[key]

        assert keys[-1] in target
        assert target[keys[-1]] != replacement

        target[keys[-1]] = replacement

        write_json(changed, payload)
        rehash_file(working, changed)

        # Rehashed evidence must pass file integrity checks.
        verify_manifest(working)

        # Rejection must occur at the intended semantic guard.
        with pytest.raises(
            EvidenceIntegrityError,
            match=message,
        ):
            verify(working, reference)

    assert len(additional_mutations) == 10

    print(
        f"PASS: {expected_outcome.value}: "
        f"{len(additional_mutations)} additional "
        "rehashed corruptions rejected"
    )

    # Coordinated unsupported-schema corruption.
    # Use the zero-physics initial-abstention fixture, which
    # contains only JSON evidence and no compressed intervals.
    if expected_outcome is Outcome.INITIAL_EXPERT_ABSTENTION:
        working = tmp_path / "coordinated_schema_corruption"

        shutil.copytree(root, working)

        manifest_path = working / "integrity-manifest.json"
        manifest = read_evidence(manifest_path)

        unsupported_schema = "unsupported_evidence_schema"

        for entry in manifest["files"]:
            changed = working / entry["relative_path"]

            assert changed.suffix == ".json"

            payload = read_evidence(changed)

            assert payload["evidence_schema_version"] == "v2_demonstration_evidence_1"

            payload["evidence_schema_version"] = unsupported_schema

            write_json(changed, payload)
            rehash_file(working, changed)

        manifest = read_evidence(manifest_path)

        manifest["evidence_schema_version"] = unsupported_schema

        write_json(manifest_path, manifest)

        # Every file and checksum now agrees with the forged schema.
        verify_manifest(working)

        # Internal agreement is insufficient: the independent
        # verifier must reject an unsupported schema version.
        with pytest.raises(
            EvidenceIntegrityError,
            match="Unsupported evidence schema version",
        ):
            verify(working, reference)

        print("PASS: Coordinated unsupported schema rejected")

    # Independent unsuccessful-attempt peak accounting.
    for peak_phase in ("generation", "recovery"):
        working = tmp_path / f"corrupted_{peak_phase}_peaks"

        shutil.copytree(root, working)

        changed = working / "final.json"
        payload = read_evidence(changed)

        peaks = payload["record"][f"{peak_phase}_peaks"]

        expected_samples = 0 if peak_phase == "generation" else allowed_candidates * 80 + 1

        assert peaks["samples"] == expected_samples

        peaks["samples"] += 1

        write_json(changed, payload)
        rehash_file(working, changed)

        verify_manifest(working)

        with pytest.raises(
            EvidenceIntegrityError,
            match=f"Phase peak mismatch: {peak_phase}.samples",
        ):
            verify(working, reference)

    print(f"PASS: {expected_outcome.value}: independent generation and recovery peaks")

    assert verify(
        root,
        reference,
    ).integrity_passed


@pytest.mark.parametrize(
    ("injected_error", "expected_outcome"),
    (
        (
            RuntimeError("synthetic execution error"),
            Outcome.EXECUTION_ERROR,
        ),
        (
            KeyboardInterrupt(),
            Outcome.INTERRUPTED,
        ),
    ),
)
def test_finalized_infrastructure_failure_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frozen_reference: tuple[
        CollectionScenario,
        ExpectedCollectionReset,
        dict[str, Any],
    ],
    injected_error: BaseException,
    expected_outcome: Outcome,
) -> None:
    collection, expected_reset, reference = frozen_reference

    def failing_query(*args: object, **kwargs: object) -> Never:
        raise injected_error

    monkeypatch.setattr(
        V2ScreenedExpert,
        "query",
        failing_query,
    )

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

    assert collected.reset_verified
    assert collected.record.outcome is expected_outcome
    assert collected.candidates == ()
    assert collected.record.commands == []

    verify_manifest(sink.episode_root)

    final = read_evidence(sink.episode_root / "final.json")

    assert final["dataset_accepted"] is False
    assert final["candidate_count"] == 0
    assert final["interval_count"] == 0

    # A finalized and checksummed infrastructure failure
    # is still not an independently verified clean attempt.
    with pytest.raises(
        EvidenceIntegrityError,
        match="Outcome not eligible for clean evidence",
    ):
        verify(
            sink.episode_root,
            reference,
        )


def test_complete_recovery_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frozen_reference: tuple[
        CollectionScenario,
        ExpectedCollectionReset,
        dict[str, Any],
    ],
) -> None:
    """Reach the actual recovery horizon using stationary commands."""

    import numpy as np

    from robustlearn.v2_action import (
        V2ActionMode,
        encode_action,
        validate_absolute_target,
    )

    collection, expected_reset, reference = frozen_reference

    original_query = V2ScreenedExpert.query

    template: V2ExpertLabel | None = None
    stationary_target: tuple[float, ...] | None = None

    calls = 0

    def stationary_query(
        self: V2ScreenedExpert,
        boundary: Any,
        mode: V2ActionMode = V2ActionMode.RESIDUAL,
    ) -> V2ExpertLabel:
        nonlocal template, stationary_target, calls

        calls += 1

        assert mode is V2ActionMode.RESIDUAL

        if template is None:
            template = original_query(
                self,
                boundary,
                mode,
            )

            assert template.has_candidate
            assert template.screening_eligible
            assert not template.accepted_for_training

            validated = validate_absolute_target(
                np.asarray(
                    boundary.telemetry.current.previous_arm_targets_rad,
                    dtype=np.float64,
                ),
                boundary.actuator_context.arm_lower_rad,
                boundary.actuator_context.arm_upper_rad,
            )

            stationary_target = tuple(float(value) for value in validated)

        assert stationary_target is not None
        assert template is not None

        represented = encode_action(
            boundary.observation,
            stationary_target,
            mode,
        )

        # A synthetic structural candidate for failure-path testing.
        # This is not a genuine expert-generated demonstration.
        # Physical execution and termination are not mocked.
        return replace(
            template,
            observation=boundary.observation,
            actuator_context_sha256=boundary.actuator_context.sha256,
            absolute_target_rad=stationary_target,
            represented_action_rad=tuple(float(value) for value in represented),
        )

    monkeypatch.setattr(
        V2ScreenedExpert,
        "query",
        stationary_query,
    )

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
        f"Observed outcome={record.outcome}; reason={record.reason}; queries={calls}",
        flush=True,
    )

    assert collected.reset_verified
    assert record.outcome is Outcome.TIMEOUT
    assert record.reason == "episode_horizon"

    assert record.handoff is not None
    assert record.recovery_accounting is not None

    generation_steps = record.generation_accounting.observed_completed_steps

    recovery_steps = record.recovery_accounting.observed_completed_steps

    assert generation_steps == 0
    assert recovery_steps == 12000

    assert calls == 150
    assert len(record.commands) == 150
    assert len(record.expert_queries) == 150
    assert len(collected.candidates) == 150

    assert len(collected.execution_verified_candidate_sha256) == 150

    assert record.generation_peaks.samples == 0
    assert record.recovery_peaks.samples == 12001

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
    assert independent.outcome == Outcome.TIMEOUT.value

    assert independent.queries == 150
    assert independent.candidates == 150
    assert independent.independently_verified_candidates == 150

    assert independent.generation_steps == 0
    assert independent.recovery_steps == 12000
    assert independent.reconstructed_physics_steps == 12000
    assert independent.dataset_accepted is False

    with pytest.raises(EvidenceIntegrityError):
        verify_successful_episode(
            root,
            scenario_id=SCENARIO_ID,
            plan_sha256=TEST_PLAN_SHA256,
            expected_reset=reference,
        )

    print(
        "PASS: Recovery timeout independently verified; "
        "12000 physical steps; "
        "150 synthetic structural candidates; "
        "dataset acceptance false",
        flush=True,
    )

    final_path = root / "final.json"
    manifest_path = root / "integrity-manifest.json"

    original_final = final_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    corruptions = (
        ("outcome", "strict_success"),
        ("outcome", "physical_termination_failure"),
        ("reason", "forged_timeout_reason"),
    )

    for field, value in corruptions:
        # Modify only this disposable test episode rather than
        # duplicating a horizon-length evidence directory.
        try:
            payload = read_evidence(final_path)

            assert payload["record"][field] != value

            payload["record"][field] = value

            write_json(final_path, payload)
            rehash_file(root, final_path)

            verify_manifest(root)

            with pytest.raises(EvidenceIntegrityError):
                verify_collection_episode(
                    root,
                    scenario_id=SCENARIO_ID,
                    plan_sha256=TEST_PLAN_SHA256,
                    expected_reset=reference,
                )

            print(
                f"PASS: Rehashed timeout corruption rejected: {field}={value}",
                flush=True,
            )

        finally:
            final_path.write_bytes(original_final)
            manifest_path.write_bytes(original_manifest)

    assert verify_collection_episode(
        root,
        scenario_id=SCENARIO_ID,
        plan_sha256=TEST_PLAN_SHA256,
        expected_reset=reference,
    ).integrity_passed


def test_complete_physical_termination_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frozen_reference: tuple[
        CollectionScenario,
        ExpectedCollectionReset,
        dict[str, Any],
    ],
) -> None:
    """Exercise an actual simulator-detected physical failure."""

    import numpy as np

    from robustlearn.v2_action import (
        V2ActionMode,
        encode_action,
        validate_absolute_target,
    )

    collection, expected_reset, reference = frozen_reference

    original_query = V2ScreenedExpert.query

    template: V2ExpertLabel | None = None

    lateral_direction: tuple[float, ...] | None = None

    trigger_step: int | None = None
    trigger_depth: float | None = None

    calls = 0
    injected_queries = 0

    physical_reasons = {
        "excessive_depth",
        "force_limit",
        "unintended_loaded_contact",
        "lateral_failure",
        "orientation_unqualified_arrival",
        "qualified_arrival_lost",
    }

    def misalignment_query(
        self: V2ScreenedExpert,
        boundary: Any,
        mode: V2ActionMode = V2ActionMode.RESIDUAL,
    ) -> V2ExpertLabel:
        nonlocal calls
        nonlocal injected_queries
        nonlocal template
        nonlocal lateral_direction
        nonlocal trigger_step
        nonlocal trigger_depth

        calls += 1

        assert mode is V2ActionMode.RESIDUAL

        current = boundary.telemetry.current

        depth = float(current.insertion_depth_m)

        # First use the genuine expert to establish physical insertion.
        if lateral_direction is None:
            genuine = original_query(
                self,
                boundary,
                mode,
            )

            assert genuine.has_candidate
            assert genuine.screening_eligible
            assert not genuine.accepted_for_training

            if depth < 0.001:
                return genuine

            template = genuine

            axis = np.asarray(
                current.insertion_axis_world,
                dtype=np.float64,
            )

            rotation = np.asarray(
                current.receptacle_rotation_world,
                dtype=np.float64,
            )

            peg = np.asarray(
                current.peg_tip_position_m,
                dtype=np.float64,
            )

            center = np.asarray(
                current.receptacle_position_m,
                dtype=np.float64,
            )

            assert axis.shape == (3,)
            assert rotation.shape == (3, 3)

            direction = rotation[:, 0].copy()

            # Perturb away from the currently observed lateral offset.
            relative = peg - center

            if float(np.dot(relative, direction)) < 0.0:
                direction = -direction

            assert np.isclose(np.linalg.norm(direction), 1.0)
            assert np.isclose(np.dot(direction, axis), 0.0)

            lateral_direction = tuple(float(value) for value in direction)

            trigger_step = boundary.telemetry.physics_step
            trigger_depth = depth

            print(
                "TEST-ONLY MISALIGNMENT ACTIVATED: "
                f"step={trigger_step}; "
                f"depth={depth:.6f} m; "
                f"lateral_error={current.lateral_error_m:.6f} m",
                flush=True,
            )

        assert template is not None
        assert lateral_direction is not None

        axis = np.asarray(
            current.insertion_axis_world,
            dtype=np.float64,
        )

        direction = np.asarray(
            lateral_direction,
            dtype=np.float64,
        )

        jacobian = np.asarray(
            current.peg_tip_jacobian,
            dtype=np.float64,
        )

        previous = np.asarray(
            current.previous_arm_targets_rad,
            dtype=np.float64,
        )

        lower = np.asarray(
            boundary.actuator_context.arm_lower_rad,
            dtype=np.float64,
        )

        upper = np.asarray(
            boundary.actuator_context.arm_upper_rad,
            dtype=np.float64,
        )

        assert jacobian.shape == (6, 7)
        assert previous.shape == (7,)
        assert lower.shape == (7,)
        assert upper.shape == (7,)

        # A lateral displacement request with a small inward component.
        # This command is exclusively for the disposable simulation.
        displacement = 0.004 * direction - 0.001 * axis

        # The full geometric Jacobian contains translation
        # and orientation rows. This displacement is translation-only.
        translational_jacobian = jacobian[:3, :]

        assert translational_jacobian.shape == (3, 7)
        assert np.all(np.isfinite(translational_jacobian))

        joint_delta = np.linalg.pinv(translational_jacobian) @ displacement

        assert np.all(np.isfinite(joint_delta))

        maximum_delta = float(np.max(np.abs(joint_delta)))

        assert maximum_delta > 0.0

        # Bound each requested joint-target increment.
        if maximum_delta > 0.04:
            joint_delta *= 0.04 / maximum_delta

        requested = np.clip(
            previous + joint_delta,
            lower,
            upper,
        )

        validated = validate_absolute_target(
            requested,
            lower,
            upper,
        )

        target = tuple(float(value) for value in validated)

        represented = encode_action(
            boundary.observation,
            target,
            mode,
        )

        injected_queries += 1

        if injected_queries == 1 or injected_queries % 10 == 0:
            print(
                f"Injected queries={injected_queries}; "
                f"physics_step={boundary.telemetry.physics_step}; "
                f"depth={depth:.6f} m; "
                f"lateral_error={current.lateral_error_m:.6f} m",
                flush=True,
            )

        # Structurally valid synthetic proposal for testing only.
        # No simulator state or termination decision is modified.
        return replace(
            template,
            observation=boundary.observation,
            actuator_context_sha256=boundary.actuator_context.sha256,
            absolute_target_rad=target,
            represented_action_rad=tuple(float(value) for value in represented),
        )

    monkeypatch.setattr(
        V2ScreenedExpert,
        "query",
        misalignment_query,
    )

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
        f"total_queries={calls}; "
        f"injected_queries={injected_queries}; "
        f"trigger_step={trigger_step}; "
        f"trigger_depth={trigger_depth}",
        flush=True,
    )

    assert collected.reset_verified

    assert trigger_step is not None
    assert trigger_depth is not None
    assert trigger_depth >= 0.001
    assert injected_queries > 0

    assert record.outcome is Outcome.PHYSICAL_TERMINATION_FAILURE
    assert record.reason in physical_reasons

    assert record.terminated is True
    assert record.truncated is False
    assert record.incorrect_success_classification is False

    assert record.handoff is not None
    assert record.recovery_accounting is not None

    generation_steps = record.generation_accounting.observed_completed_steps

    recovery_steps = record.recovery_accounting.observed_completed_steps

    assert generation_steps == 0
    assert recovery_steps > trigger_step
    assert recovery_steps <= 12000

    candidate_count = len(collected.candidates)

    assert candidate_count > 0
    assert len(record.expert_queries) == calls
    assert candidate_count == calls

    assert len(collected.execution_verified_candidate_sha256) == candidate_count

    assert record.generation_peaks.samples == 0
    assert record.recovery_peaks.samples == recovery_steps + 1

    print(
        "PHYSICAL FAILURE PEAKS:",
        asdict(record.recovery_peaks),
        flush=True,
    )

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

    assert independent.outcome == Outcome.PHYSICAL_TERMINATION_FAILURE.value

    assert independent.queries == calls
    assert independent.candidates == candidate_count

    assert independent.independently_verified_candidates == candidate_count

    assert independent.generation_steps == 0
    assert independent.recovery_steps == recovery_steps

    assert independent.reconstructed_physics_steps == recovery_steps

    assert independent.dataset_accepted is False

    with pytest.raises(EvidenceIntegrityError):
        verify_successful_episode(
            root,
            scenario_id=SCENARIO_ID,
            plan_sha256=TEST_PLAN_SHA256,
            expected_reset=reference,
        )

    print(
        f"PASS: Physical termination failure independently verified; "
        f"reason={record.reason}; "
        f"recovery_steps={recovery_steps}; "
        f"candidates={candidate_count}",
        flush=True,
    )

    final_path = root / "final.json"
    manifest_path = root / "integrity-manifest.json"

    original_final = final_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    corruptions = (
        ("outcome", "strict_success"),
        ("outcome", "timeout"),
        ("reason", "episode_horizon"),
        ("terminated", False),
        ("truncated", True),
        ("incorrect_success_classification", True),
    )

    for field, value in corruptions:
        try:
            payload = read_evidence(final_path)

            assert payload["record"][field] != value

            payload["record"][field] = value

            write_json(final_path, payload)
            rehash_file(root, final_path)

            verify_manifest(root)

            with pytest.raises(EvidenceIntegrityError):
                verify_collection_episode(
                    root,
                    scenario_id=SCENARIO_ID,
                    plan_sha256=TEST_PLAN_SHA256,
                    expected_reset=reference,
                )

            print(
                f"PASS: Rehashed physical failure corruption rejected: {field}={value}",
                flush=True,
            )

        finally:
            final_path.write_bytes(original_final)
            manifest_path.write_bytes(original_manifest)

    assert verify_collection_episode(
        root,
        scenario_id=SCENARIO_ID,
        plan_sha256=TEST_PLAN_SHA256,
        expected_reset=reference,
    ).integrity_passed


def test_mandatory_evidence_registry_and_acceptance(
    tmp_path: Path,
    frozen_reference: tuple[
        CollectionScenario,
        ExpectedCollectionReset,
        dict[str, Any],
    ],
) -> None:
    """Reject missing or contradictory fields in rehashed real evidence."""

    _, _, reference = frozen_reference

    configured = os.environ.get("V2_COLLECTION_ROOT")

    if configured is None:
        pytest.skip("Frozen Issue 141 collection not configured")

    plan_sha256 = "4c364741fb3f88402a93cb6985ad50a74321cb781e919bd39e1af5fb12f4e279"

    source = Path(configured) / "episodes" / SCENARIO_ID

    assert source.is_dir()

    root = tmp_path / "semantic-regression"

    shutil.copytree(
        source,
        root,
    )

    assert verify_collection_episode(
        root,
        scenario_id=SCENARIO_ID,
        plan_sha256=plan_sha256,
        expected_reset=reference,
    ).integrity_passed

    cases = (
        (
            "historical_prediction_added",
            "final.json",
            ("record", "historical_predictions"),
            [{"physics_step": 0}],
            False,
            "Unexpected historical prediction registry",
        ),
        (
            "historical_registry_missing",
            "final.json",
            ("record", "historical_predictions"),
            None,
            True,
            "Unexpected historical prediction registry",
        ),
        (
            "final_acceptance_missing",
            "final.json",
            ("dataset_accepted",),
            None,
            True,
            "Missing or invalid final dataset acceptance decision",
        ),
        (
            "executed_query_acceptance_missing",
            "queries/000000.json",
            ("accepted_for_training",),
            None,
            True,
            "Missing or invalid executed query acceptance decision",
        ),
    )

    manifest_path = root / "integrity-manifest.json"

    original_manifest = manifest_path.read_bytes()

    for name, relative, keys, value, remove, message in cases:
        changed = root / relative

        original_bytes = changed.read_bytes()

        try:
            payload = read_evidence(changed)

            target = payload

            for key in keys[:-1]:
                target = target[key]

            assert keys[-1] in target

            if remove:
                target.pop(keys[-1])
            else:
                assert target[keys[-1]] != value
                target[keys[-1]] = value

            write_json(
                changed,
                payload,
            )

            rehash_file(
                root,
                changed,
            )

            # Rehashed evidence has valid file checksums.
            verify_manifest(root)

            # The semantic verifier must reject the specific defect.
            with pytest.raises(
                EvidenceIntegrityError,
                match=message,
            ):
                verify_collection_episode(
                    root,
                    scenario_id=SCENARIO_ID,
                    plan_sha256=plan_sha256,
                    expected_reset=reference,
                )

            print(
                f"PASS: Rehashed {name} rejected",
                flush=True,
            )

        finally:
            changed.write_bytes(original_bytes)
            manifest_path.write_bytes(original_manifest)

    assert verify_collection_episode(
        root,
        scenario_id=SCENARIO_ID,
        plan_sha256=plan_sha256,
        expected_reset=reference,
    ).integrity_passed
