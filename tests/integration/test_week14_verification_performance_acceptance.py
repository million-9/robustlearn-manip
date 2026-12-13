"""Acceptance regressions for Week 14 verification performance."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]

EVIDENCE = ROOT / "docs" / "week14_verification_performance_evidence.json"


@pytest.fixture(scope="module")
def record() -> dict[str, Any]:
    value = json.loads(EVIDENCE.read_text())
    assert isinstance(value, dict)
    return value


def test_source_artifact_provenance(
    record: dict[str, Any],
) -> None:
    assert record["schema_version"] == 1
    assert record["issue"] == 145
    assert record["source_issue"] == 140

    sources = record["source_artifacts"]

    assert set(sources) == {
        "full_population",
        "repeated_scaling",
        "formal_readiness",
        "checkpoint_corruption",
    }

    for source in sources.values():
        assert re.fullmatch(
            r"[0-9a-f]{64}",
            source["sha256"],
        )

        path = Path(source["relative_path"])

        assert not path.is_absolute()
        assert ".." not in path.parts


def test_full_population_report_equivalence(
    record: dict[str, Any],
) -> None:
    benchmark = record["full_population_benchmark"]

    assert benchmark["executions"] == 220
    assert benchmark["boundaries"] == 1179654
    assert benchmark["all_reference_reports_equivalent"]
    assert benchmark["source_evidence_preserved"]


def test_repeated_worker_scaling(
    record: dict[str, Any],
) -> None:
    scaling = record["repeated_worker_scaling"]

    assert scaling["executions"] == 40
    assert scaling["worker_counts"] == [1, 2, 4, 6, 8]
    assert scaling["repetitions"] == 3
    assert scaling["total_runs"] == 15
    assert scaling["total_report_comparisons"] == 600
    assert scaling["exact_report_equivalence"]
    assert scaling["recommended_workers"] == 8

    groups = scaling["grouped_results"]

    assert len(groups) == 5

    assert {item["workers"] for item in groups} == {1, 2, 4, 6, 8}

    for item in groups:
        assert item["repetitions"] == 3

        assert item["minimum_seconds"] <= item["median_seconds"] <= item["maximum_seconds"]


def test_final_readiness_equivalence(
    record: dict[str, Any],
) -> None:
    formal = record["formal_readiness_validation"]

    assert formal["executions"] == 220
    assert formal["boundaries_per_assessment"] == 1179654
    assert formal["fresh_successful_readiness_assessments"] == 4
    assert formal["all_readiness_assessments_equivalent"]

    reference = formal["reference_assessment"]

    fresh = [item for item in formal["results"] if item["mode"] != "legacy"]

    assert len(fresh) == 4

    for item in fresh:
        assert item["assessment"] == reference
        assert item["verified_executions"] == 220
        assert item["verified_boundaries"] == 1179654


def test_checkpoint_source_accounting(
    record: dict[str, Any],
) -> None:
    formal = record["formal_readiness_validation"]

    assert formal["stale_checkpoints_reconstructed"] == 220

    configurations = {item["configuration"]: item for item in formal["results"]}

    cold = configurations["cold-resumable-readiness"]

    assert cold["cache_hits"] == 0
    assert cold["reconstructed_executions"] == 220

    for label in (
        "warm-resumable-readiness",
        "restored-resumable-readiness",
    ):
        warm = configurations[label]

        assert warm["cache_hits"] == 220
        assert warm["reconstructed_executions"] == 0


def test_corrupt_checkpoint_never_authorizes(
    record: dict[str, Any],
) -> None:
    corruption = record["checkpoint_corruption_rejection"]

    assert corruption["passed"]
    assert not corruption["authorization_returned"]

    formal = record["formal_readiness_validation"]

    assert formal["corrupted_checkpoint_rejected"]
    assert formal["restored_checkpoint_readiness_equivalent"]


def test_scientific_readiness_scope_preserved(
    record: dict[str, Any],
) -> None:
    formal = record["formal_readiness_validation"]

    readiness = formal["reference_assessment"]["readiness"]

    assert readiness["complete_primary_population"]
    assert readiness["runtime_integrity_passed"]

    assert set(readiness["supported_initial_strata"]) == {
        "near_nominal_translation",
        "moderate_translation",
        "challenging_translation",
        "rotation",
        "moderate_combined",
        "challenging_combined",
    }

    assert readiness["supported_recovery_regimes"] == ["unloaded_approach"]

    assert readiness["restricted_collection_candidate"]
    assert not readiness["unrestricted_collection_supported"]
    assert readiness["actual_v2_learner_validation_pending"]
    assert readiness["historical_policy_diagnostic_only"]


def test_evidence_preservation(
    record: dict[str, Any],
) -> None:
    formal = record["formal_readiness_validation"]

    assert formal["source_evidence_preserved"]
    assert formal["previous_checkpoint_artifacts_preserved"]
    assert formal["reserved_scenarios_consumed"] == 0
    assert formal["new_simulation_physics_steps"] == 0


def test_legacy_recovery_limitation_recorded(
    record: dict[str, Any],
) -> None:
    formal = record["formal_readiness_validation"]

    assert formal["legacy_reference_recovered"]

    assert not formal["legacy_complete_report_equivalence_reestablished"]

    assert formal["speedups_against_recovered_legacy_time_are_approximate"]

    assert formal["legacy_timing_limitation"]


def test_portable_operational_policy(
    record: dict[str, Any],
) -> None:
    policy = record["operational_policy"]

    assert policy["portable_default_workers"] == 1
    assert policy["workstation_recommended_workers"] == 8
    assert policy["default_verification_mode"] == "legacy"
    assert policy["persistent_cache_explicit_opt_in"]
    assert policy["trusted_quiescent_environment_required"]
