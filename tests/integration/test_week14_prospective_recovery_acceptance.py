"""Recorded evidence contracts and deterministic V2 physical regressions."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import pytest

from robustlearn.prospective_recovery import HandoffRegime
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Scenario,
    run_episode,
)

EVIDENCE_PATH = (
    Path(__file__).resolve().parents[2] / "docs" / "week14_prospective_recovery_evidence.json"
)


def load_evidence() -> dict[str, Any]:
    """Read the repository-contained acceptance snapshot."""
    return cast(
        dict[str, Any],
        json.loads(EVIDENCE_PATH.read_text()),
    )


def test_frozen_primary_population_accounting() -> None:
    evidence = load_evidence()["evidence"]
    plan = evidence["primary_plan"]
    entries = plan["executions"]

    assert len(entries) == 220

    assert len({item["execution_id"] for item in entries}) == 220

    assert len({item["scenario"]["scenario_id"] for item in entries}) == 180

    assert Counter(item["scenario"]["cohort"] for item in entries) == {"A": 60, "B": 100, "C": 60}

    assert not any(item["scenario"]["reserved_confirmatory"] for item in entries)

    decision = evidence["collection_decision"]
    population = decision["primary_population"]

    assert population["completed"] == 220
    assert population["not_started"] == 0
    assert population["incomplete"] == 0
    assert sum(population["outcomes"].values()) == 220

    assert plan["protocol_sha256"] == decision["protocol_sha256"]
    assert plan["supplement_sha256"] == decision["supplement_sha256"]

    assert all(value == 0 for value in evidence["runtime_integrity"].values())


def test_primary_and_diagnostic_evidence_reconcile() -> None:
    evidence = load_evidence()["evidence"]

    a = evidence["cohort_a"]
    b = evidence["cohort_b"]
    c = evidence["cohort_c"]
    d = evidence["cohort_d"]
    physical = evidence["physical_analysis"]

    assert a["completed"] == 60
    assert b["completed"] == 100
    assert c["completed"] == 60

    assert a["combined_integrity_passed"] == a["completed"]
    assert b["combined_integrity_passed"] == b["completed"]
    assert c["combined_integrity_passed"] == c["completed"]

    assert (
        sum(item["captured_physics_steps"] for item in (a, b, c))
        == physical["primary_verified_boundaries"]
    )

    assert (
        physical["primary_verified_boundaries"]
        + d["matched_generation_boundaries"]
        + d["diagnostic_recovery_steps"]
        == physical["total_verified_boundaries"]
        == 1423265
    )

    assert b["screening_excluded"] + c["screening_excluded"] == d["excluded_candidates"] == 26

    assert d["diagnostic_executions"] + d["unassessed"] == d["excluded_candidates"]

    assert sum(d["outcomes"].values()) == 26
    assert d["exact_handoffs_reproduced"] == 25
    assert d["accepted_training_labels"] == 0
    assert not d["production_screen_modified"]


def test_screening_denominators_remain_distinct() -> None:
    evidence = load_evidence()["evidence"]

    b = evidence["cohort_b"]
    c = evidence["cohort_c"]
    d = evidence["cohort_d"]
    assessment = evidence["collection_decision"]["screening_assessment"]

    eligible = b["screening_eligible"] + c["screening_eligible"]

    successes = b["strict_recovery_successes"] + c["strict_recovery_successes"]

    assert eligible == 50
    assert successes == 49

    assert assessment["eligible_failure_fraction"] == (eligible - successes) / eligible

    assert assessment["assessable_false_exclusion_fraction"] == (
        d["strict_successes"] / d["diagnostic_executions"]
    )

    assert assessment["diagnostic_and_production_contracts_differ"]
    assert not assessment["population_classifier_error_rates_established"]

    assert d["handoff_regimes"]["loaded_very_deep"]["strict_successes"] == 0


def test_recorded_readiness_support_is_restricted() -> None:
    evidence = load_evidence()["evidence"]

    readiness = evidence["readiness"]
    decision = evidence["collection_decision"]

    assert readiness["complete_primary_population"]
    assert readiness["runtime_integrity_passed"]
    assert readiness["restricted_collection_candidate"]

    assert not readiness["unrestricted_collection_supported"]

    assert readiness["actual_v2_learner_validation_pending"]
    assert readiness["historical_policy_diagnostic_only"]

    assert len(readiness["supported_initial_strata"]) == 6

    assert readiness["supported_recovery_regimes"] == [
        "unloaded_approach",
    ]

    assert len(readiness["gates"]) == 11

    for gate in readiness["gates"]:
        if gate["status"] == "supported":
            assert gate["sample_count"] >= gate["minimum_sample_count"]

            assert gate["success_numerator"] <= gate["success_denominator"]

            assert gate["success_rate"] >= 0.9

        else:
            assert gate["sample_count"] < gate["minimum_sample_count"]

    assert not decision["dagger_learner_visited_collection_ready"]
    assert not decision["production_screen_threshold_change_authorized"]
    assert not decision["recovery_expert_configuration_change_authorized"]
    assert not decision["hardware_validation_established"]
    assert not decision["universal_recoverability_established"]

    assert decision["reserved_confirmatory_executions"] == 0


def test_verifier_repair_preserves_original_experiment() -> None:
    repair = load_evidence()["evidence"]["verifier_repair"]

    assert repair["completed_executions_revalidated"] == 97
    assert repair["previous_reports_exactly_reproduced"] == 96
    assert repair["disputed_execution"] == "140-B-037"
    assert repair["disputed_execution_integrity_passed"]

    assert repair["disputed_execution_outcome"] == "no_handoff"

    assert repair["disputed_termination_reason"] == ("orientation_unqualified_arrival")

    assert not repair["production_termination_modified"]
    assert not repair["experimental_outcomes_modified"]
    assert repair["new_physics_steps"] == 0


@pytest.mark.parametrize(
    "identity",
    [
        "140-A-001",
        "140-B-001",
        "140-B-064",
    ],
)
def test_frozen_scenario_physical_regression(identity: str) -> None:
    """Run the actual simulator without external experiment artifacts."""
    evidence = load_evidence()

    case = next(
        item for item in evidence["physical_regression_cases"] if item["execution_id"] == identity
    )

    values = dict(case["scenario"])

    values["cohort"] = Cohort(values["cohort"])

    if values["handoff_regime"] is not None:
        values["handoff_regime"] = HandoffRegime(values["handoff_regime"])

    scenario = Scenario(**values)

    assert scenario.execution_id == identity
    assert not scenario.reserved_confirmatory

    print(
        f"\nExecuting {identity}",
        f"| expected={case['expected_outcome']}",
        flush=True,
    )

    record = run_episode(scenario)

    result = asdict(record)

    assert result["outcome"] == case["expected_outcome"], result["reason"]

    assert result["generator_mutations"] == 0
    assert not result["incorrect_success_classification"]
    assert result["pending_interval_start_step"] is None

    for query in result["expert_queries"]:
        assert query["nonmutating"]
        assert not query["accepted_for_training"]

    captured = 0

    for accounting in (
        result["generation_accounting"],
        result["recovery_accounting"],
    ):
        if accounting is None:
            continue

        assert not accounting["errors"]
        assert not accounting["integrity_violations"]

        assert accounting["uncaptured_physics_steps"] == 0
        assert accounting["uncaptured_attempts"] == 0
        assert accounting["accounting_uncertain_attempts"] == 0

        assert (
            accounting["attempted_steps"]
            == accounting["observed_completed_steps"]
            == accounting["captured_steps"]
        )

        captured += accounting["captured_steps"]

    assert 0 < captured <= 12000

    final = result["final_measurement"]

    assert final is not None
    assert final["physics_step"] == captured

    if case["expected_outcome"] == "strict_success":
        assert result["terminated"]
        assert not result["truncated"]

        assert result["termination_reason"] == "success"
        assert result["reconstructed_dwell_steps"] == 80

        assert final["depth_m"] >= 0.045
        assert final["depth_m"] < 0.05
        assert final["lateral_error_m"] <= 0.001
        assert final["wrist_force_n"] < 50.0
        assert not final["unintended_loaded_contact"]

        if scenario.cohort is Cohort.CONTROLLED:
            assert result["handoff"] is not None
            assert result["screening_eligible"] is True

    else:
        assert result["handoff"] is not None
        assert result["screening_eligible"] is False

        assert tuple(result["screening_reasons"]) == ("unsupported_loaded_depth",)

        recovery = result["recovery_accounting"]

        assert recovery is None or recovery["captured_steps"] == 0

        assert result["handoff"]["measurement"]["physics_step"] == final["physics_step"]

    print(
        f"{identity}: {result['outcome']}",
        f"| physics={captured}",
        "| integrity=PASS",
        flush=True,
    )
