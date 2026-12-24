"""Fail-closed tests for the read-only pilot eligibility gate."""

import json
from pathlib import Path
from typing import Any

import pytest

from robustlearn.v2_demonstration_launch_gate import (
    PilotEligibilityError,
    check_pilot_eligibility,
)

SCENARIO = "v2-pilot-moderate_translation-000"


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    preflight = tmp_path / "preflight"
    collection = tmp_path / "collection"

    (preflight / "reset-records").mkdir(parents=True)
    collection.mkdir()
    (collection / "episodes").mkdir()

    plan: dict[str, Any] = {
        "stage": "pilot",
        "scenarios": [
            {
                "stage": "pilot",
                "domain": "moderate_translation",
                "condition": "moderate_translation",
                "identity": {
                    "scenario_id": (f"v2-pilot-moderate_translation-{i:03d}"),
                    "environment_seed": 100 + i,
                    "population": "pilot",
                },
            }
            for i in range(24)
        ],
    }

    plan_path = preflight / "pilot-plan.json"
    plan_path.write_text(json.dumps(plan))

    import hashlib

    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    plan_hash = hashlib.sha256(
        json.dumps(
            plan,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    (preflight / "pilot-plan-fingerprint.json").write_text(
        json.dumps(
            {
                "file_sha256": digest,
                "canonical_plan_sha256": plan_hash,
            }
        )
    )

    (preflight / "preflight-summary.json").write_text(
        json.dumps(
            {
                "plan_sha256": plan_hash,
                "preflight_passed": True,
                "failed_scenarios": 0,
                "verified_scenarios": 24,
            }
        )
    )

    (collection / "launch-manifest.json").write_text(
        json.dumps(
            {
                "plan_sha256": plan_hash,
                "preflight_plan_file_sha256": digest,
                "stage": "pilot_smoke",
                "planned_pilot_scenarios": [
                    item["identity"]["scenario_id"] for item in plan["scenarios"]
                ],
            }
        )
    )

    repetition = {
        "repetition": 0,
        "boundary_sha256": "b" * 64,
        "simulator_sha256": "c" * 64,
        "fingerprints": {
            "physical_configuration_sha256": "d" * 64,
        },
    }

    second = {**repetition, "repetition": 1}

    (preflight / "reset-records" / f"{SCENARIO}.json").write_text(
        json.dumps(
            {
                "scenario_id": SCENARIO,
                "environment_seed": 100,
                "domain": "moderate_translation",
                "condition": "moderate_translation",
                "status": "verified",
                "repetitions": [repetition, second],
            }
        )
    )

    return preflight, collection


def check(roots: tuple[Path, Path], scenario: str = SCENARIO) -> dict[str, object]:
    return check_pilot_eligibility(
        preflight_root=roots[0],
        collection_root=roots[1],
        scenario_id=scenario,
    )


@pytest.fixture(autouse=True)
def pin_synthetic_plan(monkeypatch: pytest.MonkeyPatch, roots: tuple[Path, Path]) -> None:
    import robustlearn.v2_demonstration_launch_gate as gate

    preflight, _collection = roots

    fingerprint = json.loads((preflight / "pilot-plan-fingerprint.json").read_text())

    monkeypatch.setattr(
        gate,
        "PINNED_PILOT_PLAN_SHA256",
        fingerprint["canonical_plan_sha256"],
    )


def test_eligible_does_not_authorize_execution(roots: tuple[Path, Path]) -> None:
    result = check(roots)
    assert result["eligible"] is True
    assert result["execution_authorized"] is False
    assert result["dataset_accepted"] is False


def test_existing_attempt_rejected(roots: tuple[Path, Path]) -> None:
    (roots[1] / "episodes" / SCENARIO).mkdir()
    with pytest.raises(PilotEligibilityError):
        check(roots)


def test_existing_symlink_rejected(roots: tuple[Path, Path]) -> None:
    (roots[1] / "episodes" / SCENARIO).symlink_to("missing-target")
    with pytest.raises(PilotEligibilityError):
        check(roots)


@pytest.mark.parametrize(
    "scenario",
    [
        "../escape",
        "v2-production-moderate_translation-000",
        "v2-pilot-unknown-999",
    ],
)
def test_invalid_or_unplanned_scenario_rejected(roots: tuple[Path, Path], scenario: str) -> None:
    with pytest.raises(PilotEligibilityError):
        check(roots, scenario)


def test_plan_tampering_rejected(roots: tuple[Path, Path]) -> None:
    with (roots[0] / "pilot-plan.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(PilotEligibilityError):
        check(roots)


def test_reset_mismatch_rejected(roots: tuple[Path, Path]) -> None:
    path = roots[0] / "reset-records" / f"{SCENARIO}.json"
    data = json.loads(path.read_text())
    data["repetitions"][1]["simulator_sha256"] = "e" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(PilotEligibilityError):
        check(roots)


def test_preflight_failure_rejected(roots: tuple[Path, Path]) -> None:
    path = roots[0] / "preflight-summary.json"
    data = json.loads(path.read_text())
    data["preflight_passed"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(PilotEligibilityError):
        check(roots)
