"""Read-only pilot eligibility checks; never authorizes execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PINNED_PILOT_PLAN_SHA256 = "4c364741fb3f88402a93cb6985ad50a74321cb781e919bd39e1af5fb12f4e279"


class PilotEligibilityError(ValueError):
    """Pilot evidence or eligibility check failed."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise PilotEligibilityError(f"Missing or unsafe file: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PilotEligibilityError("Unreadable JSON evidence") from error

    if not isinstance(data, dict):
        raise PilotEligibilityError("Expected JSON object")

    return data


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pilot_eligibility(
    *,
    preflight_root: Path,
    collection_root: Path,
    scenario_id: str,
) -> dict[str, object]:
    """Check frozen membership and unused evidence slot.

    This is not permission to execute a simulation.
    """

    if (
        not isinstance(scenario_id, str)
        or not scenario_id.startswith("v2-pilot-")
        or "/" in scenario_id
        or "\\" in scenario_id
        or scenario_id in {".", ".."}
    ):
        raise PilotEligibilityError("Invalid pilot scenario identity")

    plan_path = preflight_root / "pilot-plan.json"

    plan = _read_json(plan_path)
    fingerprint = _read_json(preflight_root / "pilot-plan-fingerprint.json")
    launch = _read_json(collection_root / "launch-manifest.json")
    summary = _read_json(preflight_root / "preflight-summary.json")

    actual_file_hash = _digest(plan_path)

    if not (
        actual_file_hash
        == fingerprint.get("file_sha256")
        == launch.get("preflight_plan_file_sha256")
    ):
        raise PilotEligibilityError("Frozen plan file hash mismatch")

    expected_plan_hash = fingerprint.get("canonical_plan_sha256")

    # Independently reproduce the canonical JSON hash.
    canonical_bytes = json.dumps(
        plan,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")

    canonical_digest = hashlib.sha256(canonical_bytes).hexdigest()

    if canonical_digest != expected_plan_hash:
        raise PilotEligibilityError("Canonical plan digest mismatch")

    if expected_plan_hash != PINNED_PILOT_PLAN_SHA256:
        raise PilotEligibilityError("Unexpected frozen pilot plan")

    if not (
        isinstance(expected_plan_hash, str)
        and expected_plan_hash == launch.get("plan_sha256") == summary.get("plan_sha256")
    ):
        raise PilotEligibilityError("Plan provenance mismatch")

    if plan.get("stage") != "pilot":
        raise PilotEligibilityError("Non-pilot plan")

    if launch.get("stage") != "pilot_smoke":
        raise PilotEligibilityError("Unexpected launch stage")

    if summary.get("preflight_passed") is not True:
        raise PilotEligibilityError("Preflight not passed")

    if summary.get("failed_scenarios") != 0:
        raise PilotEligibilityError("Preflight failures")

    if summary.get("verified_scenarios") != 24:
        raise PilotEligibilityError("Incomplete preflight")

    scenarios = plan.get("scenarios")

    if not isinstance(scenarios, list) or len(scenarios) != 24:
        raise PilotEligibilityError("Invalid pilot population")

    ids = []

    for scenario in scenarios:
        if not isinstance(scenario, dict):
            raise PilotEligibilityError("Malformed scenario")

        identity = scenario.get("identity")

        if not isinstance(identity, dict):
            raise PilotEligibilityError("Malformed identity")

        if scenario.get("stage") != "pilot":
            raise PilotEligibilityError("Mixed scenario stage")

        if identity.get("population") != "pilot":
            raise PilotEligibilityError("Mixed population")

        ids.append(identity.get("scenario_id"))

    if len(set(ids)) != 24 or set(ids) != set(launch.get("planned_pilot_scenarios", [])):
        raise PilotEligibilityError("Population manifest mismatch")

    if scenario_id not in ids:
        raise PilotEligibilityError("Scenario not in frozen plan")

    record = _read_json(preflight_root / "reset-records" / f"{scenario_id}.json")

    selected = scenarios[ids.index(scenario_id)]
    identity = selected["identity"]

    if (
        record.get("scenario_id") != scenario_id
        or record.get("status") != "verified"
        or record.get("environment_seed") != identity.get("environment_seed")
        or record.get("domain") != selected.get("domain")
        or record.get("condition") != selected.get("condition")
    ):
        raise PilotEligibilityError("Reset record identity mismatch")

    repetitions = record.get("repetitions")

    if not isinstance(repetitions, list) or len(repetitions) != 2:
        raise PilotEligibilityError("Incomplete reset repetitions")

    first, second = repetitions

    if (
        not isinstance(first, dict)
        or not isinstance(second, dict)
        or first.get("repetition") != 0
        or second.get("repetition") != 1
    ):
        raise PilotEligibilityError("Invalid reset repetition indices")

    for key in ("boundary_sha256", "simulator_sha256", "fingerprints"):
        if first.get(key) != second.get(key):
            raise PilotEligibilityError("Reset repetitions disagree")

    for repetition in repetitions:
        for key in ("boundary_sha256", "simulator_sha256"):
            value = repetition.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise PilotEligibilityError("Invalid reset digest")

        fingerprints = repetition.get("fingerprints")
        if not isinstance(fingerprints, dict) or not fingerprints:
            raise PilotEligibilityError("Missing physical fingerprints")

        for value in fingerprints.values():
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise PilotEligibilityError("Invalid physical fingerprint")

    if not collection_root.is_dir() or collection_root.is_symlink():
        raise PilotEligibilityError("Invalid collection root")

    # Evidence is stored beneath collection_root/episodes.
    episodes_root = collection_root / "episodes"

    if not episodes_root.is_dir() or episodes_root.is_symlink():
        raise PilotEligibilityError("Invalid episodes root")

    attempt_path = episodes_root / scenario_id

    # Existing directories, files, or symlinks consume the slot.
    if attempt_path.exists() or attempt_path.is_symlink():
        raise PilotEligibilityError("Attempt already exists")

    return {
        "scenario_id": scenario_id,
        "plan_sha256": expected_plan_hash,
        "eligible": True,
        "execution_authorized": False,
        "dataset_accepted": False,
    }
