"""Exploratory time-budget sensitivity of frozen BC policies."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from robustlearn.bc_ablation import BCAblationConfig
from robustlearn.bc_ablation_rollout import run_ablation_rollout
from robustlearn.bc_control_runtime import BCControlTiming
from robustlearn.bc_multiseed import save_json, sha256_file
from robustlearn.bc_robustness_benchmark import (
    payload_digest,
    randomization_from_scenario,
    read_trace,
    runtime_source_manifest,
    write_trace,
)
from robustlearn.dataset_freeze import verify_dataset_snapshot

PRIMARY_SHA256 = (
    "9d8f726cb902ad93da0dc246b9fb828f"
    "07b66bc9e92a13911a40bff34585d8fc"
)

HORIZONS_MS = (8160, 12800, 16320, 24000)


def verify_original_prefix(
    original: dict[str, Any],
    extended: dict[str, Any],
) -> None:
    """Verify unchanged dynamics and control before original timeout."""
    assert original["outcome"] == "timeout"
    assert original["physics_steps_executed"] == 4080
    assert original["policy_updates_attempted"] == 51

    for key in (
        "checkpoint_sha256",
        "dataset_sha256",
        "seed",
        "variant",
        "initial_observation",
        "randomization_sample",
        "initial_insertion_depth_m",
        "max_force_n",
    ):
        assert original[key] == extended[key], key

    assert len(extended["physics_trace"]) >= 4080

    assert original["physics_trace"] == (
        extended["physics_trace"][:4080]
    ), "Original physics prefix changed"

    assert len(extended["attempts"]) >= 51

    for before, after in zip(
        original["attempts"],
        extended["attempts"][:51],
        strict=True,
    ):
        # The original final attempt records horizon termination.
        # Removing this metadata does not remove physical measurements.
        first = {
            key: value
            for key, value in before.items()
            if key != "failure_reason"
        }

        second = {
            key: value
            for key, value in after.items()
            if key != "failure_reason"
        }

        assert first == second, "Original policy prefix changed"


def outcome_at_horizon(
    result: dict[str, Any],
    horizon_ms: int,
) -> str:
    """Recover the outcome at an earlier policy-aligned horizon."""
    elapsed_ms = float(
        result["elapsed_simulation_time_s"]
    ) * 1000.0

    if elapsed_ms > horizon_ms + 1e-6:
        return "timeout"

    # Pre-action failures at exactly the horizon would not
    # have been attempted by the shorter rollout.
    attempts = result.get("attempts", [])

    if attempts and result["outcome"] in (
        "unsafe_action",
        "excessive_force",
        "sensor_failure",
    ):
        last = attempts[-1]

        if (
            last["physics_steps_executed"] == 0
            and float(last["time_s"]) * 1000
            >= horizon_ms - 1e-6
        ):
            return "timeout"

    return str(result["outcome"])


def validate_extended(
    result: dict[str, Any],
    original: dict[str, Any],
) -> None:
    """Check extended physical budgets and original trace equality."""
    verify_original_prefix(original, result)

    assert result["timing"]["horizon_ms"] == 24000
    assert result["physics_steps_executed"] <= 12000
    assert result["elapsed_simulation_time_s"] <= 24.0 + 1e-8

    assert result["force_check_count"] == (
        result["physics_steps_executed"]
        + result["policy_updates_attempted"]
    )

    assert result["modified_applied_target_count"] == 0
    assert result["success"] == (result["outcome"] == "success")

    assert result["outcome"] in (
        "success",
        "timeout",
        "task_failure",
        "excessive_force",
        "unsafe_action",
        "sensor_failure",
    )

    if result["success"]:
        assert result["final_insertion_depth_m"] >= 0.010
        assert result["final_lateral_error_m"] <= 0.001
        assert result["max_sampled_force_n"] <= 50.0
        assert result["completion_time_s"] > 8.16

    assert outcome_at_horizon(result, 8160) == "timeout"


def summarize_horizons(
    primary: list[dict[str, Any]],
    recovery: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine unchanged terminal episodes with recovered timeouts."""
    recovered = {
        row["evaluation_id"]: row
        for row in recovery
    }

    assert len(recovered) == len(recovery)

    original_timeouts = {
        row["evaluation_id"]
        for row in primary
        if row["outcome"] == "timeout"
    }

    assert set(recovered) == original_timeouts

    summaries: list[dict[str, Any]] = []

    for horizon in HORIZONS_MS:
        for condition in sorted({
            row["condition"] for row in primary
        }):
            for seed in (None, 42, 43, 44):
                rows = [
                    row for row in primary
                    if row["condition"] == condition
                    and (
                        seed is None
                        or row["training_seed"] == seed
                    )
                ]

                counts: Counter[str] = Counter()
                recovery_times: list[float] = []

                for row in rows:
                    identifier = row["evaluation_id"]

                    if row["outcome"] != "timeout":
                        counts[row["outcome"]] += 1
                        continue

                    extended = recovered[identifier]

                    outcome = extended["outcomes_by_horizon"][
                        str(horizon)
                    ]

                    counts[outcome] += 1

                    if outcome == "success":
                        recovery_times.append(
                            extended["completion_time_s"] - 8.16
                        )

                assert sum(counts.values()) == len(rows)

                original_successes = sum(
                    row["success"] for row in rows
                )

                original_timeout_count = sum(
                    row["outcome"] == "timeout"
                    for row in rows
                )

                recovered_count = (
                    counts["success"] - original_successes
                )

                summaries.append({
                    "horizon_ms": horizon,
                    "condition": condition,
                    "training_seed": seed,
                    "evaluation_count": len(rows),
                    "success_count": counts["success"],
                    "success_rate": counts["success"] / len(rows),
                    "original_success_count": original_successes,
                    "original_timeout_count": original_timeout_count,
                    "recovered_timeout_count": recovered_count,
                    "timeout_recovery_rate": (
                        recovered_count / original_timeout_count
                        if original_timeout_count else None
                    ),
                    "mean_additional_recovery_time_s": (
                        mean(recovery_times)
                        if recovery_times else None
                    ),
                    "outcome_counts": dict(counts),
                })

    return summaries


def run_sensitivity(
    primary_root: Path,
    protocol_root: Path,
    previous_root: Path,
    dataset_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Rerun all primary timeouts with an isolated extended horizon."""
    primary_path = primary_root / "summary.json"

    assert sha256_file(primary_path) == PRIMARY_SHA256

    primary = json.loads(primary_path.read_text())

    protocol_path = protocol_root / "protocol.json"

    assert sha256_file(protocol_path) == primary["protocol_sha256"]

    protocol = json.loads(protocol_path.read_text())

    scenarios_path = protocol_root / "scenarios.json"

    assert sha256_file(scenarios_path) == (
        protocol["scenario_manifest_sha256"]
    )

    scenarios = {
        row["scenario_id"]: row
        for row in json.loads(scenarios_path.read_text())
    }

    fingerprint = verify_dataset_snapshot(
        dataset_root
    )["dataset_sha256"]

    assert isinstance(fingerprint, str)
    assert fingerprint == protocol["dataset_sha256"]

    freeze_path = Path("docs/bc_selected_policy.json")

    assert sha256_file(freeze_path) == (
        protocol["selected_policy_freeze_sha256"]
    )

    candidates = {
        row["candidate_id"]: row
        for row in protocol["candidates"]
        if row["representation"] == "P6_H0"
    }

    checkpoints: dict[str, Path] = {}

    for identifier, candidate in candidates.items():
        path = previous_root / candidate["checkpoint_relative_path"]

        assert sha256_file(path) == candidate["checkpoint_sha256"]

        checkpoints[identifier] = path

    selected = [
        row for row in primary["results"]
        if row["representation"] == "P6_H0"
    ]

    timeouts = [
        row for row in selected
        if row["outcome"] == "timeout"
    ]

    assert len(selected) == 3003
    assert len(timeouts) == 510
    assert sum(row["success"] for row in selected) == 2402

    runtime = BCAblationConfig(**protocol["runtime"])

    timing = replace(
        BCControlTiming(**protocol["timing"]),
        horizon_ms=24000,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    trace_dir = output_dir / "traces"
    trace_dir.mkdir(exist_ok=True)

    manifest_path = output_dir / "protocol.json"

    manifest = {
        "schema_version": 1,
        "purpose": "exploratory_post_hoc_horizon_sensitivity",
        "primary_summary_sha256": PRIMARY_SHA256,
        "primary_protocol_sha256": primary["protocol_sha256"],
        "dataset_sha256": fingerprint,
        "horizons_ms": list(HORIZONS_MS),
        "planned_extended_evaluations": len(timeouts),
        "evaluation_ids": [
            row["evaluation_id"] for row in timeouts
        ],
        "primary_results_unchanged": True,
        "candidate_selection_changed": False,
        "force_limit_n": protocol["force_limit_n"],
        "source": runtime_source_manifest(),
        "sensitivity_source_sha256": sha256_file(
            Path(__file__)
        ),
    }

    manifest_digest = payload_digest(manifest)

    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        assert not any(trace_dir.glob("*.json.gz"))
        save_json(manifest_path, manifest)

    expected_names = {
        row["evaluation_id"] + ".json.gz"
        for row in timeouts
    }

    assert not (
        {
            path.name
            for path in trace_dir.glob("*.json.gz")
        } - expected_names
    )

    records: list[dict[str, Any]] = []

    for index, row in enumerate(timeouts, start=1):
        identifier = row["evaluation_id"]

        source = (
            primary_root / "traces" / row["artifact_name"]
        )

        assert sha256_file(source) == row["artifact_sha256"]

        original_payload = read_trace(source)

        assert original_payload["identity"]["evaluation_id"] == identifier

        original = original_payload["rollout"]

        artifact = trace_dir / (identifier + ".json.gz")

        candidate = candidates[row["candidate_id"]]
        scenario = scenarios[row["scenario_id"]]

        if artifact.exists():
            payload = read_trace(artifact)

            assert payload["evaluation_id"] == identifier
            assert payload["sensitivity_protocol_sha256"] == manifest_digest
            assert payload["original_artifact_sha256"] == row["artifact_sha256"]

            result = payload["rollout"]
        else:
            result = run_ablation_rollout(
                checkpoints[row["candidate_id"]],
                fingerprint,
                runtime,
                timing,
                seed=scenario["seed"],
                max_force_n=protocol["force_limit_n"],
                randomization=randomization_from_scenario(
                    scenario
                ),
                represented_checkpoint=True,
            )

            assert result["checkpoint_sha256"] == (
                candidate["checkpoint_sha256"]
            )

            validate_extended(result, original)

            payload = {
                "evaluation_id": identifier,
                "sensitivity_protocol_sha256": manifest_digest,
                "original_artifact_sha256": row["artifact_sha256"],
                "rollout": result,
            }

            write_trace(artifact, payload)

            assert payload_digest(read_trace(artifact)) == (
                payload_digest(payload)
            )

        validate_extended(result, original)

        record = {
            key: value
            for key, value in result.items()
            if key not in ("attempts", "physics_trace")
        }

        record.update({
            "evaluation_id": identifier,
            "condition": row["condition"],
            "training_seed": row["training_seed"],
            "candidate_id": row["candidate_id"],
            "original_prefix_exact_match": True,
            "original_artifact_sha256": row["artifact_sha256"],
            "artifact_name": artifact.name,
            "artifact_sha256": sha256_file(artifact),
            "outcomes_by_horizon": {
                str(horizon): outcome_at_horizon(
                    result, horizon
                )
                for horizon in HORIZONS_MS
            },
        })

        records.append(record)

        print(
            f"[{index}/{len(timeouts)}]",
            identifier,
            "|", result["outcome"],
            "| Time:", round(
                result["elapsed_simulation_time_s"], 4
            ),
            "| Force:", result["max_sampled_force_n"],
            "| Original prefix verified",
            flush=True,
        )

        if index % 20 == 0:
            save_json(
                output_dir / "progress.json",
                {
                    "planned": len(timeouts),
                    "completed": index,
                },
            )

    assert len(records) == 510
    assert len(list(trace_dir.glob("*.json.gz"))) == 510

    summaries = summarize_horizons(selected, records)

    overall: list[dict[str, Any]] = []

    for horizon in HORIZONS_MS:
        rows = [
            row for row in summaries
            if row["horizon_ms"] == horizon
            and row["training_seed"] is None
        ]

        successes = sum(
            row["success_count"] for row in rows
        )

        counts: Counter[str] = Counter()

        for row in rows:
            counts.update(row["outcome_counts"])

        assert sum(counts.values()) == 3003

        overall.append({
            "horizon_ms": horizon,
            "success_count": successes,
            "success_rate": successes / 3003,
            "recovered_timeout_count": successes - 2402,
            "timeout_recovery_rate": (successes - 2402) / 510,
            "outcome_counts": dict(counts),
        })

    assert overall[0]["success_count"] == 2402
    assert overall[0]["outcome_counts"]["timeout"] == 510

    summary: dict[str, Any] = {
        "schema_version": 1,
        "primary_summary_sha256": PRIMARY_SHA256,
        "sensitivity_protocol_sha256": manifest_digest,
        "completed_extended_evaluations": len(records),
        "original_prefixes_verified": len(records),
        "primary_results_unchanged": True,
        "candidate_selection_changed": False,
        "overall": overall,
        "condition_summaries": summaries,
        "extended_outcomes": dict(
            Counter(row["outcome"] for row in records)
        ),
        "results": records,
        "limitations": [
            "Exploratory analysis motivated by observed held-out timeouts.",
            "Only original timeout episodes were rerun.",
            "Original terminal outcomes remain unchanged.",
            "No policy or controller tuning was performed.",
            "Longer horizons may expose additional safety failures.",
            "Results do not replace the primary frozen benchmark.",
        ],
    }

    save_json(output_dir / "summary.json", summary)

    save_json(
        output_dir / "progress.json",
        {"planned": 510, "completed": 510},
    )

    print("\n===== HORIZON SENSITIVITY RESULTS =====")

    for row in overall:
        print(
            f"{row['horizon_ms'] / 1000:.2f} s",
            "| Success:", f"{row['success_count']}/3003",
            "| Rate:", f"{row['success_rate']:.2%}",
            "| Recovered:", f"{row['recovered_timeout_count']}/510",
            "| Outcomes:", row["outcome_counts"],
        )

    print("\n===== PER-CONDITION RECOVERY =====")

    for row in summaries:
        if row["training_seed"] is not None:
            continue

        print(
            f"{row['horizon_ms'] / 1000:.2f} s",
            row["condition"],
            "| Success:",
            f"{row['success_count']}/{row['evaluation_count']}",
            "| Recovered:",
            f"{row['recovered_timeout_count']}/"
            f"{row['original_timeout_count']}",
            "| Outcomes:", row["outcome_counts"],
        )

    print("\nOriginal prefixes verified:", len(records))
    print("Extended outcomes:", summary["extended_outcomes"])
    print("Summary SHA-256:", sha256_file(output_dir / "summary.json"))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "primary-root",
        "protocol-root",
        "previous-root",
        "dataset-root",
        "output-dir",
    ):
        parser.add_argument(
            f"--{argument}",
            type=Path,
            required=True,
        )

    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    run_sensitivity(
        args.primary_root,
        args.protocol_root,
        args.previous_root,
        args.dataset_root,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
