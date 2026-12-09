"""Matched development evaluation of independently trained BC policies."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import torch

from robustlearn.bc_ablation import BCAblationConfig
from robustlearn.bc_ablation_rollout import run_ablation_rollout
from robustlearn.bc_control_runtime import build_timing_variants
from robustlearn.bc_multiseed import (
    DATASET_FINGERPRINT,
    save_json,
    sha256_file,
    source_provenance,
)
from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.dataset_freeze import verify_dataset_snapshot

HISTORICAL_SHA256 = (
    "d3497a3438e183130a66646856fc59c3bc"
    "406b4663add17b450791558f2c21b9"
)

DEVELOPMENT_SEEDS = (2026, 2027, 2028, 2029, 2030)


def optional_mean(
    rows: list[dict[str, Any]],
    key: str,
) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if row[key] is not None
    ]

    return mean(values) if values else None


def summarize_outcomes(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize all outcomes, including unsuccessful episodes."""
    if not rows:
        raise ValueError("Cannot summarize empty evaluation group")

    counts = Counter(row["outcome"] for row in rows)

    successes = [
        row for row in rows
        if row["success"]
    ]

    forces = [
        float(row["max_sampled_force_n"])
        for row in rows
        if row["max_sampled_force_n"] is not None
    ]

    return {
        "evaluation_count": len(rows),
        "success_count": len(successes),
        "success_rate": len(successes) / len(rows),
        "outcome_counts": dict(counts),
        "excessive_force_count": counts["excessive_force"],
        "unsafe_action_count": counts["unsafe_action"],
        "sensor_failure_count": counts["sensor_failure"],
        "geometric_failure_count": counts["task_failure"],
        "timeout_count": counts["timeout"],
        "mean_successful_completion_time_s": optional_mean(
            successes, "completion_time_s"
        ),
        "mean_execution_time_s": optional_mean(
            rows, "elapsed_simulation_time_s"
        ),
        "mean_peak_force_n": mean(forces) if forces else None,
        "worst_peak_force_n": max(forces) if forces else None,
        "mean_final_depth_m": optional_mean(
            rows, "final_insertion_depth_m"
        ),
        "mean_final_lateral_error_m": optional_mean(
            rows, "final_lateral_error_m"
        ),
        "mean_physics_command_change_rad": optional_mean(
            rows, "mean_physics_command_change_rad"
        ),
        "total_modified_targets": sum(
            row["modified_applied_target_count"]
            for row in rows
        ),
        "total_executed_updates": sum(
            row["policy_updates_executed"]
            for row in rows
        ),
        "total_raw_limit_violations": sum(
            row["original_prediction_limit_violation_count"]
            for row in rows
        ),
    }


def aggregate_development_results(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate by representation, runtime and training seed."""
    groups: dict[
        tuple[str, str, str],
        list[dict[str, Any]],
    ] = {}

    for row in records:
        key = (
            row["representation"],
            row["runtime"],
            row["condition"],
        )

        groups.setdefault(key, []).append(row)

    aggregates = []

    for key, rows in groups.items():
        representation, runtime, condition = key

        result = summarize_outcomes(rows)

        seed_groups: dict[str, list[dict[str, Any]]] = {}

        for row in rows:
            seed_key = str(row["training_seed"])

            seed_groups.setdefault(
                seed_key, []
            ).append(row)

        seed_results = {
            seed: summarize_outcomes(seed_rows)
            for seed, seed_rows in sorted(seed_groups.items())
        }

        rates = [
            float(summary["success_rate"])
            for summary in seed_results.values()
        ]

        result.update({
            "representation": representation,
            "runtime": runtime,
            "condition": condition,
            "training_seed_count": len(seed_groups),
            "per_training_seed": seed_results,
            "mean_seed_success_rate": mean(rates),
            "std_seed_success_rate": (
                stdev(rates) if len(rates) > 1 else None
            ),
        })

        aggregates.append(result)

    return sorted(
        aggregates,
        key=lambda row: (
            row["condition"],
            row["runtime"],
            row["representation"],
        ),
    )


def validate_rollout(
    result: dict[str, Any],
    expected_hash: str,
    fingerprint: str,
) -> None:
    """Check identity, physical budget and declared success criteria."""
    assert result["checkpoint_sha256"] == expected_hash
    assert result["dataset_sha256"] == fingerprint
    assert result["physics_steps_executed"] <= 4080
    assert result["elapsed_simulation_time_s"] <= 8.16 + 1e-9

    assert result["force_check_count"] == (
        result["physics_steps_executed"]
        + result["policy_updates_attempted"]
    )

    assert result["success"] == (
        result["outcome"] == "success"
    )

    if result["success"]:
        assert result["final_insertion_depth_m"] >= 0.010
        assert result["final_lateral_error_m"] <= 0.001
        assert result["max_sampled_force_n"] <= 50.0


def run_development_benchmark(
    training_summary: Path,
    historical_checkpoint: Path,
    dataset_root: Path,
    evidence_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate every validation-selected model under matched conditions."""
    snapshot = verify_dataset_snapshot(dataset_root)
    fingerprint = snapshot["dataset_sha256"]

    if not isinstance(fingerprint, str):
        raise ValueError("Invalid dataset fingerprint")

    if fingerprint != DATASET_FINGERPRINT:
        raise ValueError("Unexpected frozen dataset")

    if sha256_file(historical_checkpoint) != HISTORICAL_SHA256:
        raise ValueError("Historical checkpoint fingerprint mismatch")

    training = json.loads(training_summary.read_text())

    assert training["dataset_sha256"] == fingerprint
    assert training["completed_run_count"] == 21
    assert training["test_split_used_for_selection"] is False

    candidates: list[dict[str, Any]] = [{
        "run_id": "historical_week12",
        "representation": "historical_week12",
        "training_seed": 42,
        "checkpoint": str(historical_checkpoint.resolve()),
        "checkpoint_sha256": HISTORICAL_SHA256,
        "represented_checkpoint": False,
    }]

    for row in training["results"]:
        path = Path(row["best_checkpoint"])

        assert sha256_file(path) == row["best_checkpoint_sha256"]
        assert row["checkpoint_version"] == 2

        candidates.append({
            "run_id": row["run_id"],
            "representation": (
                row["experiment"]["representation"]["name"]
            ),
            "training_seed": row["experiment"]["training"]["seed"],
            "checkpoint": str(path.resolve()),
            "checkpoint_sha256": row["best_checkpoint_sha256"],
            "represented_checkpoint": True,
        })

    assert len(candidates) == 22
    assert len({row["run_id"] for row in candidates}) == 22

    evidence = json.loads(evidence_path.read_text())

    limits = tuple(
        row["training_max_displacement_rad"]
        for row in evidence["extended_analysis"][
            "first_action_displacements"
        ]
    )

    runtimes = (
        BCAblationConfig(name="R0_raw"),
        BCAblationConfig(
            name="R1_displacement_constrained",
            max_target_displacement_rad=limits,
        ),
    )

    timing = build_timing_variants()[-1]

    shifted = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_x_offset_m=FloatRange(
            -0.00025, 0.00025
        ),
        receptacle_y_offset_m=FloatRange(
            -0.00025, 0.00025
        ),
        receptacle_yaw_offset_rad=FloatRange(0.0, 0.0),
    )

    scenarios = [
        ("nominal", 2026, PandaInsertionRandomizationConfig()),
        *[
            ("shifted", seed, shifted)
            for seed in DEVELOPMENT_SEEDS
        ],
    ]

    expected_count = (
        len(candidates) * len(runtimes) * len(scenarios)
    )

    assert expected_count == 264

    output_dir.mkdir(parents=True, exist_ok=False)

    trace_dir = output_dir / "traces"
    trace_dir.mkdir()

    protocol = {
        "schema_version": 1,
        "purpose": "development_model_selection",
        "dataset_sha256": fingerprint,
        "training_summary_sha256": sha256_file(training_summary),
        "candidates": candidates,
        "runtime_configurations": [
            asdict(runtime) for runtime in runtimes
        ],
        "timing": asdict(timing),
        "force_limit_n": 50.0,
        "shifted_randomization": shifted.to_dict(),
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "planned_evaluations": expected_count,
        "held_out_test_used": False,
        "provenance": source_provenance(),
    }

    save_json(output_dir / "protocol.json", protocol)

    records: list[dict[str, Any]] = []
    scenario_references: dict[str, dict[str, Any]] = {}

    for candidate in candidates:
        for runtime in runtimes:
            for condition, seed, randomization in scenarios:
                scenario_id = f"{condition}-{seed}"

                identifier = (
                    f"{candidate['run_id']}__"
                    f"{runtime.name}__{scenario_id}"
                )

                print(
                    f"[{len(records) + 1}/{expected_count}] "
                    f"{identifier}",
                    flush=True,
                )

                result = run_ablation_rollout(
                    candidate["checkpoint"],
                    fingerprint,
                    runtime,
                    timing,
                    seed=seed,
                    max_force_n=50.0,
                    randomization=randomization,
                    represented_checkpoint=(
                        candidate["represented_checkpoint"]
                    ),
                )

                validate_rollout(
                    result,
                    candidate["checkpoint_sha256"],
                    fingerprint,
                )

                if runtime.name == "R0_raw":
                    assert result["modified_applied_target_count"] == 0

                reference = {
                    "initial_observation": result[
                        "initial_observation"
                    ],
                    "randomization_sample": result[
                        "randomization_sample"
                    ],
                }

                previous = scenario_references.setdefault(
                    scenario_id, reference
                )

                assert previous == reference, (
                    f"Unmatched scenario: {scenario_id}"
                )

                artifact = trace_dir / f"{identifier}.json"

                save_json(artifact, result)

                record = {
                    key: value
                    for key, value in result.items()
                    if key not in ("attempts", "physics_trace")
                }

                record.update({
                    "evaluation_id": identifier,
                    "run_id": candidate["run_id"],
                    "representation": candidate["representation"],
                    "training_seed": candidate["training_seed"],
                    "runtime": runtime.name,
                    "condition": condition,
                    "scenario_id": scenario_id,
                    "artifact_name": artifact.name,
                    "artifact_sha256": sha256_file(artifact),
                })

                records.append(record)

                save_json(
                    output_dir / "progress.json",
                    {
                        "planned_evaluations": expected_count,
                        "completed_evaluations": len(records),
                        "results": records,
                    },
                )

                print(
                    "Outcome:", result["outcome"],
                    "| Time:", round(
                        result["elapsed_simulation_time_s"], 4
                    ),
                    "| Force:", result["max_sampled_force_n"],
                    "| Corrections:",
                    result["modified_applied_target_count"],
                    flush=True,
                )

    assert len(records) == expected_count
    assert len(scenario_references) == 6

    unique_initial_observations = {
        tuple(row["initial_observation"])
        for row in scenario_references.values()
    }

    assert len(unique_initial_observations) == 6

    aggregates = aggregate_development_results(records)

    raw = [
        row for row in records
        if row["runtime"] == "R0_raw"
    ]

    constrained = [
        row for row in records
        if row["runtime"] == "R1_displacement_constrained"
    ]

    assert len(raw) == len(constrained) == 132

    summary: dict[str, Any] = {
        "schema_version": 1,
        "protocol": protocol,
        "completed_evaluations": len(records),
        "distinct_scenarios": len(scenario_references),
        "distinct_initial_observations": len(
            unique_initial_observations
        ),
        "matched_initial_conditions": True,
        "scenario_references": scenario_references,
        "overall": summarize_outcomes(records),
        "raw": summarize_outcomes(raw),
        "constrained": summarize_outcomes(constrained),
        "aggregates": aggregates,
        "results": records,
        "held_out_test_used": False,
        "final_policy_selected": False,
    }

    save_json(output_dir / "summary.json", summary)

    print("\n===== DEVELOPMENT BENCHMARK RESULTS =====")

    for condition in ("nominal", "shifted"):
        for runtime in runtimes:
            print(f"\n{condition.upper()} / {runtime.name}")

            print(
                f"{'Representation':<32}"
                f"{'Success':>9}"
                f"{'Force':>7}"
                f"{'Unsafe':>8}"
                f"{'Geom':>7}"
                f"{'Timeout':>9}"
                f"{'Time s':>10}"
                f"{'Peak N':>10}"
            )

            for row in aggregates:
                if (
                    row["condition"] != condition
                    or row["runtime"] != runtime.name
                ):
                    continue

                success = (
                    f"{row['success_count']}/"
                    f"{row['evaluation_count']}"
                )

                duration = row[
                    "mean_successful_completion_time_s"
                ]

                duration_text = (
                    "N/A" if duration is None
                    else f"{duration:.4f}"
                )

                peak = row["worst_peak_force_n"]

                peak_text = (
                    "N/A" if peak is None
                    else f"{peak:.3f}"
                )

                print(
                    f"{row['representation']:<32}"
                    f"{success:>9}"
                    f"{row['excessive_force_count']:>7}"
                    f"{row['unsafe_action_count']:>8}"
                    f"{row['geometric_failure_count']:>7}"
                    f"{row['timeout_count']:>9}"
                    f"{duration_text:>10}"
                    f"{peak_text:>10}"
                )

    print("\n===== SHIFTED SUCCESS BY TRAINING SEED =====")

    for row in aggregates:
        if row["condition"] != "shifted":
            continue

        seed_text = ", ".join(
            f"{seed}: {record['success_count']}/"
            f"{record['evaluation_count']}"
            for seed, record in row["per_training_seed"].items()
        )

        print(
            row["representation"],
            row["runtime"],
            seed_text,
        )

    print("\n===== FINAL BENCHMARK STATUS =====")

    print("Completed evaluations:", len(records))
    print("Distinct scenarios:", len(scenario_references))
    print("Raw successes:", summary["raw"]["success_count"])
    print("Constrained successes:", summary["constrained"]["success_count"])
    print("All outcomes:", summary["overall"]["outcome_counts"])
    print("Summary:", output_dir / "summary.json")
    print("Summary SHA-256:", sha256_file(output_dir / "summary.json"))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "training-summary",
        "historical-checkpoint",
        "dataset-root",
        "evidence",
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

    run_development_benchmark(
        args.training_summary,
        args.historical_checkpoint,
        args.dataset_root,
        args.evidence,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
