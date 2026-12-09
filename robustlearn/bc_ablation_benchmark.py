"""Reproducible matched-condition BC ablation benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from robustlearn.bc_ablation import build_ablation_variants
from robustlearn.bc_ablation_rollout import run_ablation_rollout
from robustlearn.bc_control_runtime import build_timing_variants
from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.dataset_freeze import verify_dataset_snapshot

EXPECTED_CHECKPOINT = (
    "d3497a3438e183130a66646856fc59c3bc"
    "406b4663add17b450791558f2c21b9"
)


def canonicalize(payload: Any) -> Any:
    """Compare equivalent JSON representations without tolerances."""
    return json.loads(
        json.dumps(
            payload,
            sort_keys=True,
            allow_nan=False,
        )
    )


def save_json(path: Path, payload: Any) -> str:
    """Atomically persist strict JSON and return its fingerprint."""
    encoded = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"
    )

    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(encoded)
    temporary.replace(path)

    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact_result(
    result: dict[str, Any],
) -> dict[str, Any]:
    """Exclude full traces from aggregate reports."""
    return {
        key: value
        for key, value in result.items()
        if key not in ("attempts", "physics_trace")
    }


def validate_result(
    result: dict[str, Any],
    fingerprint: str,
) -> None:
    """Verify experiment identity, budget and safety accounting."""
    assert result["checkpoint_sha256"] == EXPECTED_CHECKPOINT
    assert result["dataset_sha256"] == fingerprint
    assert result["physics_steps_executed"] <= 4080
    assert result["elapsed_simulation_time_s"] <= 8.16 + 1e-9

    assert result["force_check_count"] == (
        result["physics_steps_executed"]
        + result["policy_updates_attempted"]
    )

    if result["success"]:
        assert result["final_insertion_depth_m"] >= 0.010
        assert result["final_lateral_error_m"] <= 0.001
        assert result["max_sampled_force_n"] <= 50.0


def optional_mean(
    rows: list[dict[str, Any]],
    key: str,
) -> float | None:
    """Calculate means without replacing missing measurements."""
    values = [
        float(row[key])
        for row in rows
        if row[key] is not None
    ]

    return mean(values) if values else None


def aggregate_results(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize every episode without outcome filtering."""
    if not rows:
        raise ValueError("Cannot aggregate empty results")

    counts = Counter(row["outcome"] for row in rows)

    forces = [
        float(row["max_sampled_force_n"])
        for row in rows
        if row["max_sampled_force_n"] is not None
    ]

    aggregate = {
        "experiment_id": rows[0]["experiment_id"],
        "variant": rows[0]["variant"]["name"],
        "timing": rows[0]["timing"]["name"],
        "episode_count": len(rows),
        "outcome_counts": dict(counts),
        "success_count": counts["success"],
        "success_rate": counts["success"] / len(rows),
        "excessive_force_count": counts["excessive_force"],
        "unsafe_action_count": counts["unsafe_action"],
        "geometric_failure_count": counts["task_failure"],
        "timeout_count": counts["timeout"],
        "sensor_failure_count": counts["sensor_failure"],
        "mean_execution_time_s": optional_mean(
            rows, "elapsed_simulation_time_s"
        ),
        "mean_final_depth_m": optional_mean(
            rows, "final_insertion_depth_m"
        ),
        "mean_final_lateral_error_m": optional_mean(
            rows, "final_lateral_error_m"
        ),
        "mean_peak_force_n": mean(forces) if forces else None,
        "worst_peak_force_n": max(forces) if forces else None,
        "mean_physics_command_change_rad": optional_mean(
            rows, "mean_physics_command_change_rad"
        ),
        "mean_accepted_policy_target_change_rad": optional_mean(
            rows, "mean_accepted_policy_target_change_rad"
        ),
        "total_original_prediction_limit_violations": sum(
            row["original_prediction_limit_violation_count"]
            for row in rows
        ),
        "total_variant_prediction_limit_violations": sum(
            row["variant_prediction_limit_violation_count"]
            for row in rows
        ),
        "total_modified_targets": sum(
            row["modified_applied_target_count"]
            for row in rows
        ),
    }

    return aggregate


def run_benchmark(
    checkpoint: Path,
    dataset_root: Path,
    evidence_path: Path,
    experiment_root: Path,
    *,
    generate_nominal: bool = False,
) -> dict[str, Any]:
    """Evaluate the predeclared Week 13 experiment matrix."""
    actual_digest = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    if actual_digest != EXPECTED_CHECKPOINT:
        raise ValueError("Original checkpoint fingerprint mismatch")

    snapshot = verify_dataset_snapshot(dataset_root)
    fingerprint = snapshot["dataset_sha256"]

    if not isinstance(fingerprint, str):
        raise ValueError("Invalid dataset fingerprint type")

    evidence = json.loads(evidence_path.read_text())

    limits = tuple(
        row["training_max_displacement_rad"]
        for row in evidence["extended_analysis"][
            "first_action_displacements"
        ]
    )

    variants = build_ablation_variants(limits)
    timings = build_timing_variants()

    matrix = [
        (variants[0], timing)
        for timing in timings
    ]

    matrix.extend(
        (variant, timings[-1])
        for variant in variants[1:]
    )

    assert len(matrix) == 12

    nominal_directory = (
        experiment_root / "timed-nominal-screening"
    )

    output_directory = (
        experiment_root / "matched-condition-benchmark"
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    nominal_directory.mkdir(parents=True, exist_ok=True)

    print("===== NOMINAL REPEATABILITY =====")

    nominal_results: list[dict[str, Any]] = []

    for variant, timing in matrix:
        experiment_id = (
            f"{variant.name}__{timing.name}"
        )

        original_path = (
            nominal_directory / f"{experiment_id}.json"
        )

        if not original_path.exists():
            if not generate_nominal:
                raise FileNotFoundError(
                    f"Missing nominal reference: {original_path}. "
                    "Use --generate-nominal to create it."
                )

            reference = run_ablation_rollout(
                checkpoint,
                fingerprint,
                variant,
                timing,
                seed=2026,
                max_force_n=50.0,
            )

            validate_result(reference, fingerprint)
            save_json(original_path, reference)

        original = json.loads(original_path.read_text())

        repeated = canonicalize(
            run_ablation_rollout(
                checkpoint,
                fingerprint,
                variant,
                timing,
                seed=2026,
                max_force_n=50.0,
            )
        )

        validate_result(repeated, fingerprint)

        differences = [
            key
            for key in original.keys() | repeated.keys()
            if key not in original
            or key not in repeated
            or original[key] != repeated[key]
        ]

        assert not differences, (
            f"{experiment_id}: repeatability mismatch: "
            f"{differences}"
        )

        nominal_results.append({
            "experiment_id": experiment_id,
            "exact_repeat_match": True,
            "original_artifact_sha256": hashlib.sha256(
                original_path.read_bytes()
            ).hexdigest(),
            "result": compact_result(repeated),
        })

        print(experiment_id, "EXACT MATCH", flush=True)

    save_json(
        output_directory / "nominal-repeatability.json",
        nominal_results,
    )

    print("\n===== SHIFTED-CONDITION EVALUATIONS =====")

    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_x_offset_m=FloatRange(
            -0.00025, 0.00025
        ),
        receptacle_y_offset_m=FloatRange(
            -0.00025, 0.00025
        ),
        receptacle_yaw_offset_rad=FloatRange(
            0.0, 0.0
        ),
    )

    seeds = tuple(range(2026, 2031))

    records: list[dict[str, Any]] = []
    scenario_references: dict[int, dict[str, Any]] = {}

    expected_count = len(matrix) * len(seeds)

    for seed in seeds:
        for variant, timing in matrix:
            experiment_id = (
                f"{variant.name}__{timing.name}"
            )

            print(
                f"[{len(records) + 1}/{expected_count}] "
                f"Seed={seed} {experiment_id}",
                flush=True,
            )

            result = canonicalize(
                run_ablation_rollout(
                    checkpoint,
                    fingerprint,
                    variant,
                    timing,
                    seed=seed,
                    max_force_n=50.0,
                    randomization=randomization,
                )
            )

            validate_result(result, fingerprint)

            reference = {
                "initial_observation": result[
                    "initial_observation"
                ],
                "randomization_sample": result[
                    "randomization_sample"
                ],
            }

            if seed not in scenario_references:
                scenario_references[seed] = reference
            else:
                assert reference == scenario_references[seed], (
                    f"Unmatched initial condition: seed={seed}"
                )

            path = output_directory / (
                f"seed-{seed}__{experiment_id}.json"
            )

            digest = save_json(path, result)

            record = compact_result(result)

            record["experiment_id"] = experiment_id
            record["artifact_name"] = path.name
            record["artifact_sha256"] = digest

            records.append(record)

            save_json(
                output_directory / "progress.json",
                {
                    "expected_evaluations": expected_count,
                    "completed_evaluations": len(records),
                    "results": records,
                },
            )

            print(
                "Outcome:", result["outcome"],
                "| Time:", round(
                    result["elapsed_simulation_time_s"], 4
                ),
                "| Depth mm:", round(
                    result["final_insertion_depth_m"] * 1000, 4
                ),
                "| Force N:", result["max_sampled_force_n"],
                flush=True,
            )

    assert len(records) == 60

    unique_scenarios = {
        json.dumps(
            reference["randomization_sample"],
            sort_keys=True,
        )
        for reference in scenario_references.values()
    }

    unique_initial_observations = {
        tuple(reference["initial_observation"])
        for reference in scenario_references.values()
    }

    assert len(unique_scenarios) == len(seeds)
    assert len(unique_initial_observations) == len(seeds)

    aggregates = []

    for variant, timing in matrix:
        experiment_id = (
            f"{variant.name}__{timing.name}"
        )

        rows = [
            row for row in records
            if row["experiment_id"] == experiment_id
        ]

        assert len(rows) == len(seeds)

        aggregates.append(aggregate_results(rows))

    summary = {
        "schema_version": 1,
        "issue": 125,
        "evaluation_protocol": "physics_step_monitored_v1",
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "dataset_sha256": fingerprint,
        "seeds": list(seeds),
        "randomization": randomization.to_dict(),
        "nominal_repeat_count": len(nominal_results),
        "nominal_exact_repeat_count": len(nominal_results),
        "configuration_count": len(matrix),
        "shifted_evaluation_count": len(records),
        "unique_shifted_scenario_count": len(unique_scenarios),
        "unique_shifted_initial_observation_count": len(
            unique_initial_observations
        ),
        "common_horizon_s": 8.16,
        "force_limit_n": 50.0,
        "scenario_references": scenario_references,
        "aggregates": aggregates,
        "results": records,
        "limitations": [
            "Five distinct small-offset scenarios.",
            "Same scenarios reused across every configuration.",
            "One fixed training checkpoint.",
            "No large-scale robustness claim.",
            "No certified physical safety guarantee.",
        ],
    }

    destination = output_directory / "summary.json"

    digest = save_json(destination, summary)

    print("\n===== AGGREGATED SHIFTED RESULTS =====")

    print(
        f"{'Variant':<30}"
        f"{'Timing':<27}"
        f"{'Success':>8}"
        f"{'Force':>7}"
        f"{'Unsafe':>8}"
        f"{'Geom.':>7}"
        f"{'Time s':>10}"
    )

    for row in aggregates:
        success_text = (
            f"{row['success_count']}/{row['episode_count']}"
        )

        print(
            f"{row['variant']:<30}"
            f"{row['timing']:<27}"
            f"{success_text:>8}"
            f"{row['excessive_force_count']:>7}"
            f"{row['unsafe_action_count']:>8}"
            f"{row['geometric_failure_count']:>7}"
            f"{row['mean_execution_time_s']:>10.4f}"
        )

    print("\n===== FORCE AND GEOMETRY COMPARISON =====")

    for row in aggregates:
        print(
            f"{row['experiment_id']}: "
            f"mean_peak_force="
            f"{row['mean_peak_force_n']:.4f} N, "
            f"worst_peak_force="
            f"{row['worst_peak_force_n']:.4f} N, "
            f"mean_depth="
            f"{row['mean_final_depth_m'] * 1000:.4f} mm, "
            f"mean_lateral_error="
            f"{row['mean_final_lateral_error_m'] * 1000:.4f} mm"
        )

    print("\n===== FINAL BENCHMARK STATUS =====")

    print("Nominal exact repeats:", len(nominal_results))
    print("Shifted evaluations:", len(records))
    print("Distinct shifted scenarios:", len(unique_scenarios))

    print(
        "Distinct initial observations:",
        len(unique_initial_observations),
    )

    print("Total successes:", sum(
        row["success"] for row in records
    ))

    print("Outcome counts:", dict(Counter(
        row["outcome"] for row in records
    )))

    print("Summary:", destination)
    print("Summary SHA-256:", digest)

    canonical_summary = canonicalize(summary)

    if not isinstance(canonical_summary, dict):
        raise ValueError("Invalid canonical summary")

    return canonical_summary


def main() -> None:
    """Run the benchmark from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--checkpoint", type=Path, required=True
    )

    parser.add_argument(
        "--dataset-root", type=Path, required=True
    )

    parser.add_argument(
        "--evidence", type=Path, required=True
    )

    parser.add_argument(
        "--experiment-root", type=Path, required=True
    )

    parser.add_argument(
        "--generate-nominal",
        action="store_true",
        help="Generate missing nominal reference artifacts",
    )

    args = parser.parse_args()

    run_benchmark(
        args.checkpoint,
        args.dataset_root,
        args.evidence,
        args.experiment_root,
        generate_nominal=args.generate_nominal,
    )


if __name__ == "__main__":
    main()
