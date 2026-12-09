"""Evaluate tuned BC checkpoints on the existing development scenarios."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from robustlearn.bc_ablation import BCAblationConfig
from robustlearn.bc_ablation_rollout import run_ablation_rollout
from robustlearn.bc_control_runtime import build_timing_variants
from robustlearn.bc_development_benchmark import (
    DEVELOPMENT_SEEDS,
    aggregate_development_results,
    summarize_outcomes,
    validate_rollout,
)
from robustlearn.bc_hyperparameter_search import (
    SELECTED_REPRESENTATIONS,
    build_search_matrix,
)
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


def group_record(
    record: dict[str, Any],
    setting: str,
) -> dict[str, Any]:
    """Preserve representation identity while grouping optimization settings."""
    if setting not in ("H0", "H1", "H2", "H3"):
        raise ValueError("Invalid hyperparameter setting")

    result = dict(record)

    result["base_representation"] = record["representation"]
    result["hyperparameter_setting"] = setting
    result["representation"] = (
        f"{record['representation']}__{setting}"
    )

    return result


def run_hyperparameter_evaluation(
    search_summary: Path,
    development_summary: Path,
    dataset_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Compare every tuned candidate with its matched H0 references."""
    snapshot = verify_dataset_snapshot(dataset_root)
    fingerprint = snapshot["dataset_sha256"]

    if not isinstance(fingerprint, str):
        raise ValueError("Invalid dataset fingerprint")

    if fingerprint != DATASET_FINGERPRINT:
        raise ValueError("Unexpected frozen dataset")

    search = json.loads(search_summary.read_text())
    development = json.loads(development_summary.read_text())

    assert search["dataset_sha256"] == fingerprint
    assert development["protocol"]["dataset_sha256"] == fingerprint

    assert search["completed_new_runs"] == 18
    assert development["completed_evaluations"] == 264

    assert search["test_split_used_for_selection"] is False
    assert development["held_out_test_used"] is False
    assert development["matched_initial_conditions"]

    assert search["plan"]["development_summary_sha256"] == (
        sha256_file(development_summary)
    )

    expected_matrix = {
        spec.run_id: spec
        for spec in build_search_matrix()
    }

    candidates = search["results"]

    assert len(candidates) == 18
    assert {
        row["run_id"] for row in candidates
    } == set(expected_matrix)

    for candidate in candidates:
        spec = expected_matrix[candidate["run_id"]]

        expected = json.loads(json.dumps(asdict(spec)))

        assert candidate["experiment"] == expected
        assert candidate["checkpoint_version"] == 2

        assert sha256_file(
            Path(candidate["best_checkpoint"])
        ) == candidate["best_checkpoint_sha256"]

    protocol = development["protocol"]

    runtime_configs = protocol["runtime_configurations"]

    runtimes = tuple(
        BCAblationConfig(
            name=row["name"],
            max_target_displacement_rad=(
                None
                if row["max_target_displacement_rad"] is None
                else tuple(row["max_target_displacement_rad"])
            ),
        )
        for row in runtime_configs
    )

    assert [row.name for row in runtimes] == [
        "R0_raw",
        "R1_displacement_constrained",
    ]

    assert json.loads(
        json.dumps([asdict(row) for row in runtimes])
    ) == runtime_configs

    timing = build_timing_variants()[-1]

    assert asdict(timing) == protocol["timing"]
    assert protocol["force_limit_n"] == 50.0
    assert protocol["development_seeds"] == list(DEVELOPMENT_SEEDS)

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

    assert shifted.to_dict() == protocol["shifted_randomization"]

    scenarios = [
        ("nominal", 2026, PandaInsertionRandomizationConfig()),
        *[
            ("shifted", seed, shifted)
            for seed in DEVELOPMENT_SEEDS
        ],
    ]

    scenario_references = development["scenario_references"]

    reference_runs = {
        row["run_id"]: row
        for row in search["reference_results"]
    }

    assert len(reference_runs) == 6

    references: list[dict[str, Any]] = []

    for row in development["results"]:
        if row["run_id"] not in reference_runs:
            continue

        reference = reference_runs[row["run_id"]]

        assert row["representation"] in SELECTED_REPRESENTATIONS

        assert row["checkpoint_sha256"] == (
            reference["best_checkpoint_sha256"]
        )

        artifact = (
            development_summary.parent
            / "traces"
            / row["artifact_name"]
        )

        assert sha256_file(artifact) == row["artifact_sha256"]

        references.append(group_record(row, "H0"))

    assert len(references) == 72

    expected_count = (
        len(candidates) * len(runtimes) * len(scenarios)
    )

    assert expected_count == 216

    output_dir.mkdir(parents=True, exist_ok=False)

    trace_dir = output_dir / "traces"
    trace_dir.mkdir()

    evaluation_protocol = {
        "schema_version": 1,
        "purpose": "development_hyperparameter_comparison",
        "dataset_sha256": fingerprint,
        "search_summary_sha256": sha256_file(search_summary),
        "development_summary_sha256": sha256_file(
            development_summary
        ),
        "planned_new_evaluations": expected_count,
        "reused_reference_evaluations": len(references),
        "runtime_configurations": runtime_configs,
        "timing": asdict(timing),
        "force_limit_n": 50.0,
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "scenario_references": scenario_references,
        "held_out_test_used": False,
        "provenance": source_provenance(),
    }

    save_json(
        output_dir / "protocol.json",
        evaluation_protocol,
    )

    records: list[dict[str, Any]] = []

    for candidate in candidates:
        experiment = candidate["experiment"]
        representation = experiment["representation"]["name"]
        training_seed = experiment["training"]["seed"]

        setting = experiment["search_stage"].removeprefix(
            "hyperparameter_"
        )

        assert setting in ("H1", "H2", "H3")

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
                    candidate["best_checkpoint"],
                    fingerprint,
                    runtime,
                    timing,
                    seed=seed,
                    max_force_n=50.0,
                    randomization=randomization,
                    represented_checkpoint=True,
                )

                validate_rollout(
                    result,
                    candidate["best_checkpoint_sha256"],
                    fingerprint,
                )

                initial_reference = {
                    "initial_observation": result[
                        "initial_observation"
                    ],
                    "randomization_sample": result[
                        "randomization_sample"
                    ],
                }

                assert initial_reference == (
                    scenario_references[scenario_id]
                ), f"Unmatched scenario: {scenario_id}"

                if runtime.name == "R0_raw":
                    assert result["modified_applied_target_count"] == 0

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
                    "representation": representation,
                    "training_seed": training_seed,
                    "runtime": runtime.name,
                    "condition": condition,
                    "scenario_id": scenario_id,
                    "artifact_name": artifact.name,
                    "artifact_sha256": sha256_file(artifact),
                })

                records.append(group_record(record, setting))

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

    assert len(records) == 216

    combined = references + records

    assert len(combined) == 288
    assert len({
        row["evaluation_id"] for row in combined
    }) == 288

    aggregates = aggregate_development_results(combined)

    # Eight groups, two runtimes, two scenario conditions.
    assert len(aggregates) == 32

    for row in aggregates:
        assert row["training_seed_count"] == 3

        expected_episodes = (
            3 if row["condition"] == "nominal" else 15
        )

        assert row["evaluation_count"] == expected_episodes

    summary: dict[str, Any] = {
        "schema_version": 1,
        "protocol": evaluation_protocol,
        "completed_new_evaluations": len(records),
        "reused_reference_evaluations": len(references),
        "total_comparable_evaluations": len(combined),
        "distinct_scenarios": 6,
        "matched_initial_conditions": True,
        "new_evaluation_outcomes": summarize_outcomes(records),
        "aggregates": aggregates,
        "reference_results": references,
        "results": records,
        "held_out_test_used": False,
        "final_policy_selected": False,
    }

    save_json(output_dir / "summary.json", summary)

    for condition in ("nominal", "shifted"):
        for runtime in runtimes:
            print(f"\n===== {condition.upper()} / {runtime.name} =====")

            for row in aggregates:
                if (
                    row["condition"] != condition
                    or row["runtime"] != runtime.name
                ):
                    continue

                duration = row[
                    "mean_successful_completion_time_s"
                ]

                duration_text = (
                    "N/A" if duration is None
                    else f"{duration:.4f}"
                )

                print(
                    row["representation"],
                    "| Success:",
                    f"{row['success_count']}/{row['evaluation_count']}",
                    "| Force:", row["excessive_force_count"],
                    "| Unsafe:", row["unsafe_action_count"],
                    "| Geom:", row["geometric_failure_count"],
                    "| Timeout:", row["timeout_count"],
                    "| Mean success time:", duration_text,
                    "| Worst force:", row["worst_peak_force_n"],
                    "| Corrections:", row["total_modified_targets"],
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

    print("\nNew evaluations:", len(records))
    print("Reused references:", len(references))
    print("Comparable evaluations:", len(combined))
    print("Summary SHA-256:", sha256_file(output_dir / "summary.json"))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "search-summary",
        "development-summary",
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

    run_hyperparameter_evaluation(
        args.search_summary,
        args.development_summary,
        args.dataset_root,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
