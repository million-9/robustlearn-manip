"""Development-selected, multi-seed BC hyperparameter experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from robustlearn.bc_dataset import BCDataset
from robustlearn.bc_multiseed import (
    DATASET_FINGERPRINT,
    DEFAULT_SEEDS,
    BCExperimentSpec,
    aggregate_training_results,
    build_experiment_matrix,
    save_json,
    sha256_file,
    source_provenance,
    train_experiment,
)
from robustlearn.dataset_freeze import verify_dataset_snapshot

SELECTED_REPRESENTATIONS = (
    "P4_residual",
    "P6_residual_position_only",
)

SEARCH_SETTINGS = (
    ("H1", 1e-4, 256),
    ("H2", 1e-3, 256),
    ("H3", 3e-4, 128),
)


def build_search_matrix() -> tuple[BCExperimentSpec, ...]:
    """Change one optimization hyperparameter at a time."""
    baseline = build_experiment_matrix(
        DEFAULT_SEEDS,
        max_epochs=50,
    )

    return tuple(
        BCExperimentSpec(
            representation=spec.representation,
            training=replace(
                spec.training,
                learning_rate=learning_rate,
                batch_size=batch_size,
            ),
            search_stage=f"hyperparameter_{name}",
        )
        for spec in baseline
        if spec.representation.name in SELECTED_REPRESENTATIONS
        for name, learning_rate, batch_size in SEARCH_SETTINGS
    )


def select_reference_runs(
    training: dict[str, Any],
    development: dict[str, Any],
) -> list[dict[str, Any]]:
    """Verify the development evidence used to choose representations."""
    if training["completed_run_count"] != 21:
        raise ValueError("Incomplete representation training matrix")

    if development["completed_evaluations"] != 264:
        raise ValueError("Incomplete development benchmark")

    if training["test_split_used_for_selection"]:
        raise ValueError("Training selection used held-out test data")

    if development["held_out_test_used"]:
        raise ValueError("Development evaluation used held-out data")

    if not development["matched_initial_conditions"]:
        raise ValueError("Development conditions are not matched")

    shifted_raw = [
        row for row in development["aggregates"]
        if row["condition"] == "shifted"
        and row["runtime"] == "R0_raw"
        and row["representation"] != "historical_week12"
    ]

    if len(shifted_raw) != 7:
        raise ValueError("Incomplete representation comparison")

    ranked = sorted(
        shifted_raw,
        key=lambda row: (
            -row["success_rate"],
            row["excessive_force_count"],
            row["unsafe_action_count"],
            row["representation"],
        ),
    )

    selected = {
        row["representation"]
        for row in ranked[:2]
    }

    if selected != set(SELECTED_REPRESENTATIONS):
        raise ValueError(
            "Development evidence does not support declared search families"
        )

    references = [
        row for row in training["results"]
        if row["experiment"]["representation"]["name"]
        in SELECTED_REPRESENTATIONS
    ]

    expected = {
        (representation, seed)
        for representation in SELECTED_REPRESENTATIONS
        for seed in DEFAULT_SEEDS
    }

    actual = {
        (
            row["experiment"]["representation"]["name"],
            row["experiment"]["training"]["seed"],
        )
        for row in references
    }

    if len(references) != 6 or actual != expected:
        raise ValueError("Incomplete matched H0 reference runs")

    for row in references:
        config = row["experiment"]["training"]

        if (
            config["learning_rate"] != 3e-4
            or config["batch_size"] != 256
            or config["max_epochs"] != 50
        ):
            raise ValueError("Unexpected H0 training configuration")

        for key in ("best", "final"):
            checkpoint = Path(row[f"{key}_checkpoint"])

            if sha256_file(checkpoint) != row[f"{key}_checkpoint_sha256"]:
                raise ValueError("Reference checkpoint fingerprint mismatch")

    return references


def run_search(
    dataset_root: Path,
    training_summary: Path,
    development_summary: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Train every predeclared candidate without using the test split."""
    snapshot = verify_dataset_snapshot(dataset_root)
    fingerprint = snapshot["dataset_sha256"]

    if not isinstance(fingerprint, str):
        raise ValueError("Invalid dataset fingerprint")

    if fingerprint != DATASET_FINGERPRINT:
        raise ValueError("Unexpected frozen dataset")

    training = json.loads(training_summary.read_text())
    development = json.loads(development_summary.read_text())

    if training["dataset_sha256"] != fingerprint:
        raise ValueError("Training dataset mismatch")

    protocol = development["protocol"]

    if protocol["dataset_sha256"] != fingerprint:
        raise ValueError("Development dataset mismatch")

    if protocol["training_summary_sha256"] != sha256_file(
        training_summary
    ):
        raise ValueError("Development training-summary mismatch")

    references = select_reference_runs(
        training,
        development,
    )

    matrix = build_search_matrix()

    train = BCDataset(dataset_root, split="train")
    validation = BCDataset(dataset_root, split="validation")

    output_dir.mkdir(parents=True, exist_ok=False)

    provenance = source_provenance()
    revision = str(provenance["git_revision"])

    plan = {
        "schema_version": 1,
        "purpose": "targeted_development_hyperparameter_search",
        "dataset_sha256": fingerprint,
        "training_summary_sha256": sha256_file(training_summary),
        "development_summary_sha256": sha256_file(development_summary),
        "selected_representations": list(SELECTED_REPRESENTATIONS),
        "selection_rule": "top_two_shifted_raw_success_rates",
        "training_seeds": list(DEFAULT_SEEDS),
        "planned_new_runs": len(matrix),
        "reference_run_ids": [
            row["run_id"] for row in references
        ],
        "experiments": [asdict(spec) for spec in matrix],
        "provenance": provenance,
        "test_split_used_for_selection": False,
    }

    save_json(output_dir / "experiment-matrix.json", plan)

    records: list[dict[str, Any]] = []

    for index, spec in enumerate(matrix, start=1):
        print(
            f"[{index}/{len(matrix)}] {spec.run_id}",
            flush=True,
        )

        result = train_experiment(
            spec,
            train,
            validation,
            fingerprint,
            output_dir / "runs" / spec.run_id,
            tracking_dir=output_dir / "tracking",
            git_revision=revision,
            track_mlflow=True,
        )

        records.append(result)

        save_json(
            output_dir / "progress.json",
            {
                "planned_runs": len(matrix),
                "completed_runs": len(records),
                "results": records,
            },
        )

        print(
            "Best epoch:", result["best_epoch"],
            "| MAE:", result["validation_metrics"]["mae_rad"],
            "| RMSE:", result["validation_metrics"]["rmse_rad"],
            flush=True,
        )

    aggregates = aggregate_training_results(
        references + records
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "dataset_sha256": fingerprint,
        "plan": plan,
        "completed_new_runs": len(records),
        "reference_run_count": len(references),
        "total_comparable_runs": len(references) + len(records),
        "reference_results": references,
        "results": records,
        "aggregates": aggregates,
        "test_split_used_for_selection": False,
        "closed_loop_evaluations_completed": 0,
        "final_policy_selected": False,
    }

    save_json(output_dir / "summary.json", summary)

    print("\n===== HYPERPARAMETER VALIDATION COMPARISON =====")

    for row in aggregates:
        print(
            row["group"],
            "| MAE:", f"{row['mean_validation_mae_rad']:.9f}",
            "| Std:", f"{row['std_validation_mae_rad']:.9f}",
            "| RMSE:", f"{row['mean_validation_rmse_rad']:.9f}",
        )

    print("New runs:", len(records))
    print("H0 references:", len(references))
    print("Summary SHA-256:", sha256_file(output_dir / "summary.json"))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "dataset-root",
        "training-summary",
        "development-summary",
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

    run_search(
        args.dataset_root,
        args.training_summary,
        args.development_summary,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
