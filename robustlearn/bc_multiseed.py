"""Reproducible representation-aware multi-seed BC experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch

from robustlearn.bc_dataset import BCDataset
from robustlearn.bc_experiment_tracking import record_bc_experiment
from robustlearn.bc_policy import BCPolicy, BCPolicyConfig
from robustlearn.bc_representation import (
    BCRepresentationConfig,
    RepresentedBCDataset,
    build_training_representations,
    fit_representation_normalization,
    make_represented_dataloader,
)
from robustlearn.bc_represented_inference import BCRepresentedInference
from robustlearn.bc_training import BCTrainingConfig, run_bc_training
from robustlearn.dataset_freeze import verify_dataset_snapshot

DEFAULT_SEEDS = (42, 43, 44)

DATASET_FINGERPRINT = (
    "eb28d409db76e18c6a8e6f6f0ccb49429"
    "f0271d4bf8a6f16881637ae0dd5db3f"
)


@dataclass(frozen=True)
class BCExperimentSpec:
    """One explicitly configured independent training run."""

    representation: BCRepresentationConfig
    training: BCTrainingConfig
    search_stage: str = "representation"

    @property
    def run_id(self) -> str:
        config = self.training

        return (
            f"{self.search_stage}__"
            f"{self.representation.name}__"
            f"seed-{config.seed}__"
            f"lr-{config.learning_rate:g}__"
            f"batch-{config.batch_size}"
        )


def build_experiment_matrix(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    *,
    max_epochs: int = 50,
) -> tuple[BCExperimentSpec, ...]:
    """Construct the predeclared representation screening matrix."""
    if len(seeds) < 3:
        raise ValueError("At least three training seeds are required")

    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct")

    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Invalid training seed")

    return tuple(
        BCExperimentSpec(
            representation=representation,
            training=BCTrainingConfig(
                learning_rate=3e-4,
                batch_size=256,
                max_epochs=max_epochs,
                loss_name="huber",
                max_grad_norm=1.0,
                patience=10,
                min_delta=1e-4,
                seed=seed,
                device="cpu",
            ),
        )
        for representation in build_training_representations()
        for seed in seeds
    )


def sha256_file(path: Path) -> str:
    """Calculate an artifact fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, payload: Any) -> None:
    """Atomically persist strict JSON."""
    content = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def source_provenance() -> dict[str, Any]:
    """Record actual source hashes, including uncommitted code."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    paths = sorted(Path("robustlearn").glob("bc_*.py"))

    paths.extend([
        Path("pyproject.toml"),
        Path("uv.lock"),
    ])

    return {
        "git_revision": revision,
        "git_status": subprocess.check_output(
            ["git", "status", "--short"],
            text=True,
        ).splitlines(),
        "source_sha256": {
            str(path): sha256_file(path)
            for path in paths
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
    }


def train_experiment(
    spec: BCExperimentSpec,
    train: BCDataset,
    validation: BCDataset,
    fingerprint: str,
    output_dir: Path,
    *,
    tracking_dir: Path,
    git_revision: str,
    track_mlflow: bool = True,
) -> dict[str, Any]:
    """Train and validate one candidate without reading the test split."""
    if train.split != "train":
        raise ValueError("Expected canonical training data")

    if validation.split != "validation":
        raise ValueError("Expected canonical validation data")

    output_dir.mkdir(parents=True, exist_ok=False)

    config = spec.training
    representation = spec.representation

    model_config = BCPolicyConfig(
        observation_dim=representation.observation_dim,
        seed=config.seed,
    )

    save_json(
        output_dir / "configuration.json",
        {
            "experiment": asdict(spec),
            "model_config": asdict(model_config),
            "dataset_sha256": fingerprint,
            "train_samples": len(train),
            "validation_samples": len(validation),
            "checkpoint_selection": "validation_loss_only",
        },
    )

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    normalization = fit_representation_normalization(
        train,
        representation,
    )

    train_view = RepresentedBCDataset(
        train,
        representation,
        normalization,
    )

    validation_view = RepresentedBCDataset(
        validation,
        representation,
        normalization,
    )

    train_loader = make_represented_dataloader(
        train_view,
        batch_size=config.batch_size,
        seed=config.seed,
    )

    validation_loader = make_represented_dataloader(
        validation_view,
        batch_size=config.batch_size,
        seed=config.seed,
    )

    model = BCPolicy(model_config)

    result = run_bc_training(
        model,
        train_loader,
        validation_loader,
        normalization,
        config,
        dataset_sha256=fingerprint,
        output_dir=output_dir,
        representation=representation,
    )

    policy = BCRepresentedInference(
        result.best_checkpoint,
        expected_dataset_sha256=fingerprint,
    )

    if policy.representation != representation:
        raise RuntimeError("Checkpoint representation mismatch")

    if policy.training_config != config:
        raise RuntimeError("Checkpoint training configuration mismatch")

    metrics: dict[str, float | int] = {
        **policy.validation_metrics(
            validation.observations,
            validation.actions,
        ),
        "samples": len(validation),
    }

    best_hash = sha256_file(result.best_checkpoint)
    final_hash = sha256_file(result.final_checkpoint)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": spec.run_id,
        "experiment": asdict(spec),
        "model_config": asdict(model_config),
        "dataset_sha256": fingerprint,
        "git_revision": git_revision,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "best_epoch": result.best_epoch,
        "epochs_completed": result.epochs_completed,
        "best_validation_loss": (
            result.history.validation_losses[result.best_epoch - 1]
        ),
        "train_losses": result.history.train_losses,
        "validation_losses": result.history.validation_losses,
        "validation_metrics": metrics,
        "best_checkpoint": str(result.best_checkpoint.resolve()),
        "final_checkpoint": str(result.final_checkpoint.resolve()),
        "best_checkpoint_sha256": best_hash,
        "final_checkpoint_sha256": final_hash,
        "checkpoint_version": policy.metadata["format_version"],
        "test_split_used_for_selection": False,
        "mlflow_run_id": None,
        "tracking_status": "pending" if track_mlflow else "disabled",
    }

    # Persist numerical results before optional tracking operations.
    save_json(output_dir / "summary.json", summary)

    if track_mlflow:
        parameters: dict[str, str | int | float | bool] = {
            "experiment_run_id": spec.run_id,
            "search_stage": spec.search_stage,
            "representation": representation.name,
            "action_mode": representation.action_mode,
            "observation_dim": representation.observation_dim,
            "observation_indices": json.dumps(
                representation.observation_indices
            ),
            "observation_std_floor": json.dumps(
                representation.observation_std_floor
            ),
            "hidden_dims": json.dumps(model_config.hidden_dims),
            "activation": model_config.activation,
            "seed": config.seed,
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "max_epochs": config.max_epochs,
            "loss": config.loss_name,
            "patience": config.patience,
            "min_delta": config.min_delta,
            "max_grad_norm": config.max_grad_norm,
            "device": config.device,
            "best_epoch": result.best_epoch,
            "epochs_completed": result.epochs_completed,
            "best_checkpoint_sha256": best_hash,
            "final_checkpoint_sha256": final_hash,
        }

        run_id = record_bc_experiment(
            tracking_dir=tracking_dir,
            experiment_name="robustlearn-week13-issue126",
            parameters=parameters,
            train_losses=result.history.train_losses,
            validation_losses=result.history.validation_losses,
            validation_metrics=metrics,
            best_checkpoint=result.best_checkpoint,
            final_checkpoint=result.final_checkpoint,
            git_revision=git_revision,
            dataset_sha256=fingerprint,
        )

        summary["mlflow_run_id"] = run_id
        summary["tracking_status"] = "completed"

        save_json(output_dir / "summary.json", summary)

    return summary


def aggregate_training_results(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize physical validation errors across independent seeds."""
    groups: dict[str, list[dict[str, Any]]] = {}

    for record in records:
        experiment = record["experiment"]

        representation = experiment["representation"]["name"]
        training = experiment["training"]
        stage = experiment["search_stage"]

        key = (
            f"{stage}__{representation}__"
            f"lr-{training['learning_rate']:g}__"
            f"batch-{training['batch_size']}"
        )

        groups.setdefault(key, []).append(record)

    aggregates = []

    for key, rows in groups.items():
        seeds = [
            row["experiment"]["training"]["seed"]
            for row in rows
        ]

        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate training seed in {key}")

        mae = [
            float(row["validation_metrics"]["mae_rad"])
            for row in rows
        ]

        rmse = [
            float(row["validation_metrics"]["rmse_rad"])
            for row in rows
        ]

        normalized_loss = [
            float(row["best_validation_loss"])
            for row in rows
        ]

        maximum_error = [
            float(
                row["validation_metrics"]["max_absolute_error_rad"]
            )
            for row in rows
        ]

        aggregates.append({
            "group": key,
            "representation": (
                rows[0]["experiment"]["representation"]["name"]
            ),
            "training_seeds": sorted(seeds),
            "run_count": len(rows),
            "mean_validation_mae_rad": mean(mae),
            "std_validation_mae_rad": (
                stdev(mae) if len(mae) > 1 else None
            ),
            "mean_validation_rmse_rad": mean(rmse),
            "std_validation_rmse_rad": (
                stdev(rmse) if len(rmse) > 1 else None
            ),
            "mean_normalized_validation_loss": mean(normalized_loss),
            "worst_max_absolute_error_rad": max(maximum_error),
            "mean_best_epoch": mean(
                row["best_epoch"] for row in rows
            ),
        })

    return sorted(
        aggregates,
        key=lambda row: row["mean_validation_mae_rad"],
    )


def run_matrix(
    dataset_root: Path,
    output_dir: Path,
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    max_epochs: int = 50,
    track_mlflow: bool = True,
) -> dict[str, Any]:
    """Execute the complete predeclared representation study."""
    snapshot = verify_dataset_snapshot(dataset_root)
    fingerprint = snapshot["dataset_sha256"]

    if not isinstance(fingerprint, str):
        raise ValueError("Invalid dataset fingerprint")

    if fingerprint != DATASET_FINGERPRINT:
        raise ValueError("Unexpected frozen dataset fingerprint")

    train = BCDataset(dataset_root, split="train")
    validation = BCDataset(dataset_root, split="validation")

    matrix = build_experiment_matrix(
        seeds,
        max_epochs=max_epochs,
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    provenance = source_provenance()
    revision = str(provenance["git_revision"])

    save_json(
        output_dir / "experiment-matrix.json",
        {
            "schema_version": 1,
            "dataset_sha256": fingerprint,
            "training_seeds": list(seeds),
            "planned_run_count": len(matrix),
            "experiments": [asdict(spec) for spec in matrix],
            "provenance": provenance,
            "selection_partition": "validation",
            "test_split_used_for_selection": False,
        },
    )

    records: list[dict[str, Any]] = []

    for index, spec in enumerate(matrix, start=1):
        print(
            f"\n[{index}/{len(matrix)}] {spec.run_id}",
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
            track_mlflow=track_mlflow,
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

        metrics = result["validation_metrics"]

        print(
            "Epochs:", result["epochs_completed"],
            "| Best epoch:", result["best_epoch"],
            "| MAE rad:", metrics["mae_rad"],
            "| RMSE rad:", metrics["rmse_rad"],
            flush=True,
        )

        print(
            "Best checkpoint SHA-256:",
            result["best_checkpoint_sha256"],
            flush=True,
        )

        print(
            "MLflow run:",
            result["mlflow_run_id"],
            flush=True,
        )

    aggregates = aggregate_training_results(records)

    summary = {
        "schema_version": 1,
        "dataset_sha256": fingerprint,
        "training_seeds": list(seeds),
        "planned_run_count": len(matrix),
        "completed_run_count": len(records),
        "representation_count": len(aggregates),
        "train_samples": len(train),
        "validation_samples": len(validation),
        "test_split_used_for_selection": False,
        "closed_loop_evaluations_completed": 0,
        "provenance": provenance,
        "aggregates": aggregates,
        "results": records,
    }

    save_json(output_dir / "summary.json", summary)

    print("\n===== PHYSICAL VALIDATION COMPARISON =====")

    print(
        f"{'Representation':<32}"
        f"{'Seeds':>6}"
        f"{'Mean MAE':>14}"
        f"{'MAE std':>14}"
        f"{'Mean RMSE':>14}"
    )

    for row in aggregates:
        print(
            f"{row['representation']:<32}"
            f"{row['run_count']:>6}"
            f"{row['mean_validation_mae_rad']:>14.8f}"
            f"{row['std_validation_mae_rad']:>14.8f}"
            f"{row['mean_validation_rmse_rad']:>14.8f}"
        )

    print("\nCompleted training runs:", len(records))
    print("Summary:", output_dir / "summary.json")

    return summary


def main() -> None:
    """Run the representation experiment matrix."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
    )

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
    )

    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    run_matrix(
        args.dataset_root,
        args.output_dir,
        seeds=tuple(args.seeds),
        max_epochs=args.max_epochs,
        track_mlflow=not args.no_mlflow,
    )


if __name__ == "__main__":
    main()
