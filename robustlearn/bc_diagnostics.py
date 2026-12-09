"""Read-only BC observation distribution and prediction diagnostics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robustlearn.bc_dataset import (
    ACTION_DIM,
    OBSERVATION_DIM,
    BCDataset,
    BCNormalization,
)
from robustlearn.bc_inference import BCInference
from robustlearn.dataset_freeze import verify_dataset_snapshot

FEATURE_NAMES = (
    *(f"joint_position_{i}" for i in range(1, 8)),
    *(f"joint_velocity_{i}" for i in range(1, 8)),
    "relative_position_x",
    "relative_position_y",
    "relative_position_z",
    "wrist_force_x",
    "wrist_force_y",
    "wrist_force_z",
    "wrist_torque_x",
    "wrist_torque_y",
    "wrist_torque_z",
)

FEATURE_UNITS = (
    *("rad" for _ in range(7)),
    *("rad/s" for _ in range(7)),
    *("m" for _ in range(3)),
    *("N" for _ in range(3)),
    *("Nm" for _ in range(3)),
)

FEATURE_GROUPS = {
    "joint_position": slice(0, 7),
    "joint_velocity": slice(7, 14),
    "relative_position": slice(14, 17),
    "wrist_force": slice(17, 20),
    "wrist_torque": slice(20, 23),
    "wrist_wrench": slice(17, 23),
}


def validate_observations(values: torch.Tensor) -> None:
    """Validate a nonempty matrix of finite observations."""
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != OBSERVATION_DIM
    ):
        raise ValueError("Invalid observation matrix")

    if not bool(torch.isfinite(values).all()):
        raise ValueError("Nonfinite observations")


def feature_statistics(
    observations: torch.Tensor,
) -> list[dict[str, Any]]:
    """Calculate physical-unit feature distributions."""
    validate_observations(observations)

    values = observations.to(torch.float64)
    means = values.mean(dim=0)
    stds = values.std(dim=0, unbiased=False)
    minima = values.min(dim=0).values
    maxima = values.max(dim=0).values

    quantiles = torch.quantile(
        values,
        torch.tensor(
            [0.01, 0.5, 0.99],
            dtype=torch.float64,
        ),
        dim=0,
    )

    return [
        {
            "index": i,
            "feature": FEATURE_NAMES[i],
            "unit": FEATURE_UNITS[i],
            "sample_count": values.shape[0],
            "mean": float(means[i]),
            "population_std": float(stds[i]),
            "minimum": float(minima[i]),
            "maximum": float(maxima[i]),
            "p01": float(quantiles[0, i]),
            "median": float(quantiles[1, i]),
            "p99": float(quantiles[2, i]),
        }
        for i in range(OBSERVATION_DIM)
    ]


def feature_deviations(
    observation: torch.Tensor,
    normalization: BCNormalization,
    statistics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare one observation against the training distribution."""
    if observation.shape != (OBSERVATION_DIM,):
        raise ValueError("Invalid observation shape")

    validate_observations(observation.unsqueeze(0))

    if len(statistics) != OBSERVATION_DIM:
        raise ValueError("Invalid feature statistics")

    normalized = normalization.normalize_observation(observation)

    if not bool(torch.isfinite(normalized).all()):
        raise ValueError("Nonfinite normalized observation")

    rows: list[dict[str, Any]] = []

    for i, stats in enumerate(statistics):
        value = float(observation[i])
        center = float(normalization.observation_mean[i])
        scale = float(normalization.observation_std[i])

        rows.append({
            **stats,
            "observation": value,
            "checkpoint_mean": center,
            "checkpoint_scale": scale,
            "physical_deviation": value - center,
            "z_score": float(normalized[i]),
            "absolute_z_score": abs(float(normalized[i])),
            "outside_training_range": (
                value < stats["minimum"]
                or value > stats["maximum"]
            ),
            "outside_central_98_percent": (
                value < stats["p01"]
                or value > stats["p99"]
            ),
        })

    return rows


def joint_limit_diagnostics(
    targets: list[float],
    lower: list[float],
    upper: list[float],
) -> list[dict[str, Any]]:
    """Measure target-limit violations without applying any action."""
    values = np.asarray(targets, dtype=np.float64)
    lows = np.asarray(lower, dtype=np.float64)
    highs = np.asarray(upper, dtype=np.float64)

    if any(
        item.shape != (ACTION_DIM,)
        for item in (values, lows, highs)
    ):
        raise ValueError("Invalid action dimensions")

    if not all(
        np.all(np.isfinite(item))
        for item in (values, lows, highs)
    ):
        raise ValueError("Nonfinite action or limits")

    if np.any(lows > highs):
        raise ValueError("Invalid joint limits")

    return [
        {
            "joint": i + 1,
            "target_rad": float(values[i]),
            "lower_limit_rad": float(lows[i]),
            "upper_limit_rad": float(highs[i]),
            "violation_rad": float(max(
                lows[i] - values[i],
                values[i] - highs[i],
                0.0,
            )),
            "within_limits": bool(
                lows[i] <= values[i] <= highs[i]
            ),
        }
        for i in range(ACTION_DIM)
    ]


def extract_policy_inputs(
    episode: dict[str, Any],
) -> list[dict[str, Any]]:
    """Preserve pre-action observations and rejected predictions."""
    records: list[dict[str, Any]] = []
    previous_time = 0.0

    for row in episode["trajectory"]:
        records.append({
            "step": row["step"],
            "observation_time_s": previous_time,
            "accepted": True,
            "observation": row["observation"],
            "policy_targets_rad": row["policy_targets_rad"],
        })

        previous_time = float(row["time_s"])

    rejected = episode.get("rejected_action")

    if rejected is not None:
        records.append({
            "step": rejected["step"],
            "observation_time_s": previous_time,
            "accepted": False,
            "observation": rejected["observation"],
            "policy_targets_rad": rejected["policy_targets_rad"],
        })

    if not records:
        raise ValueError("No recorded policy inputs")

    return records


def feature_group_sensitivity(
    policy: BCInference,
    observation: torch.Tensor,
) -> list[dict[str, Any]]:
    """Replace feature groups with training means for offline inference."""
    baseline = policy.predict(observation.numpy())
    rows: list[dict[str, Any]] = []

    for group, indices in FEATURE_GROUPS.items():
        modified = observation.clone()

        modified[indices] = (
            policy.normalization.observation_mean[indices]
        )

        prediction = policy.predict(modified.numpy())
        difference = (
            prediction.astype(np.float64)
            - baseline.astype(np.float64)
        )

        rows.append({
            "feature_group": group,
            "intervention": "replace_group_with_training_mean",
            "baseline_targets_rad": baseline.tolist(),
            "modified_targets_rad": prediction.tolist(),
            "target_change_rad": difference.tolist(),
            "joint_6_target_rad": float(prediction[5]),
            "joint_6_change_rad": float(difference[5]),
        })

    return rows


def run_diagnostics(
    checkpoint: Path,
    dataset_root: Path,
    episode: dict[str, Any],
) -> dict[str, Any]:
    """Diagnose recorded policy inputs using verified frozen data."""
    snapshot = verify_dataset_snapshot(dataset_root)
    fingerprint = snapshot["dataset_sha256"]

    if not isinstance(fingerprint, str):
        raise ValueError("Invalid dataset fingerprint")

    if episode["dataset_sha256"] != fingerprint:
        raise ValueError("Rollout dataset fingerprint mismatch")

    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    if episode["checkpoint_sha256"] != digest:
        raise ValueError("Rollout checkpoint fingerprint mismatch")

    dataset = BCDataset(dataset_root, split="train")
    policy = BCInference(
        checkpoint,
        expected_dataset_sha256=fingerprint,
    )

    fitted = BCNormalization.fit(dataset)
    normalization = policy.normalization

    for name in (
        "observation_mean",
        "observation_std",
        "action_mean",
        "action_std",
    ):
        if not torch.equal(
            getattr(fitted, name),
            getattr(normalization, name),
        ):
            raise ValueError(
                f"Checkpoint normalization mismatch: {name}"
            )

    stats = feature_statistics(dataset.observations)

    initial_indices = [
        index
        for index, metadata in enumerate(dataset.metadata)
        if metadata.frame_index == 0
    ]

    if not initial_indices:
        raise ValueError("No initial demonstration frames")

    initial_stats = feature_statistics(
        dataset.observations[initial_indices]
    )

    training_z = normalization.normalize_observation(
        dataset.observations
    )

    training_z_max = training_z.abs().max(dim=0).values

    records = extract_policy_inputs(episode)
    diagnostics: list[dict[str, Any]] = []

    for record in records:
        observation = torch.tensor(
            record["observation"],
            dtype=torch.float32,
        )

        prediction = policy.predict(observation.numpy())

        if not np.array_equal(
            prediction,
            np.asarray(
                record["policy_targets_rad"],
                dtype=np.float32,
            ),
        ):
            raise ValueError(
                "Recorded policy prediction was not reproduced"
            )

        features = feature_deviations(
            observation,
            normalization,
            stats,
        )

        for index, row in enumerate(features):
            row["training_max_absolute_z"] = float(
                training_z_max[index]
            )

            row["outside_initial_demo_range"] = (
                row["observation"] < initial_stats[index]["minimum"]
                or row["observation"] > initial_stats[index]["maximum"]
            )

        groups: dict[str, Any] = {}

        for name, indices in FEATURE_GROUPS.items():
            selected = features[indices]

            groups[name] = {
                "maximum_absolute_z": max(
                    row["absolute_z_score"] for row in selected
                ),
                "outside_training_range_count": sum(
                    row["outside_training_range"]
                    for row in selected
                ),
            }

        rejected = episode.get("rejected_action")
        limits = None

        if rejected is not None:
            limits = joint_limit_diagnostics(
                prediction.tolist(),
                rejected["joint_lower_limits_rad"],
                rejected["joint_upper_limits_rad"],
            )

        diagnostics.append({
            **record,
            "prediction_reproduced": True,
            "maximum_absolute_z": max(
                row["absolute_z_score"] for row in features
            ),
            "outside_training_range_count": sum(
                row["outside_training_range"] for row in features
            ),
            "outside_initial_demo_range_count": sum(
                row["outside_initial_demo_range"] for row in features
            ),
            "target_displacement_rad": (
                prediction - observation[:ACTION_DIM].numpy()
            ).tolist(),
            "features": features,
            "feature_groups": groups,
            "joint_limits": limits,
            "offline_sensitivity": feature_group_sensitivity(
                policy,
                observation,
            ),
        })

    return {
        "schema_version": 1,
        "checkpoint_sha256": digest,
        "dataset_sha256": fingerprint,
        "seed": episode["seed"],
        "outcome": episode["outcome"],
        "training_sample_count": len(dataset),
        "initial_demo_sample_count": len(initial_indices),
        "checkpoint_normalization_exact_match": True,
        "training_statistics": stats,
        "initial_demonstration_statistics": initial_stats,
        "policy_inputs": diagnostics,
        "limitations": [
            "Sensitivity interventions are offline only.",
            "Feature replacements may create nonphysical observations.",
            "Sensitivity is not proof of closed-loop causality.",
            "Feature groups overlap and effects are not additive.",
            "Sensor-frame equivalence requires provenance evidence.",
            "One executed transition cannot establish long-horizon error growth.",
        ],
    }


def write_diagnostics(
    result: dict[str, Any],
    output_dir: Path,
) -> None:
    """Persist complete JSON and tabular feature time series."""
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "observation_diagnostics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    rows = [
        {
            "step": record["step"],
            "observation_time_s": record["observation_time_s"],
            "accepted": record["accepted"],
            **feature,
        }
        for record in result["policy_inputs"]
        for feature in record["features"]
    ]

    with (output_dir / "feature_time_series.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    sensitivity_rows = [
        {
            "step": record["step"],
            "observation_time_s": record["observation_time_s"],
            **row,
        }
        for record in result["policy_inputs"]
        for row in record["offline_sensitivity"]
    ]

    with (output_dir / "feature_group_sensitivity.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(sensitivity_rows[0]),
        )
        writer.writeheader()
        writer.writerows(sensitivity_rows)


def main() -> None:
    """Run read-only diagnostics on a recorded rollout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    episode = json.loads(args.rollout.read_text(encoding="utf-8"))

    result = run_diagnostics(
        args.checkpoint,
        args.dataset_root,
        episode,
    )

    write_diagnostics(result, args.output_dir)

    print("Training samples:", result["training_sample_count"])
    print("Initial demo samples:", result["initial_demo_sample_count"])
    print("Checkpoint normalization exact match: True")

    for record in result["policy_inputs"]:
        print(
            f"\nStep {record['step']} | "
            f"observation t={record['observation_time_s']:.3f}s | "
            f"accepted={record['accepted']}"
        )

        print("Maximum absolute z:", record["maximum_absolute_z"])
        print(
            "Outside training range:",
            record["outside_training_range_count"],
        )
        print(
            "Outside initial demo range:",
            record["outside_initial_demo_range_count"],
        )

        for row in sorted(
            record["features"],
            key=lambda item: item["absolute_z_score"],
            reverse=True,
        )[:8]:
            print(
                f"  {row['feature']:<24} "
                f"z={row['z_score']:>11.3f} "
                f"scale={row['checkpoint_scale']:.6g}"
            )

        print("Offline group sensitivity — joint 6:")

        for row in record["offline_sensitivity"]:
            print(
                f"  {row['feature_group']:<24} "
                f"target={row['joint_6_target_rad']:>10.5f} "
                f"change={row['joint_6_change_rad']:>10.5f}"
            )

    print("\nDiagnostic artifacts:", args.output_dir)


if __name__ == "__main__":
    main()
