"""Measured trajectory diagnostics for frozen BC evaluations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from robustlearn.bc_multiseed import save_json, sha256_file
from robustlearn.bc_robustness_benchmark import read_trace

PRIMARY_SHA256 = (
    "9d8f726cb902ad93da0dc246b9fb828f"
    "07b66bc9e92a13911a40bff34585d8fc"
)

RECOVERY_SHA256 = (
    "2bca26ab8cb8d7e11c487e21fab893add"
    "25993755f99b80475544d30c19e1357"
)

TARGET_DEPTH_M = 0.010
TARGET_LATERAL_M = 0.001

FINAL_WINDOW_S = 1.0

# Diagnostic thresholds, not task acceptance thresholds.
STALL_DISPLACEMENT_M = 0.0001
REVERSAL_DEADBAND_M = 0.00001
OSCILLATION_MIN_REVERSALS = 4
OSCILLATION_MIN_RANGE_M = 0.0001


def direction_reversals(
    values: list[float],
    deadband: float = REVERSAL_DEADBAND_M,
) -> int:
    """Count sign changes among consecutive significant increments."""
    if deadband <= 0.0:
        raise ValueError("Deadband must be positive")

    if len(values) < 3:
        return 0

    differences = np.diff(
        np.asarray(values, dtype=np.float64)
    )

    significant = differences[
        np.abs(differences) >= deadband
    ]

    signs = np.sign(significant)

    return int(
        np.count_nonzero(signs[1:] != signs[:-1])
    )


def normalized_feature_metrics(
    attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize only the features actually supplied to the policy."""
    samples: list[list[float]] = []
    times: list[float] = []

    for attempt in attempts:
        prediction = attempt["prediction"]

        if prediction is None:
            continue

        values = prediction[
            "variant_normalized_observation"
        ]

        if len(values) != 10:
            raise ValueError("Expected ten P6 policy features")

        samples.append(values)
        times.append(float(attempt["time_s"]))

    if not samples:
        return {
            "normalized_sample_count": 0,
            "initial_max_abs_z": None,
            "final_max_abs_z": None,
            "peak_abs_z": None,
            "peak_abs_z_feature_index": None,
            "peak_abs_z_time_s": None,
            "mean_feature_fraction_above_3": None,
        }

    array = np.abs(
        np.asarray(samples, dtype=np.float64)
    )

    if not np.isfinite(array).all():
        raise ValueError("Nonfinite normalized policy inputs")

    flat_index = int(np.argmax(array))

    sample_index, feature_index = np.unravel_index(
        flat_index,
        array.shape,
    )

    return {
        "normalized_sample_count": len(samples),
        "initial_max_abs_z": float(array[0].max()),
        "final_max_abs_z": float(array[-1].max()),
        "peak_abs_z": float(array.max()),
        "peak_abs_z_feature_index": int(feature_index),
        "peak_abs_z_time_s": times[int(sample_index)],
        "mean_feature_fraction_above_3": float(
            np.mean(array > 3.0)
        ),
    }


def trajectory_metrics(
    result: dict[str, Any],
    initial_lateral_error_m: float,
) -> dict[str, Any]:
    """Measure task-space progress without inferring physical causes."""
    trace = result["physics_trace"]

    if not trace:
        raise ValueError("Expected nonempty P6 trajectory")

    time = np.asarray(
        [0.0, *[row["time_s"] for row in trace]],
        dtype=np.float64,
    )

    depth = np.asarray(
        [
            result["initial_insertion_depth_m"],
            *[row["insertion_depth_m"] for row in trace],
        ],
        dtype=np.float64,
    )

    lateral = np.asarray(
        [
            initial_lateral_error_m,
            *[row["lateral_error_m"] for row in trace],
        ],
        dtype=np.float64,
    )

    if not all(
        np.isfinite(values).all()
        for values in (time, depth, lateral)
    ):
        raise ValueError("Nonfinite trajectory")

    if not np.all(np.diff(time) > 0):
        raise ValueError("Nonmonotonic trajectory timestamps")

    assert depth[-1] == result["final_insertion_depth_m"]
    assert lateral[-1] == result["final_lateral_error_m"]

    duration = float(time[-1])
    window_start = max(0.0, duration - FINAL_WINDOW_S)

    # Interpolate the window boundary rather than rounding it.
    start_depth = float(np.interp(window_start, time, depth))
    start_lateral = float(
        np.interp(window_start, time, lateral)
    )

    mask = time > window_start

    window_depth = np.concatenate(
        ([start_depth], depth[mask])
    )

    window_lateral = np.concatenate(
        ([start_lateral], lateral[mask])
    )

    window_duration = duration - window_start

    net_depth = float(depth[-1] - start_depth)

    net_lateral = float(lateral[-1] - start_lateral)

    depth_range = float(np.ptp(window_depth))
    lateral_range = float(np.ptp(window_lateral))

    # Sample reversals at 20 ms resolution, not raw solver frequency.
    sample_times = np.linspace(
        window_start,
        duration,
        max(2, round(window_duration / 0.020) + 1),
    )

    sampled_depth = np.interp(
        sample_times, time, depth
    ).tolist()

    sampled_lateral = np.interp(
        sample_times, time, lateral
    ).tolist()

    depth_reversals = direction_reversals(sampled_depth)

    lateral_reversals = direction_reversals(
        sampled_lateral
    )

    stalled = (
        depth_range < STALL_DISPLACEMENT_M
        and lateral_range < STALL_DISPLACEMENT_M
    )

    oscillatory = (
        (
            depth_reversals >= OSCILLATION_MIN_REVERSALS
            and depth_range >= OSCILLATION_MIN_RANGE_M
        )
        or (
            lateral_reversals >= OSCILLATION_MIN_REVERSALS
            and lateral_range >= OSCILLATION_MIN_RANGE_M
        )
    )

    if result["outcome"] != "timeout":
        timeout_pattern = None
    elif oscillatory:
        timeout_pattern = "oscillation_proxy"
    elif stalled:
        timeout_pattern = "stalled_proxy"
    elif net_depth >= STALL_DISPLACEMENT_M:
        timeout_pattern = "positive_axial_progress"
    elif net_depth <= -STALL_DISPLACEMENT_M:
        timeout_pattern = "axial_regression"
    elif net_lateral <= -STALL_DISPLACEMENT_M:
        timeout_pattern = "lateral_improvement"
    else:
        timeout_pattern = "other_unresolved"

    metrics: dict[str, Any] = {
        "outcome": result["outcome"],
        "success": result["success"],
        "duration_s": duration,
        "initial_depth_m": float(depth[0]),
        "final_depth_m": float(depth[-1]),
        "maximum_depth_m": float(depth.max()),
        "remaining_depth_error_m": max(
            0.0, TARGET_DEPTH_M - float(depth[-1])
        ),
        "depth_regression_m": float(
            depth.max() - depth[-1]
        ),
        "initial_lateral_error_m": float(lateral[0]),
        "final_lateral_error_m": float(lateral[-1]),
        "maximum_lateral_error_m": float(lateral.max()),
        "lateral_error_change_m": float(
            lateral[-1] - lateral[0]
        ),
        "remaining_lateral_excess_m": max(
            0.0, float(lateral[-1]) - TARGET_LATERAL_M
        ),
        "final_window_duration_s": window_duration,
        "final_window_depth_change_m": net_depth,
        "final_window_lateral_change_m": net_lateral,
        "final_window_depth_range_m": depth_range,
        "final_window_lateral_range_m": lateral_range,
        "final_window_axial_velocity_m_s": (
            net_depth / window_duration
        ),
        "final_window_depth_reversals": depth_reversals,
        "final_window_lateral_reversals": lateral_reversals,
        "stalled_proxy": stalled,
        "oscillation_proxy": oscillatory,
        "timeout_pattern": timeout_pattern,
        "peak_wrist_force_n": result["max_sampled_force_n"],
    }

    metrics.update(
        normalized_feature_metrics(result["attempts"])
    )

    return metrics


def summarize_group(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate trajectory measurements for one outcome group."""
    if not rows:
        raise ValueError("Empty trajectory group")

    def metric_median(key: str) -> float | None:
        values = [
            float(row[key])
            for row in rows
            if row[key] is not None
        ]

        return median(values) if values else None

    return {
        "count": len(rows),
        "outcome_counts": dict(
            Counter(row["outcome"] for row in rows)
        ),
        "timeout_pattern_counts": dict(
            Counter(
                row["timeout_pattern"]
                for row in rows
                if row["timeout_pattern"] is not None
            )
        ),
        "median_final_depth_m": metric_median(
            "final_depth_m"
        ),
        "median_remaining_depth_error_m": metric_median(
            "remaining_depth_error_m"
        ),
        "median_final_lateral_error_m": metric_median(
            "final_lateral_error_m"
        ),
        "median_final_axial_velocity_m_s": metric_median(
            "final_window_axial_velocity_m_s"
        ),
        "median_peak_abs_z": metric_median(
            "peak_abs_z"
        ),
        "median_peak_wrist_force_n": metric_median(
            "peak_wrist_force_n"
        ),
        "worst_peak_wrist_force_n": max(
            row["peak_wrist_force_n"]
            for row in rows
        ),
    }


def run_analysis(
    primary_root: Path,
    recovery_root: Path,
    protocol_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Verify recorded artifacts and extract task-space diagnostics."""
    primary_path = primary_root / "summary.json"
    recovery_path = recovery_root / "summary.json"

    assert sha256_file(primary_path) == PRIMARY_SHA256
    assert sha256_file(recovery_path) == RECOVERY_SHA256

    primary = json.loads(primary_path.read_text())
    recovery = json.loads(recovery_path.read_text())

    protocol_path = protocol_root / "protocol.json"

    assert sha256_file(protocol_path) == (
        primary["protocol_sha256"]
    )

    protocol = json.loads(protocol_path.read_text())

    scenarios_path = protocol_root / "scenarios.json"

    assert sha256_file(scenarios_path) == (
        protocol["scenario_manifest_sha256"]
    )

    scenarios = {
        row["scenario_id"]: row
        for row in json.loads(scenarios_path.read_text())
    }

    primary_rows = [
        row for row in primary["results"]
        if row["representation"] == "P6_H0"
    ]

    assert len(primary_rows) == 3003
    assert len(recovery["results"]) == 510

    originals = {
        row["evaluation_id"]: row
        for row in primary_rows
    }

    assert len(originals) == 3003

    output_dir.mkdir(parents=True, exist_ok=False)

    records: list[dict[str, Any]] = []

    sources = (
        ("primary", primary_root, primary_rows),
        ("extended", recovery_root, recovery["results"]),
    )

    for stage, root, source_rows in sources:
        print(
            f"===== ANALYSE {stage.upper()} =====",
            flush=True,
        )

        for index, row in enumerate(source_rows, start=1):
            identifier = row["evaluation_id"]

            original = originals[identifier]

            scenario = scenarios[original["scenario_id"]]

            artifact = root / "traces" / row["artifact_name"]

            assert sha256_file(artifact) == (
                row["artifact_sha256"]
            )

            payload = read_trace(artifact)

            if stage == "primary":
                assert payload["identity"]["evaluation_id"] == (
                    identifier
                )
            else:
                assert payload["evaluation_id"] == identifier

            result = payload["rollout"]

            assert result["outcome"] == row["outcome"]

            assert result["checkpoint_sha256"] == (
                original["checkpoint_sha256"]
            )

            assert result["initial_observation"] == (
                scenario["initial_reference"]["initial_observation"]
            )

            metrics = trajectory_metrics(
                result,
                scenario["initial_reference"][
                    "initial_lateral_error_m"
                ],
            )

            metrics.update({
                "stage": stage,
                "evaluation_id": identifier,
                "scenario_id": original["scenario_id"],
                "condition": original["condition"],
                "training_seed": original["training_seed"],
                "original_outcome": original["outcome"],
                "artifact_name": artifact.name,
                "artifact_sha256": row["artifact_sha256"],
            })

            records.append(metrics)

            if index % 100 == 0 or index == len(source_rows):
                print(
                    f"[{index}/{len(source_rows)}] "
                    f"{stage} traces analysed",
                    flush=True,
                )

    assert len(records) == 3513

    assert len({
        (row["stage"], row["evaluation_id"])
        for row in records
    }) == 3513

    groups: list[dict[str, Any]] = []

    for stage in ("primary", "extended"):
        stage_rows = [
            row for row in records
            if row["stage"] == stage
        ]

        for condition in sorted({
            row["condition"] for row in stage_rows
        }):
            condition_rows = [
                row for row in stage_rows
                if row["condition"] == condition
            ]

            for outcome in sorted({
                row["outcome"] for row in condition_rows
            }):
                outcome_rows = [
                    row for row in condition_rows
                    if row["outcome"] == outcome
                ]

                group = summarize_group(outcome_rows)

                group.update({
                    "stage": stage,
                    "condition": condition,
                    "outcome": outcome,
                })

                groups.append(group)

    primary_timeouts = [
        row for row in records
        if row["stage"] == "primary"
        and row["outcome"] == "timeout"
    ]

    persistent_timeouts = [
        row for row in records
        if row["stage"] == "extended"
        and row["outcome"] == "timeout"
    ]

    assert len(primary_timeouts) == 510
    assert len(persistent_timeouts) == 195

    delayed_successes = [
        row for row in records
        if row["stage"] == "extended"
        and row["outcome"] == "success"
    ]

    delayed_geometry = [
        row for row in records
        if row["stage"] == "extended"
        and row["outcome"] == "task_failure"
    ]

    assert len(delayed_successes) == 263
    assert len(delayed_geometry) == 52

    extended_by_id = {
        row["evaluation_id"]: row
        for row in records
        if row["stage"] == "extended"
    }

    transitions: dict[str, Counter[str]] = {}

    for original in primary_timeouts:
        extended = extended_by_id[original["evaluation_id"]]

        pattern = str(original["timeout_pattern"])

        transitions.setdefault(
            pattern, Counter()
        )[extended["outcome"]] += 1

    # Deterministic representative examples, without selecting best cases.
    examples: list[dict[str, Any]] = []

    for group in groups:
        rows = [
            row for row in records
            if row["stage"] == group["stage"]
            and row["condition"] == group["condition"]
            and row["outcome"] == group["outcome"]
        ]

        centre = median(
            row["final_depth_m"] for row in rows
        )

        representative = min(
            rows,
            key=lambda row: (
                abs(row["final_depth_m"] - centre),
                row["evaluation_id"],
            ),
        )

        examples.append(representative)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "primary_summary_sha256": PRIMARY_SHA256,
        "recovery_summary_sha256": RECOVERY_SHA256,
        "analysed_trajectories": len(records),
        "new_simulation_runs": 0,
        "diagnostic_thresholds": {
            "final_window_s": FINAL_WINDOW_S,
            "stall_displacement_m": STALL_DISPLACEMENT_M,
            "reversal_deadband_m": REVERSAL_DEADBAND_M,
            "oscillation_min_reversals": OSCILLATION_MIN_REVERSALS,
            "oscillation_min_range_m": OSCILLATION_MIN_RANGE_M,
        },
        "primary_timeout_summary": summarize_group(
            primary_timeouts
        ),
        "persistent_timeout_summary": summarize_group(
            persistent_timeouts
        ),
        "delayed_success_summary": summarize_group(
            delayed_successes
        ),
        "delayed_geometry_summary": summarize_group(
            delayed_geometry
        ),
        "timeout_pattern_transitions": {
            key: dict(value)
            for key, value in sorted(transitions.items())
        },
        "groups": groups,
        "representative_examples": examples,
        "records": records,
        "limitations": [
            "Timeout patterns are heuristic diagnostic proxies.",
            "Scalar lateral-error reversals are not joint oscillation proof.",
            "Wrist forces do not identify individual contact pairs.",
            "Normalized inputs measure distribution shift proxies.",
            "Goal errors are not expert-action imitation errors.",
            "Diagnostic thresholds were chosen after primary evaluation.",
            "No new model selection or training was performed.",
        ],
    }

    save_json(output_dir / "summary.json", summary)

    print("\n===== PRIMARY TIMEOUT PATTERNS =====")

    print(json.dumps(
        summary["primary_timeout_summary"],
        indent=2,
    ))

    print("\n===== PERSISTENT TIMEOUT PATTERNS =====")

    print(json.dumps(
        summary["persistent_timeout_summary"],
        indent=2,
    ))

    print("\n===== DELAYED SUCCESS DIAGNOSTICS =====")

    print(json.dumps(
        summary["delayed_success_summary"],
        indent=2,
    ))

    print("\n===== DELAYED GEOMETRIC FAILURE DIAGNOSTICS =====")

    print(json.dumps(
        summary["delayed_geometry_summary"],
        indent=2,
    ))

    print("\n===== TIMEOUT PATTERN TRANSITIONS =====")

    print(json.dumps(
        summary["timeout_pattern_transitions"],
        indent=2,
    ))

    print("\n===== PER-CONDITION FAILURE DIAGNOSTICS =====")

    for group in groups:
        if group["outcome"] == "success":
            continue

        print(
            group["stage"],
            group["condition"],
            group["outcome"],
            "| Count:", group["count"],
            "| Median final depth mm:",
            group["median_final_depth_m"] * 1000,
            "| Median final lateral mm:",
            group["median_final_lateral_error_m"] * 1000,
            "| Patterns:",
            group["timeout_pattern_counts"],
        )

    print("\nAnalysed trajectories:", len(records))
    print("New simulation runs: 0")
    print("Summary SHA-256:", sha256_file(
        output_dir / "summary.json"
    ))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "primary-root",
        "recovery-root",
        "protocol-root",
        "output-dir",
    ):
        parser.add_argument(
            f"--{argument}",
            type=Path,
            required=True,
        )

    args = parser.parse_args()

    run_analysis(
        args.primary_root,
        args.recovery_root,
        args.protocol_root,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
