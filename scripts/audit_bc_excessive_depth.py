"""Exploratory excessive-depth audit of recorded BC trajectories."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from robustlearn.bc_multiseed import save_json, sha256_file
from robustlearn.bc_robustness_benchmark import read_trace

ROOT = Path(sys.argv[1])

primary_root = ROOT / "held-out-benchmark"
recovery_root = ROOT / "horizon-sensitivity"
analysis_root = ROOT / "trajectory-analysis"
output = ROOT / "excessive-depth-audit"

primary = json.loads(
    (primary_root / "summary.json").read_text()
)

recovery = json.loads(
    (recovery_root / "summary.json").read_text()
)

analysis = json.loads(
    (analysis_root / "summary.json").read_text()
)

primary_rows = [
    row for row in primary["results"]
    if row["representation"] == "P6_H0"
]

extended_rows = recovery["results"]

assert len(primary_rows) == 3003
assert len(extended_rows) == 510

thresholds_mm = (10, 15, 20, 30, 50, 60)

feature_names = [
    "joint1_position",
    "joint2_position",
    "joint3_position",
    "joint4_position",
    "joint5_position",
    "joint6_position",
    "joint7_position",
    "relative_position_x",
    "relative_position_y",
    "relative_position_z",
]

records = []

for stage, source, rows in (
    ("primary", primary_root, primary_rows),
    ("extended", recovery_root, extended_rows),
):
    print(f"\n===== AUDIT {stage.upper()} =====", flush=True)

    for index, row in enumerate(rows, start=1):
        path = source / "traces" / row["artifact_name"]

        assert sha256_file(path) == row["artifact_sha256"]

        payload = read_trace(path)
        result = payload["rollout"]

        identity = (
            payload["identity"]["evaluation_id"]
            if stage == "primary"
            else payload["evaluation_id"]
        )

        assert identity == row["evaluation_id"]
        assert result["outcome"] == row["outcome"]

        trace = result["physics_trace"]

        assert trace

        time = np.asarray([
            entry["time_s"] for entry in trace
        ], dtype=np.float64)

        depth = np.asarray([
            entry["insertion_depth_m"] for entry in trace
        ], dtype=np.float64)

        lateral = np.asarray([
            entry["lateral_error_m"] for entry in trace
        ], dtype=np.float64)

        force = np.asarray([
            entry["wrist_force_n"] for entry in trace
        ], dtype=np.float64)

        assert all(
            np.isfinite(values).all()
            for values in (time, depth, lateral, force)
        )

        assert np.all(np.diff(time) > 0)

        assert np.isclose(
            depth[-1],
            result["final_insertion_depth_m"],
            rtol=0,
            atol=1e-12,
        )

        assert np.isclose(
            lateral[-1],
            result["final_lateral_error_m"],
            rtol=0,
            atol=1e-12,
        )

        target_indices = np.flatnonzero(depth >= 0.010)

        after_target = depth >= 0.010

        misaligned_after_target = (
            after_target & (lateral > 0.001)
        )

        if len(target_indices):
            first = int(target_indices[0])

            first_target_time = float(time[first])

            time_after_first_target = float(
                time[-1] - time[first]
            )

            force_after_target = float(
                force[first:].max()
            )

            force_before_target = (
                float(force[:first].max())
                if first else None
            )

            lateral_at_first_target = float(
                lateral[first]
            )

            minimum_lateral_after_target = float(
                lateral[first:].min()
            )
        else:
            first_target_time = None
            time_after_first_target = None
            force_after_target = None
            force_before_target = float(force.max())
            lateral_at_first_target = None
            minimum_lateral_after_target = None

        normalized = [
            entry["prediction"][
                "variant_normalized_observation"
            ]
            for entry in result["attempts"]
            if entry["prediction"] is not None
        ]

        if normalized:
            values = np.asarray(
                normalized, dtype=np.float64
            )

            assert values.shape[1] == 10
            assert np.isfinite(values).all()

            absolute = np.abs(values)

            peak_by_feature = absolute.max(axis=0)

            peak_index = int(
                np.argmax(peak_by_feature)
            )

            peak_feature = feature_names[peak_index]

            peak_abs_z = float(
                peak_by_feature[peak_index]
            )

            feature_peaks = {
                name: float(value)
                for name, value in zip(
                    feature_names,
                    peak_by_feature,
                    strict=True,
                )
            }
        else:
            peak_feature = None
            peak_abs_z = None
            feature_peaks = None

        records.append({
            "stage": stage,
            "evaluation_id": identity,
            "condition": row["condition"],
            "training_seed": row["training_seed"],
            "outcome": result["outcome"],
            "success": result["success"],
            "maximum_depth_mm": float(depth.max() * 1000),
            "final_depth_mm": float(depth[-1] * 1000),
            "final_lateral_error_mm": float(
                lateral[-1] * 1000
            ),
            "first_target_time_s": first_target_time,
            "time_after_first_target_s": (
                time_after_first_target
            ),
            "lateral_at_first_target_mm": (
                None
                if lateral_at_first_target is None
                else lateral_at_first_target * 1000
            ),
            "minimum_lateral_after_target_mm": (
                None
                if minimum_lateral_after_target is None
                else minimum_lateral_after_target * 1000
            ),
            "misaligned_after_target_samples": int(
                np.count_nonzero(misaligned_after_target)
            ),
            "misaligned_after_target_sample_duration_s": (
                float(
                    np.count_nonzero(misaligned_after_target)
                    * 0.002
                )
            ),
            "peak_force_before_target_n": force_before_target,
            "peak_force_after_target_n": force_after_target,
            "peak_sampled_force_n": result[
                "max_sampled_force_n"
            ],
            "peak_abs_z": peak_abs_z,
            "dominant_normalized_feature": peak_feature,
            "feature_peak_abs_z": feature_peaks,
            "depth_thresholds_exceeded": {
                str(threshold): bool(
                    np.any(depth > threshold / 1000)
                )
                for threshold in thresholds_mm
            },
            "artifact_sha256": row["artifact_sha256"],
        })

        if index % 100 == 0 or index == len(rows):
            print(
                f"[{index}/{len(rows)}] "
                f"{stage} trajectories audited",
                flush=True,
            )

assert len(records) == 3513

assert len({
    (row["stage"], row["evaluation_id"])
    for row in records
}) == 3513


def summarize(rows):
    assert rows

    def med(key):
        values = [
            row[key] for row in rows
            if row[key] is not None
        ]

        return median(values) if values else None

    return {
        "count": len(rows),
        "outcomes": dict(
            Counter(row["outcome"] for row in rows)
        ),
        "depth_exceedance_counts": {
            str(threshold): sum(
                row["depth_thresholds_exceeded"][
                    str(threshold)
                ]
                for row in rows
            )
            for threshold in thresholds_mm
        },
        "reached_target_depth": sum(
            row["first_target_time_s"] is not None
            for row in rows
        ),
        "median_final_depth_mm": med("final_depth_mm"),
        "median_final_lateral_error_mm": med(
            "final_lateral_error_mm"
        ),
        "maximum_achieved_depth_mm": max(
            row["maximum_depth_mm"]
            for row in rows
        ),
        "median_time_after_first_target_s": med(
            "time_after_first_target_s"
        ),
        "median_misaligned_after_target_duration_s": med(
            "misaligned_after_target_sample_duration_s"
        ),
        "median_peak_force_before_target_n": med(
            "peak_force_before_target_n"
        ),
        "median_peak_force_after_target_n": med(
            "peak_force_after_target_n"
        ),
        "dominant_feature_counts": dict(
            Counter(
                row["dominant_normalized_feature"]
                for row in rows
                if row["dominant_normalized_feature"] is not None
            )
        ),
    }


groups = []

for stage in ("primary", "extended"):
    stage_rows = [
        row for row in records
        if row["stage"] == stage
    ]

    for outcome in sorted({
        row["outcome"] for row in stage_rows
    }):
        selected = [
            row for row in stage_rows
            if row["outcome"] == outcome
        ]

        groups.append({
            "stage": stage,
            "outcome": outcome,
            **summarize(selected),
        })

persistent = [
    row for row in records
    if row["stage"] == "extended"
    and row["outcome"] == "timeout"
]

assert len(persistent) == 195

persistent_by_seed = {}

for seed in (42, 43, 44):
    rows = [
        row for row in persistent
        if row["training_seed"] == seed
    ]

    if rows:
        persistent_by_seed[str(seed)] = summarize(rows)

persistent_by_condition = {}

for condition in sorted({
    row["condition"] for row in persistent
}):
    persistent_by_condition[condition] = summarize([
        row for row in persistent
        if row["condition"] == condition
    ])

assert sum(
    row["count"] for row in persistent_by_seed.values()
) == 195

worst = sorted(
    persistent,
    key=lambda row: (
        -row["maximum_depth_mm"],
        row["evaluation_id"],
    ),
)[:10]

summary = {
    "schema_version": 1,
    "purpose": "exploratory_excessive_depth_audit",
    "primary_summary_sha256": sha256_file(
        primary_root / "summary.json"
    ),
    "recovery_summary_sha256": sha256_file(
        recovery_root / "summary.json"
    ),
    "trajectory_analysis_sha256": sha256_file(
        analysis_root / "summary.json"
    ),
    "analysed_trajectories": len(records),
    "new_simulation_runs": 0,
    "depth_thresholds_mm": list(thresholds_mm),
    "groups": groups,
    "persistent_timeout_summary": summarize(persistent),
    "persistent_by_seed": persistent_by_seed,
    "persistent_by_condition": persistent_by_condition,
    "worst_depth_examples": worst,
    "records": records,
    "limitations": [
        "Depth thresholds are exploratory diagnostics.",
        "No original termination outcomes were changed.",
        "Axial depth does not prove shaft alignment.",
        "Wrist force is not an individual contact force.",
        "Sample duration is a discrete-time approximation.",
        "Group medians may describe different episodes.",
        "No maximum safe insertion depth is established.",
    ],
}

save_json(output / "summary.json", summary)

print("\n===== DEPTH EXCEEDANCE SUMMARY =====")

for row in groups:
    print(
        row["stage"],
        row["outcome"],
        "| Count:", row["count"],
        "| Depth exceedances:",
        row["depth_exceedance_counts"],
        "| Maximum mm:",
        round(row["maximum_achieved_depth_mm"], 4),
    )

print("\n===== PERSISTENT TIMEOUT DIAGNOSTICS =====")

print(json.dumps(
    summary["persistent_timeout_summary"],
    indent=2,
))

print("\n===== PERSISTENT TIMEOUTS BY TRAINING SEED =====")

for seed, row in persistent_by_seed.items():
    print(
        "Seed:", seed,
        "| Count:", row["count"],
        "| Depth exceedances:",
        row["depth_exceedance_counts"],
        "| Dominant features:",
        row["dominant_feature_counts"],
    )

print("\n===== WORST DEPTH EXAMPLES =====")

for row in worst:
    print(
        row["evaluation_id"],
        "| Maximum depth mm:",
        round(row["maximum_depth_mm"], 4),
        "| Final lateral error mm:",
        round(row["final_lateral_error_mm"], 4),
        "| Peak force N:",
        round(row["peak_sampled_force_n"], 4),
        "| Dominant feature:",
        row["dominant_normalized_feature"],
    )

print("\nAnalysed trajectories:", len(records))
print("New simulation runs: 0")
print("Summary SHA-256:", sha256_file(
    output / "summary.json"
))
