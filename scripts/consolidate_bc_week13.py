"""Consolidate verified Week 13 benchmark evidence for publication."""

import argparse
import json
from collections import Counter
from pathlib import Path

from robustlearn.bc_multiseed import save_json, sha256_file

EXPECTED_HASHES = {
    "held-out-benchmark/summary.json": (
        "9d8f726cb902ad93da0dc246b9fb828f"
        "07b66bc9e92a13911a40bff34585d8fc"
    ),
    "horizon-sensitivity/summary.json": (
        "2bca26ab8cb8d7e11c487e21fab893add"
        "25993755f99b80475544d30c19e1357"
    ),
    "trajectory-analysis/summary.json": (
        "9e63361c3bc87691a57b73032aad3e7d7"
        "d1c43a9195846555a754b6613fb3f12"
    ),
    "excessive-depth-audit/summary.json": (
        "54ccb132e31769382adf1bb81be265530"
        "01e8fb70ff6c9f7708f7432d433d16f"
    ),
    "frozen-protocol/protocol.json": (
        "3ef6f39eebae803ffaedeff8d3e23fc521"
        "a6b186573d077fbc7da5a67bd2a93c"
    ),
    "frozen-protocol/scenarios.json": (
        "9a3ebeef30e3a92b3c620ebcdb8f0c6d"
        "82145c09b80d7b7c1eff5ee05052c775"
    ),
    "physical-feasibility-audit.json": (
        "ce8af37b6d6bb510268142f3400bb27503"
        "d20aac2aef265053cc243049aac475"
    ),
}

FIGURE_MANIFEST_SHA256 = (
    "0dfacecee0688f7bcb4403b2f8c00af6a"
    "8db3b15878cb6d753f0171d4178ae27"
)


def load(path):
    return json.loads(path.read_text())


def verified_load(path, expected):
    actual = sha256_file(path)

    if actual != expected:
        raise ValueError(f"Fingerprint mismatch: {path}")

    return load(path)


def without_records(summary):
    return {
        key: value
        for key, value in summary.items()
        if key not in ("results", "records")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    root = args.experiment_root

    assert not args.output.exists()

    sources = {
        name: verified_load(root / name, expected)
        for name, expected in EXPECTED_HASHES.items()
    }

    primary = sources["held-out-benchmark/summary.json"]
    recovery = sources["horizon-sensitivity/summary.json"]
    trajectory = sources["trajectory-analysis/summary.json"]
    depth = sources["excessive-depth-audit/summary.json"]
    protocol = sources["frozen-protocol/protocol.json"]
    scenarios = sources["frozen-protocol/scenarios.json"]
    physical = sources["physical-feasibility-audit.json"]

    assert len(scenarios) == 1001
    assert len(primary["results"]) == 4004
    assert len(recovery["results"]) == 510
    assert len(trajectory["records"]) == 3513
    assert len(depth["records"]) == 3513

    assert primary["all_initial_conditions_matched"]
    assert primary["all_training_seeds_retained"]
    assert primary["candidate_selection_changed"] is False
    assert recovery["primary_results_unchanged"]
    assert recovery["original_prefixes_verified"] == 510

    assert primary["clean_success_target_met_descriptively"]
    assert primary["randomized_reference_gate_passed"]

    assert sha256_file(
        Path("docs/bc_robustness_scenarios.json")
    ) == EXPECTED_HASHES["frozen-protocol/scenarios.json"]

    assert sha256_file(
        Path("docs/bc_robustness_protocol.json")
    ) == EXPECTED_HASHES["frozen-protocol/protocol.json"]

    figure_root = Path("docs/figures/week13")

    figures = verified_load(
        figure_root / "manifest.json",
        FIGURE_MANIFEST_SHA256,
    )

    assert figures["figure_count"] == 8

    for name, expected in figures["files"].items():
        assert sha256_file(figure_root / name) == expected

    print("All source summaries and figures verified.", flush=True)

    primary_by_id = {
        row["evaluation_id"]: row
        for row in primary["results"]
    }

    recovery_by_id = {
        row["evaluation_id"]: row
        for row in recovery["results"]
    }

    assert len(primary_by_id) == 4004
    assert len(recovery_by_id) == 510

    original_timeouts = {
        row["evaluation_id"]
        for row in primary["results"]
        if row["representation"] == "P6_H0"
        and row["outcome"] == "timeout"
    }

    assert set(recovery_by_id) == original_timeouts

    index = []

    for stage, directory, rows in (
        ("primary", "held-out-benchmark", primary["results"]),
        ("extended", "horizon-sensitivity", recovery["results"]),
    ):
        for number, row in enumerate(rows, start=1):
            identifier = row["evaluation_id"]
            original = primary_by_id[identifier]

            artifact = (
                root / directory / "traces" / row["artifact_name"]
            )

            assert sha256_file(artifact) == row["artifact_sha256"]

            assert row["checkpoint_sha256"] == (
                original["checkpoint_sha256"]
            )

            entry = {
                "stage": stage,
                "evaluation_id": identifier,
                "scenario_id": original["scenario_id"],
                "condition": original["condition"],
                "candidate_id": original["candidate_id"],
                "training_seed": original["training_seed"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "artifact_relative_path": str(
                    artifact.relative_to(root)
                ),
                "artifact_sha256": row["artifact_sha256"],
                "outcome": row["outcome"],
                "success": row["success"],
                "elapsed_simulation_time_s": (
                    row["elapsed_simulation_time_s"]
                ),
                "completion_time_s": row["completion_time_s"],
                "maximum_insertion_depth_m": (
                    row["maximum_insertion_depth_m"]
                ),
                "final_insertion_depth_m": (
                    row["final_insertion_depth_m"]
                ),
                "final_lateral_error_m": (
                    row["final_lateral_error_m"]
                ),
                "max_sampled_force_n": row["max_sampled_force_n"],
            }

            if stage == "extended":
                assert row["original_prefix_exact_match"]
                assert row["original_artifact_sha256"] == (
                    original["artifact_sha256"]
                )

                entry["original_prefix_exact_match"] = True
                entry["outcomes_by_horizon"] = (
                    row["outcomes_by_horizon"]
                )

            index.append(entry)

            if number % 250 == 0 or number == len(rows):
                print(
                    f"[{number}/{len(rows)}] "
                    f"{stage} trace fingerprints verified",
                    flush=True,
                )

    assert len(index) == 4514

    assert len({
        (row["stage"], row["evaluation_id"])
        for row in index
    }) == 4514

    primary_counts = Counter(
        row["outcome"]
        for row in primary["results"]
    )

    assert primary_counts == {
        "success": 2402,
        "excessive_force": 1001,
        "task_failure": 91,
        "timeout": 510,
    }

    extended_counts = Counter(
        row["outcome"]
        for row in recovery["results"]
    )

    assert extended_counts == {
        "success": 263,
        "task_failure": 52,
        "timeout": 195,
    }

    assert depth["persistent_timeout_summary"][
        "depth_exceedance_counts"
    ]["50"] == 150

    source_files = [
        Path("robustlearn/bc_robustness_protocol.py"),
        Path("robustlearn/bc_robustness_benchmark.py"),
        Path("robustlearn/bc_horizon_sensitivity.py"),
        Path("robustlearn/bc_trajectory_analysis.py"),
        Path("scripts/audit_bc_excessive_depth.py"),
        Path("scripts/plot_bc_week13.py"),
        Path(__file__),
    ]

    evidence = {
        "schema_version": 1,
        "issue": 127,
        "milestone": "Week 13 Behavior Cloning",
        "dataset_sha256": protocol["dataset_sha256"],
        "physical_scenarios": 1001,
        "primary_evaluations": 4004,
        "supplementary_evaluations": 510,
        "total_executed_rollouts": 4514,
        "analysed_p6_trajectories": 3513,
        "all_trace_fingerprints_verified": True,
        "candidate_selection_changed": False,
        "primary_protocol_unchanged": True,
        "source_artifact_sha256": EXPECTED_HASHES,
        "frozen_protocol": protocol,
        "primary_benchmark": without_records(primary),
        "horizon_sensitivity": without_records(recovery),
        "trajectory_analysis": without_records(trajectory),
        "excessive_depth_audit": without_records(depth),
        "physical_feasibility": {
            "scenario_count": physical["scenario_count"],
            "learned_policy_evaluations": (
                physical["learned_policy_evaluations"]
            ),
            "all_resets_exact": all(
                row["reset_exact_match"]
                for row in physical["results"]
            ),
            "passive_stop_count": sum(
                row["passive_stop_reason"] is not None
                for row in physical["results"]
            ),
        },
        "figure_manifest": figures,
        "figure_manifest_sha256": FIGURE_MANIFEST_SHA256,
        "prior_evidence": {
            "selected_policy_sha256": sha256_file(
                Path("docs/bc_selected_policy.json")
            ),
            "multiseed_evidence_sha256": sha256_file(
                Path("docs/bc_multiseed_evidence.json")
            ),
            "ablation_evidence_sha256": sha256_file(
                Path("docs/bc_ablation_evidence.json")
            ),
            "observation_shift_evidence_sha256": sha256_file(
                Path("docs/bc_observation_shift_evidence.json")
            ),
        },
        "publication_source_sha256": {
            str(path): sha256_file(path)
            for path in source_files
        },
        "evaluation_index": index,
        "limitations": [
            "The primary benchmark uses an 8.16 second horizon.",
            "The 24 second extension is exploratory and post hoc.",
            "The same physical scenarios are shared across checkpoints.",
            "The 510 extended rollouts repeat primary timeout episodes.",
            "Pooled success is not a deployment-distribution estimate.",
            "Task success does not establish depth safety compliance.",
            "No physically safe maximum insertion depth was established.",
            "Goal-space errors do not establish expert-relative errors.",
            "Joint 2 excursions do not establish a causal mechanism.",
            "Individual contact forces were not recorded.",
            "No hardware validation was performed.",
            "External checkpoints and traces require separate backup.",
        ],
    }

    save_json(args.output, evidence)

    print("\n===== CONSOLIDATED EVIDENCE =====")
    print("Physical scenarios:", len(scenarios))
    print("Primary rollouts:", len(primary_by_id))
    print("Extended rollouts:", len(recovery_by_id))
    print("Verified trace index entries:", len(index))
    print("Primary outcome counts:", dict(primary_counts))
    print("Extended outcome counts:", dict(extended_counts))
    print("Scientific figures:", figures["figure_count"])
    print("Evidence file:", args.output)
    print("Evidence SHA-256:", sha256_file(args.output))


if __name__ == "__main__":
    main()
