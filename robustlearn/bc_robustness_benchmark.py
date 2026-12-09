"""Resumable held-out evaluation of frozen behavior-cloning policies."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium
import mujoco
import numpy as np
import torch

from robustlearn.bc_ablation import BCAblationConfig
from robustlearn.bc_ablation_rollout import run_ablation_rollout
from robustlearn.bc_control_runtime import BCControlTiming
from robustlearn.bc_development_benchmark import (
    summarize_outcomes,
    validate_rollout,
)
from robustlearn.bc_multiseed import save_json, sha256_file
from robustlearn.bc_robustness_protocol import (
    build_conditions,
    validate_scenario_matrix,
)
from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
)
from robustlearn.dataset_freeze import verify_dataset_snapshot

PROTOCOL_SHA256 = (
    "3ef6f39eebae803ffaedeff8d3e23fc521"
    "a6b186573d077fbc7da5a67bd2a93c"
)


def canonical_bytes(payload: object) -> bytes:
    """Return deterministic JSON bytes without nonfinite values."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def payload_digest(payload: object) -> str:
    """Hash canonical uncompressed content."""
    return hashlib.sha256(
        canonical_bytes(payload)
    ).hexdigest()


def write_trace(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """Atomically persist one losslessly compressed episode."""
    if path.exists():
        raise FileExistsError(path)

    envelope = {
        "schema_version": 1,
        "payload_sha256": payload_digest(payload),
        "payload": payload,
    }

    compressed = gzip.compress(
        canonical_bytes(envelope),
        compresslevel=6,
        mtime=0,
    )

    temporary: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=".episode-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(compressed)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)

        # Persist the directory entry on the local Linux filesystem.
        descriptor = os.open(path.parent, os.O_RDONLY)

        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_trace(path: Path) -> dict[str, Any]:
    """Recover an episode only after checking its content fingerprint."""
    envelope = json.loads(
        gzip.decompress(path.read_bytes())
    )

    if envelope["schema_version"] != 1:
        raise ValueError(f"Unsupported trace version: {path}")

    payload = envelope["payload"]

    if not isinstance(payload, dict):
        raise ValueError(f"Invalid trace payload: {path}")

    if payload_digest(payload) != envelope["payload_sha256"]:
        raise ValueError(f"Trace content fingerprint mismatch: {path}")

    return payload


def runtime_source_manifest() -> dict[str, Any]:
    """Fingerprint source and model assets relevant to the execution."""
    paths = subprocess.check_output(
        [
            "git", "ls-files",
            "robustlearn",
            "robot_description",
            "pyproject.toml",
            "uv.lock",
        ],
        text=True,
    ).splitlines()

    paths.extend([
        "robustlearn/bc_robustness_protocol.py",
        "robustlearn/bc_robustness_benchmark.py",
    ])

    return {
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "source_sha256": {
            name: sha256_file(Path(name))
            for name in sorted(set(paths))
        },
        "dependency_versions": {
            "mujoco": mujoco.__version__,
            "gymnasium": gymnasium.__version__,
            "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
    }


def randomization_from_scenario(
    scenario: dict[str, Any],
) -> PandaInsertionRandomizationConfig:
    """Restore the exact frozen randomization configuration."""
    values = scenario["randomization"]

    return PandaInsertionRandomizationConfig(
        enabled=values["enabled"],
        receptacle_x_offset_m=FloatRange(
            **values["receptacle_x_offset_m"]
        ),
        receptacle_y_offset_m=FloatRange(
            **values["receptacle_y_offset_m"]
        ),
        receptacle_yaw_offset_rad=FloatRange(
            **values["receptacle_yaw_offset_rad"]
        ),
    )


def evaluation_identity(
    candidate: dict[str, Any],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Bind each artifact to exactly one candidate and scenario."""
    return {
        "evaluation_id": (
            f"{candidate['candidate_id']}__"
            f"{scenario['scenario_id']}"
        ),
        "candidate_id": candidate["candidate_id"],
        "representation": candidate["representation"],
        "training_seed": candidate["training_seed"],
        "checkpoint_sha256": candidate["checkpoint_sha256"],
        "scenario_id": scenario["scenario_id"],
        "condition": scenario["condition"],
        "evaluation_seed": scenario["seed"],
        "protocol_sha256": PROTOCOL_SHA256,
    }


def verify_episode(
    payload: dict[str, Any],
    candidate: dict[str, Any],
    scenario: dict[str, Any],
    protocol: dict[str, Any],
    execution_sha256: str,
) -> None:
    """Check identity, initial state and preserved physical outcomes."""
    expected = evaluation_identity(candidate, scenario)

    if payload["identity"] != expected:
        raise ValueError("Episode identity mismatch")

    if payload["execution_sha256"] != execution_sha256:
        raise ValueError("Episode execution environment mismatch")

    result = payload["rollout"]

    validate_rollout(
        result,
        candidate["checkpoint_sha256"],
        protocol["dataset_sha256"],
    )

    assert result["seed"] == scenario["seed"]
    assert result["timing"] == protocol["timing"]
    assert result["variant"] == protocol["runtime"]
    assert result["max_force_n"] == protocol["force_limit_n"]

    assert result["task_config"]["randomization"] == (
        scenario["randomization"]
    )

    reference = scenario["initial_reference"]

    assert result["initial_observation"] == (
        reference["initial_observation"]
    )

    assert result["randomization_sample"] == (
        reference["randomization_sample"]
    )

    assert result["initial_insertion_depth_m"] == (
        reference["initial_insertion_depth_m"]
    )

    for name, value in protocol["task_thresholds"].items():
        assert result["task_config"][name] == value

    assert result["modified_applied_target_count"] == 0

    assert len(result["physics_trace"]) == (
        result["physics_steps_executed"]
    )

    assert len(result["attempts"]) == (
        result["policy_updates_attempted"]
    )

    assert sum(
        row["physics_steps_executed"]
        for row in result["attempts"]
    ) == result["physics_steps_executed"]

    assert result["outcome"] in (
        "success",
        "timeout",
        "task_failure",
        "excessive_force",
        "unsafe_action",
        "sensor_failure",
    )


def compact_episode(
    payload: dict[str, Any],
    artifact: Path,
) -> dict[str, Any]:
    """Keep summary metrics while storing the full trace separately."""
    result = {
        key: value
        for key, value in payload["rollout"].items()
        if key not in ("attempts", "physics_trace")
    }

    result.update(payload["identity"])

    result.update({
        "artifact_name": artifact.name,
        "artifact_sha256": sha256_file(artifact),
        "payload_sha256": payload_digest(payload),
        "compressed_bytes": artifact.stat().st_size,
    })

    return result


def wilson_interval(
    successes: int,
    episodes: int,
) -> tuple[float, float]:
    """Descriptive 95% Wilson interval for one fixed checkpoint."""
    if episodes <= 0 or not 0 <= successes <= episodes:
        raise ValueError("Invalid binomial counts")

    z = 1.959963984540054
    proportion = successes / episodes
    denominator = 1.0 + z**2 / episodes

    centre = (
        proportion + z**2 / (2 * episodes)
    ) / denominator

    margin = (
        z * math.sqrt(
            proportion * (1 - proportion) / episodes
            + z**2 / (4 * episodes**2)
        )
        / denominator
    )

    return (
        max(0.0, centre - margin),
        min(1.0, centre + margin),
    )


def aggregate_benchmark(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Report each trained checkpoint independently."""
    groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = {}

    for row in records:
        key = (row["condition"], row["candidate_id"])

        groups.setdefault(key, []).append(row)

    aggregates: list[dict[str, Any]] = []

    for (condition, candidate_id), rows in groups.items():
        summary = summarize_outcomes(rows)

        summary.update({
            "condition": condition,
            "candidate_id": candidate_id,
            "representation": rows[0]["representation"],
            "training_seed": rows[0]["training_seed"],
            "success_interval_95": (
                None
                if condition == "clean"
                else list(
                    wilson_interval(
                        summary["success_count"],
                        summary["evaluation_count"],
                    )
                )
            ),
        })

        aggregates.append(summary)

    return sorted(
        aggregates,
        key=lambda row: (
            row["condition"],
            row["candidate_id"],
        ),
    )


def run_benchmark(
    protocol_root: Path,
    previous_root: Path,
    historical_checkpoint: Path,
    dataset_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute or resume the exact pre-frozen experimental matrix."""
    protocol_path = protocol_root / "protocol.json"
    scenarios_path = protocol_root / "scenarios.json"

    assert sha256_file(protocol_path) == PROTOCOL_SHA256

    assert sha256_file(
        Path("docs/bc_robustness_protocol.json")
    ) == PROTOCOL_SHA256

    protocol = json.loads(protocol_path.read_text())

    assert sha256_file(scenarios_path) == (
        protocol["scenario_manifest_sha256"]
    )

    scenarios = json.loads(scenarios_path.read_text())

    validate_scenario_matrix(scenarios)

    fingerprint = verify_dataset_snapshot(
        dataset_root
    )["dataset_sha256"]

    assert isinstance(fingerprint, str)
    assert fingerprint == protocol["dataset_sha256"]

    assert sha256_file(
        Path("docs/bc_selected_policy.json")
    ) == protocol["selected_policy_freeze_sha256"]

    assert protocol["conditions"] == [
        asdict(condition)
        for condition in build_conditions()
    ]

    assert protocol["learned_policy_evaluations_at_freeze"] == 0

    candidates = protocol["candidates"]

    assert len(candidates) == 4

    assert [row["candidate_id"] for row in candidates] == [
        "P6_H0_seed_42",
        "P6_H0_seed_43",
        "P6_H0_seed_44",
        "historical_week12",
    ]

    checkpoints: dict[str, Path] = {}

    for candidate in candidates:
        if candidate["artifact_root"] == "issue126":
            path = (
                previous_root
                / candidate["checkpoint_relative_path"]
            )
        elif candidate["artifact_root"] == "historical":
            path = historical_checkpoint
        else:
            raise ValueError("Unknown checkpoint artifact root")

        assert sha256_file(path) == candidate["checkpoint_sha256"]

        checkpoints[candidate["candidate_id"]] = path

    runtime = BCAblationConfig(**protocol["runtime"])
    timing = BCControlTiming(**protocol["timing"])

    assert runtime.name == "R0_raw"
    assert asdict(runtime) == protocol["runtime"]
    assert asdict(timing) == protocol["timing"]

    assert protocol["force_limit_n"] == 50.0

    planned_count = len(candidates) * len(scenarios)

    assert planned_count == protocol["planned_evaluations"] == 4004

    output_dir.mkdir(parents=True, exist_ok=True)

    trace_dir = output_dir / "traces"
    trace_dir.mkdir(exist_ok=True)

    manifest_path = output_dir / "execution-manifest.json"

    manifest = {
        "schema_version": 1,
        "protocol_sha256": PROTOCOL_SHA256,
        "scenario_manifest_sha256": sha256_file(scenarios_path),
        "dataset_sha256": fingerprint,
        "planned_evaluations": planned_count,
        "source": runtime_source_manifest(),
    }

    execution_sha256 = payload_digest(manifest)

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())

        if existing != manifest:
            raise RuntimeError(
                "Execution manifest changed; refusing to mix runs"
            )

        print("Existing execution manifest verified.")
    else:
        if any(trace_dir.glob("*.json.gz")):
            raise RuntimeError("Traces exist without execution manifest")

        save_json(manifest_path, manifest)

    expected_names = {
        (
            evaluation_identity(candidate, scenario)["evaluation_id"]
            + ".json.gz"
        )
        for scenario in scenarios
        for candidate in candidates
    }

    unexpected = {
        path.name for path in trace_dir.glob("*.json.gz")
    } - expected_names

    if unexpected:
        raise RuntimeError(f"Unexpected episode artifacts: {unexpected}")

    records: list[dict[str, Any]] = []
    reused_count = 0
    executed_count = 0

    # Scenario-first ordering ensures matched comparison throughout.
    for scenario in scenarios:
        randomization = randomization_from_scenario(scenario)

        for candidate in candidates:
            identity = evaluation_identity(candidate, scenario)

            artifact = trace_dir / (
                identity["evaluation_id"] + ".json.gz"
            )

            if artifact.exists():
                payload = read_trace(artifact)

                verify_episode(
                    payload,
                    candidate,
                    scenario,
                    protocol,
                    execution_sha256,
                )

                reused_count += 1
            else:
                result = run_ablation_rollout(
                    checkpoints[candidate["candidate_id"]],
                    fingerprint,
                    runtime,
                    timing,
                    seed=scenario["seed"],
                    max_force_n=protocol["force_limit_n"],
                    randomization=randomization,
                    represented_checkpoint=(
                        candidate["represented_checkpoint"]
                    ),
                )

                payload = {
                    "identity": identity,
                    "execution_sha256": execution_sha256,
                    "rollout": result,
                }

                verify_episode(
                    payload,
                    candidate,
                    scenario,
                    protocol,
                    execution_sha256,
                )

                write_trace(artifact, payload)

                # Verify the complete compressed round trip.
                restored = read_trace(artifact)

                assert canonical_bytes(restored) == (
                    canonical_bytes(payload)
                )

                executed_count += 1

            record = compact_episode(payload, artifact)

            records.append(record)

            print(
                f"[{len(records)}/{planned_count}]",
                identity["evaluation_id"],
                "|", record["outcome"],
                "| Time:", round(
                    record["elapsed_simulation_time_s"], 4
                ),
                "| Force:", record["max_sampled_force_n"],
                flush=True,
            )

        if len(records) % 100 == 0:
            save_json(
                output_dir / "progress.json",
                {
                    "planned": planned_count,
                    "completed": len(records),
                    "executed_this_invocation": executed_count,
                    "reused_this_invocation": reused_count,
                    "last_scenario_id": scenario["scenario_id"],
                },
            )

    assert len(records) == planned_count

    assert len({
        row["evaluation_id"] for row in records
    }) == planned_count

    assert len(list(trace_dir.glob("*.json.gz"))) == planned_count

    aggregates = aggregate_benchmark(records)

    assert len(aggregates) == 24

    for row in aggregates:
        expected_count = (
            1 if row["condition"] == "clean" else 200
        )

        assert row["evaluation_count"] == expected_count

    condition_summaries: list[dict[str, Any]] = []

    for condition in build_conditions():
        selected = [
            row for row in records
            if row["condition"] == condition.name
            and row["representation"] == "P6_H0"
        ]

        historical = [
            row for row in records
            if row["condition"] == condition.name
            and row["representation"] == "historical_week12"
        ]

        assert len(selected) == condition.scenario_count * 3
        assert len(historical) == condition.scenario_count

        selected_summary = summarize_outcomes(selected)

        historical_summary = summarize_outcomes(historical)

        by_scenario: dict[str, list[bool]] = {}

        for row in selected:
            by_scenario.setdefault(
                row["scenario_id"], []
            ).append(row["success"])

        assert len(by_scenario) == condition.scenario_count
        assert all(len(values) == 3 for values in by_scenario.values())

        condition_summaries.append({
            "condition": condition.name,
            "distinct_scenarios": condition.scenario_count,
            "selected": selected_summary,
            "historical": historical_summary,
            "scenarios_all_three_successful": sum(
                all(values)
                for values in by_scenario.values()
            ),
            "scenarios_any_seed_successful": sum(
                any(values)
                for values in by_scenario.values()
            ),
        })

    primary = [
        row for row in aggregates
        if row["condition"] == "xy_025"
        and row["representation"] == "P6_H0"
    ]

    assert len(primary) == 3

    clean = next(
        row for row in condition_summaries
        if row["condition"] == "clean"
    )

    clean_success_rate = clean["selected"]["success_rate"]

    gate_passed = all(
        row["success_rate"] >= (
            protocol["randomized_reference_success_target"]
        )
        for row in primary
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "protocol_sha256": PROTOCOL_SHA256,
        "execution_sha256": execution_sha256,
        "dataset_sha256": fingerprint,
        "completed_evaluations": len(records),
        "distinct_scenarios": len(scenarios),
        "selected_policy_evaluations": 3003,
        "historical_policy_evaluations": 1001,
        "all_initial_conditions_matched": True,
        "all_training_seeds_retained": True,
        "candidate_selection_changed": False,
        "clean_success_target_met_descriptively": (
            clean_success_rate >= protocol["roadmap_clean_success_target"]
        ),
        "randomized_reference_gate_passed": gate_passed,
        "aggregates": aggregates,
        "condition_summaries": condition_summaries,
        "overall": summarize_outcomes(records),
        "compressed_trace_bytes": sum(
            row["compressed_bytes"] for row in records
        ),
        "results": records,
        "limitations": [
            "Clean nominal evaluation is deterministic.",
            "Pooled results share physical scenarios across checkpoints.",
            "Wilson intervals describe individual fixed checkpoints.",
            "No pooled independent-binomial interval is reported.",
            "Force termination is not a hard physical force cap.",
            "Success uses the existing geometric task criteria.",
        ],
    }

    save_json(output_dir / "summary.json", summary)

    save_json(
        output_dir / "progress.json",
        {
            "planned": planned_count,
            "completed": len(records),
            "executed_this_invocation": executed_count,
            "reused_this_invocation": reused_count,
        },
    )

    print("\n===== FINAL ROBUSTNESS RESULTS =====")

    for row in condition_summaries:
        selected = row["selected"]
        historical = row["historical"]

        print(
            row["condition"],
            "| P6:",
            f"{selected['success_count']}/{selected['evaluation_count']}",
            "| Historical:",
            f"{historical['success_count']}/{historical['evaluation_count']}",
            "| All three succeed:",
            f"{row['scenarios_all_three_successful']}/"
            f"{row['distinct_scenarios']}",
        )

    print("\n===== PER-CHECKPOINT RESULTS =====")

    for row in aggregates:
        print(
            row["condition"],
            row["candidate_id"],
            "| Success:",
            f"{row['success_count']}/{row['evaluation_count']}",
            "| Force:", row["excessive_force_count"],
            "| Unsafe:", row["unsafe_action_count"],
            "| Geometry:", row["geometric_failure_count"],
            "| Timeout:", row["timeout_count"],
            "| Sensor:", row["sensor_failure_count"],
            "| Mean success time:",
            row["mean_successful_completion_time_s"],
            "| Worst force:", row["worst_peak_force_n"],
        )

    print("\n===== ACCEPTANCE GATES =====")
    print("Clean descriptive success rate:", clean_success_rate)
    print("Small-offset per-seed gate passed:", gate_passed)
    print("Executed this invocation:", executed_count)
    print("Recovered this invocation:", reused_count)
    print("Completed:", len(records), "/", planned_count)
    print("Summary SHA-256:", sha256_file(output_dir / "summary.json"))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "protocol-root",
        "previous-root",
        "historical-checkpoint",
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

    run_benchmark(
        args.protocol_root,
        args.previous_root,
        args.historical_checkpoint,
        args.dataset_root,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
