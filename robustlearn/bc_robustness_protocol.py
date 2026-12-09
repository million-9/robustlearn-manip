"""Frozen held-out scenario design for the Week 13 BC benchmark."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from robustlearn.bc_multiseed import save_json, sha256_file, source_provenance
from robustlearn.bc_sim_adapter import bc_observation_from_env
from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
    PandaInsertionTaskConfig,
)
from robustlearn.dataset_freeze import verify_dataset_snapshot
from robustlearn.envs.panda_insertion import PandaInsertionEnv

FREEZE_SHA256 = (
    "595c8572b93ff6979ec40c5347ee121a27"
    "c42bdfc94441f0161bc03541e25f34"
)

AUDIT_SHA256 = (
    "ce8af37b6d6bb510268142f3400bb27503"
    "d20aac2aef265053cc243049aac475"
)

EPISODES_PER_CONDITION = 200

DEVELOPMENT_SEEDS = frozenset(range(2026, 2046))


@dataclass(frozen=True)
class RobustnessCondition:
    """One explicitly bounded physical randomization condition."""

    name: str
    xy_limit_m: float
    yaw_limit_rad: float
    first_seed: int
    scenario_count: int

    def randomization(self) -> PandaInsertionRandomizationConfig:
        """Construct the existing simulator randomization configuration."""
        return PandaInsertionRandomizationConfig(
            enabled=(
                self.xy_limit_m > 0.0
                or self.yaw_limit_rad > 0.0
            ),
            receptacle_x_offset_m=FloatRange(
                -self.xy_limit_m,
                self.xy_limit_m,
            ),
            receptacle_y_offset_m=FloatRange(
                -self.xy_limit_m,
                self.xy_limit_m,
            ),
            receptacle_yaw_offset_rad=FloatRange(
                -self.yaw_limit_rad,
                self.yaw_limit_rad,
            ),
        )

    def seeds(self) -> tuple[int, ...]:
        """Return the deterministic evaluation seed sequence."""
        return tuple(
            range(
                self.first_seed,
                self.first_seed + self.scenario_count,
            )
        )


def build_conditions() -> tuple[RobustnessCondition, ...]:
    """Return all conditions before observing held-out outcomes."""
    return (
        RobustnessCondition("clean", 0.0, 0.0, 127000, 1),
        RobustnessCondition("xy_025", 0.00025, 0.0, 127100, 200),
        RobustnessCondition("xy_050", 0.00050, 0.0, 127400, 200),
        RobustnessCondition("xy_100", 0.00100, 0.0, 127700, 200),
        RobustnessCondition("xy_200", 0.00200, 0.0, 128000, 200),
        RobustnessCondition(
            "yaw_10", 0.0, math.radians(10.0), 128300, 200
        ),
    )


def initial_reference(
    env: PandaInsertionEnv,
    seed: int,
) -> dict[str, Any]:
    """Capture a reset state without executing a learned policy."""
    _, info = env.reset(seed=seed)

    observation = bc_observation_from_env(env)
    sensors = env.simulation.sensor_snapshot()

    force = float(np.linalg.norm(sensors.wrist_force))

    if observation.shape != (23,):
        raise ValueError("Unexpected observation dimensions")

    if not np.isfinite(observation).all():
        raise ValueError("Nonfinite initial observation")

    if not math.isfinite(force):
        raise ValueError("Nonfinite initial wrist force")

    valid = (
        not bool(info["task_success"])
        and not bool(info["task_failure"])
        and float(info["task_insertion_depth"]) < 0.0
        and force <= 50.0
        and env.simulation.data.ncon == 0
        and env.action_space.contains(
            env.simulation.data.ctrl.copy()
        )
    )

    return {
        "initial_observation": observation.tolist(),
        "randomization_sample": info["randomization_sample"],
        "initial_lateral_error_m": float(
            info["task_lateral_error"]
        ),
        "initial_insertion_depth_m": float(
            info["task_insertion_depth"]
        ),
        "initial_wrist_force_n": force,
        "initial_contact_count": int(env.simulation.data.ncon),
        "initial_actuator_controls": (
            env.simulation.data.ctrl.tolist()
        ),
        "initial_joint_positions_rad": (
            sensors.joint_positions.tolist()
        ),
        "initial_joint_velocities_rad_s": (
            sensors.joint_velocities.tolist()
        ),
        "initial_task_success": bool(info["task_success"]),
        "initial_task_failure": bool(info["task_failure"]),
        "initial_state_valid": valid,
    }


def generate_scenarios() -> list[dict[str, Any]]:
    """Audit every planned reset without inspecting policy performance."""
    scenarios: list[dict[str, Any]] = []

    for condition in build_conditions():
        randomization = condition.randomization()

        config = PandaInsertionTaskConfig(
            frame_skip=1,
            max_episode_steps=4080,
            randomization=randomization,
        )

        env = PandaInsertionEnv(config=config)

        try:
            condition_rows: list[dict[str, Any]] = []

            for seed in condition.seeds():
                reference = initial_reference(env, seed)

                # Repeated resets must reproduce exactly.
                repeated = initial_reference(env, seed)

                if repeated != reference:
                    raise RuntimeError(
                        f"Nondeterministic reset: {condition.name}/{seed}"
                    )

                row: dict[str, Any] = {
                    "scenario_id": f"{condition.name}__seed-{seed}",
                    "condition": condition.name,
                    "seed": seed,
                    "randomization": randomization.to_dict(),
                    "initial_reference": reference,
                    "reset_exact_match": True,
                }

                condition_rows.append(row)

            scenarios.extend(condition_rows)

            print(
                condition.name,
                "| Scenarios:", len(condition_rows),
                "| Valid resets:", sum(
                    row["initial_reference"]["initial_state_valid"]
                    for row in condition_rows
                ),
                flush=True,
            )

        finally:
            env.close()

    return scenarios


def validate_scenario_matrix(
    scenarios: list[dict[str, Any]],
) -> None:
    """Reject incomplete, overlapping-seed or invalid scenario matrices."""
    expected = {
        (condition.name, seed)
        for condition in build_conditions()
        for seed in condition.seeds()
    }

    actual = {
        (row["condition"], row["seed"])
        for row in scenarios
    }

    if len(scenarios) != 1001 or actual != expected:
        raise ValueError("Incomplete held-out scenario matrix")

    if len({row["seed"] for row in scenarios}) != 1001:
        raise ValueError("Duplicate evaluation seed")

    if any(row["seed"] in DEVELOPMENT_SEEDS for row in scenarios):
        raise ValueError("Development seed reused")

    if len({row["scenario_id"] for row in scenarios}) != 1001:
        raise ValueError("Duplicate scenario identifier")

    physical_samples = {
        tuple(
            row["initial_reference"]["randomization_sample"][key]
            for key in (
                "receptacle_x_offset_m",
                "receptacle_y_offset_m",
                "receptacle_yaw_offset_rad",
            )
        )
        for row in scenarios
    }

    if len(physical_samples) != 1001:
        raise ValueError("Duplicate physical scenario")

    invalid = [
        row["scenario_id"]
        for row in scenarios
        if not row["initial_reference"]["initial_state_valid"]
    ]

    if invalid:
        raise ValueError(f"Invalid initial states: {invalid}")

    if not all(row["reset_exact_match"] for row in scenarios):
        raise ValueError("Reset reproducibility failure")


def build_protocol(
    freeze_path: Path,
    audit_path: Path,
    previous_root: Path,
    historical_checkpoint: Path,
    dataset_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Freeze model identities, physical scenarios and evaluation rules."""
    if sha256_file(freeze_path) != FREEZE_SHA256:
        raise ValueError("Selected policy freeze fingerprint mismatch")

    if sha256_file(audit_path) != AUDIT_SHA256:
        raise ValueError("Physical audit fingerprint mismatch")

    freeze = json.loads(freeze_path.read_text())
    audit = json.loads(audit_path.read_text())

    snapshot = verify_dataset_snapshot(dataset_root)
    fingerprint = snapshot["dataset_sha256"]

    if fingerprint != freeze["dataset_sha256"]:
        raise ValueError("Dataset fingerprint mismatch")

    if freeze["held_out_test_used_for_selection"]:
        raise ValueError("Held-out dataset was used for selection")

    if freeze["held_out_scenarios_used_for_selection"]:
        raise ValueError("Held-out scenarios were used for selection")

    if freeze["selected_configuration"] != (
        "P6_residual_position_only__H0"
    ):
        raise ValueError("Unexpected selected configuration")

    if audit["learned_policy_evaluations"] != 0:
        raise ValueError("Physical audit used learned-policy outcomes")

    if audit["scenario_count"] != 39:
        raise ValueError("Incomplete physical feasibility audit")

    if any(
        row["passive_stop_reason"] is not None
        or not row["reset_exact_match"]
        for row in audit["results"]
    ):
        raise ValueError("Physical feasibility audit did not pass")

    candidates: list[dict[str, Any]] = []

    for row in freeze["checkpoints"]:
        relative_path = row["checkpoint_relative_to_issue126"]
        path = previous_root / relative_path

        if sha256_file(path) != row["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint fingerprint mismatch")

        candidates.append({
            "candidate_id": f"P6_H0_seed_{row['training_seed']}",
            "representation": "P6_H0",
            "training_seed": row["training_seed"],
            "artifact_root": "issue126",
            "checkpoint_relative_path": relative_path,
            "checkpoint_sha256": row["checkpoint_sha256"],
            "represented_checkpoint": True,
        })

    if [
        row["training_seed"] for row in candidates
    ] != [42, 43, 44]:
        raise ValueError("Incomplete frozen training seed set")

    historical_hash = sha256_file(historical_checkpoint)

    if historical_hash != freeze["historical_checkpoint_sha256"]:
        raise ValueError("Historical checkpoint fingerprint mismatch")

    candidates.append({
        "candidate_id": "historical_week12",
        "representation": "historical_week12",
        "training_seed": 42,
        "artifact_root": "historical",
        "checkpoint_relative_path": historical_checkpoint.name,
        "checkpoint_sha256": historical_hash,
        "represented_checkpoint": False,
    })

    output_dir.mkdir(parents=True, exist_ok=False)

    scenarios = generate_scenarios()

    # Preserve all audited rows even if a validity check fails.
    scenario_path = output_dir / "scenarios.json"

    save_json(scenario_path, scenarios)

    validate_scenario_matrix(scenarios)

    protocol: dict[str, Any] = {
        "schema_version": 1,
        "issue": 127,
        "purpose": "frozen_held_out_bc_robustness_evaluation",
        "dataset_sha256": fingerprint,
        "selected_policy_freeze_sha256": FREEZE_SHA256,
        "physical_audit_sha256": AUDIT_SHA256,
        "candidates": candidates,
        "conditions": [
            asdict(condition)
            for condition in build_conditions()
        ],
        "distinct_scenarios": len(scenarios),
        "scenario_manifest_sha256": sha256_file(scenario_path),
        "planned_evaluations": len(scenarios) * len(candidates),
        "selected_policy_evaluations": len(scenarios) * 3,
        "historical_policy_evaluations": len(scenarios),
        "runtime": freeze["runtime"],
        "timing": freeze["timing"],
        "force_limit_n": freeze["force_limit_n"],
        "task_thresholds": {
            "success_insertion_depth_m": 0.010,
            "success_lateral_tolerance_m": 0.001,
            "failure_lateral_error_m": 0.0022,
        },
        "roadmap_clean_success_target": 0.8,
        "primary_randomized_reference_condition": "xy_025",
        "randomized_reference_success_target": 0.8,
        "success_target_scope": (
            "Report clean separately; use the unseen small-offset "
            "condition as an additional generalization gate. "
            "Report each training seed separately."
        ),
        "randomized_reference_gate": (
            "Each selected checkpoint must achieve at least "
            "80 percent success on xy_025."
        ),
        "safety_reporting": (
            "Report force and unsafe-action failures separately; "
            "force termination is not a hard physical force cap."
        ),
        "selection_policy": (
            "All three P6-H0 checkpoints frozen. "
            "No tuning, seed exclusion or replacement based on outcomes."
        ),
        "scenario_exclusion_policy": (
            "No silent scenario exclusion. Invalid initial states "
            "abort protocol generation before learned evaluation."
        ),
        "trace_storage": "lossless_gzip_json",
        "learned_policy_evaluations_at_freeze": 0,
        "held_out_scenario_outcomes_used_for_selection": False,
        "dataset_test_split_used_for_selection": False,
        "provenance": source_provenance(),
        "limitations": [
            "Clean nominal simulation is deterministic.",
            "Translation ranges are nested square distributions.",
            "Yaw is not explicitly observed by P6.",
            "Training seed count is three, not 600.",
            "Reset validity does not establish insertion reachability.",
            "No real-robot safety or robustness claim is made.",
        ],
    }

    save_json(
        output_dir / "protocol.json",
        protocol,
    )

    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    for argument in (
        "freeze",
        "audit",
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

    protocol = build_protocol(
        args.freeze,
        args.audit,
        args.previous_root,
        args.historical_checkpoint,
        args.dataset_root,
        args.output_dir,
    )

    print("\n===== FROZEN PROTOCOL =====")
    print("Distinct scenarios:", protocol["distinct_scenarios"])
    print("Planned evaluations:", protocol["planned_evaluations"])
    print("Selected BC:", protocol["selected_policy_evaluations"])
    print("Historical BC:", protocol["historical_policy_evaluations"])
    print("Learned-policy outcomes observed: 0")
    print("Protocol SHA-256:", sha256_file(
        args.output_dir / "protocol.json"
    ))


if __name__ == "__main__":
    main()
