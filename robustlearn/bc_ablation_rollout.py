"""Timed BC ablation rollouts with physics-step safety monitoring."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from gymnasium import spaces

from robustlearn.bc_ablation import (
    BCAblationConfig,
    constrain_targets,
    predict_with_ablation,
)
from robustlearn.bc_control_runtime import (
    BCControlTiming,
    schedule_actuator_commands,
    validate_actuator_command,
)
from robustlearn.bc_inference import BCInference
from robustlearn.bc_represented_inference import BCRepresentedInference
from robustlearn.bc_represented_runtime import (
    predict_represented_targets,
    validate_represented_runtime,
)
from robustlearn.bc_sim_adapter import bc_observation_from_env
from robustlearn.config import (
    PandaInsertionRandomizationConfig,
    PandaInsertionTaskConfig,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import panda_arm_actuator_ids


def measure_force(env: PandaInsertionEnv) -> float:
    """Measure the current physical wrist force magnitude."""
    sensors = env.simulation.sensor_snapshot()

    return float(np.linalg.norm(sensors.wrist_force))


def mean_target_change(
    targets: list[list[float]],
) -> float | None:
    """Mean L2 target change between consecutive commands."""
    if len(targets) < 2:
        return None

    values = np.asarray(targets, dtype=np.float64)

    return float(
        np.linalg.norm(np.diff(values, axis=0), axis=1).mean()
    )


def run_ablation_rollout(
    checkpoint: str | Path,
    dataset_sha256: str,
    variant: BCAblationConfig,
    timing: BCControlTiming,
    *,
    seed: int = 2026,
    max_force_n: float = 50.0,
    randomization: PandaInsertionRandomizationConfig | None = None,
    represented_checkpoint: bool = False,
) -> dict[str, Any]:
    """Execute one isolated policy and timing configuration."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid evaluation seed")

    if not math.isfinite(max_force_n) or max_force_n <= 0:
        raise ValueError("Invalid force limit")

    checkpoint_path = Path(checkpoint)

    digest = hashlib.sha256(
        checkpoint_path.read_bytes()
    ).hexdigest()

    policy: BCInference | BCRepresentedInference

    if represented_checkpoint:
        validate_represented_runtime(variant)
        policy = BCRepresentedInference(
            checkpoint_path,
            expected_dataset_sha256=dataset_sha256,
        )
    else:
        policy = BCInference(
            checkpoint_path,
            expected_dataset_sha256=dataset_sha256,
        )

    config = PandaInsertionTaskConfig(
        frame_skip=1,
        max_episode_steps=timing.maximum_physics_steps,
        randomization=(
            PandaInsertionRandomizationConfig()
            if randomization is None
            else randomization
        ),
    )

    env = PandaInsertionEnv(config=config)

    attempts: list[dict[str, Any]] = []
    physics_trace: list[dict[str, Any]] = []
    forces: list[float] = []

    applied_commands: list[list[float]] = []
    accepted_targets: list[list[float]] = []
    raw_targets: list[list[float]] = []
    correction_norms: list[float] = []

    outcome = "timeout"
    failure_reason: str | None = "simulation_horizon"
    stopped = False

    force_check_count = 0

    try:
        timing.verify_physics_timestep(
            env.simulation.timestep
        )

        _, initial_info = env.reset(seed=seed)
        final_info = dict(initial_info)

        arm_ids = panda_arm_actuator_ids(
            env.simulation.model
        )

        indices = list(arm_ids)

        if not isinstance(env.action_space, spaces.Box):
            raise RuntimeError("Expected Box action space")

        lower = np.asarray(
            env.action_space.low,
            dtype=np.float64,
        )

        upper = np.asarray(
            env.action_space.high,
            dtype=np.float64,
        )

        initial_observation = bc_observation_from_env(
            env
        ).tolist()

        for update in range(
            1,
            timing.maximum_policy_updates + 1,
        ):
            attempt: dict[str, Any] = {
                "policy_update": update,
                "time_s": float(env.simulation.data.time),
                "prediction": None,
                "action": None,
                "scheduled_commands": None,
                "physics_steps_executed": 0,
                "failure_reason": None,
            }

            attempts.append(attempt)

            force = measure_force(env)
            force_check_count += 1

            attempt["pre_action_force_n"] = (
                force if math.isfinite(force) else None
            )

            if not math.isfinite(force):
                outcome = "sensor_failure"
                failure_reason = "nonfinite_pre_action_force"
                attempt["failure_reason"] = failure_reason
                break

            forces.append(force)

            if force > max_force_n:
                outcome = "excessive_force"
                failure_reason = "pre_action_force_limit"
                attempt["failure_reason"] = failure_reason
                break

            try:
                observation = bc_observation_from_env(env)

                if isinstance(policy, BCRepresentedInference):
                    prediction = predict_represented_targets(
                        policy,
                        observation,
                        variant,
                    )
                else:
                    prediction = predict_with_ablation(
                        policy,
                        observation,
                        variant,
                    )

                attempt["prediction"] = prediction

                action = constrain_targets(
                    np.asarray(
                        prediction["variant_policy_targets_rad"],
                        dtype=np.float64,
                    ),
                    observation[:7].astype(np.float64),
                    lower[indices],
                    upper[indices],
                    variant,
                )

                attempt["action"] = action

                original = np.asarray(
                    prediction["raw_policy_targets_rad"],
                    dtype=np.float64,
                )

                attempt["original_prediction_outside_limits"] = bool(
                    np.any(original < lower[indices])
                    or np.any(original > upper[indices])
                )

                if not action["eligible_for_execution"]:
                    raise ValueError(
                        "Proposed target violates configured limits"
                    )

                start = np.asarray(
                    env.simulation.data.ctrl,
                    dtype=np.float64,
                ).copy()

                target = start.copy()

                target[indices] = np.asarray(
                    action["proposed_targets_rad"],
                    dtype=np.float64,
                )

                commands = schedule_actuator_commands(
                    start,
                    target,
                    lower,
                    upper,
                    timing,
                    arm_ids,
                )

                attempt["scheduled_commands"] = (
                    commands.tolist()
                )

            except (ValueError, RuntimeError) as exc:
                outcome = "unsafe_action"
                failure_reason = str(exc)
                attempt["failure_reason"] = failure_reason
                break

            for command in commands:
                try:
                    validate_actuator_command(
                        command,
                        lower,
                        upper,
                    )
                except ValueError as exc:
                    outcome = "unsafe_action"
                    failure_reason = str(exc)
                    stopped = True
                    break

                _, _, terminated, truncated, info = (
                    env.step(command)
                )

                final_info = dict(info)

                attempt["physics_steps_executed"] += 1

                applied_commands.append(
                    command[indices].tolist()
                )

                force = measure_force(env)
                force_check_count += 1

                finite_force = math.isfinite(force)

                if finite_force:
                    forces.append(force)

                physics_trace.append({
                    "physics_step": len(physics_trace) + 1,
                    "policy_update": update,
                    "time_s": float(info["simulation_time"]),
                    "applied_actuator_controls": (
                        command.tolist()
                    ),
                    "wrist_force_n": (
                        force if finite_force else None
                    ),
                    "insertion_depth_m": float(
                        info["task_insertion_depth"]
                    ),
                    "lateral_error_m": float(
                        info["task_lateral_error"]
                    ),
                    "task_success": bool(
                        info["task_success"]
                    ),
                    "task_failure": bool(
                        info["task_failure"]
                    ),
                })

                if not finite_force:
                    outcome = "sensor_failure"
                    failure_reason = "nonfinite_physics_step_force"
                elif force > max_force_n:
                    outcome = "excessive_force"
                    failure_reason = "physics_step_force_limit"
                elif bool(info["task_success"]):
                    outcome = "success"
                    failure_reason = None
                elif bool(info["task_failure"]):
                    outcome = "task_failure"
                    failure_reason = "geometric_insertion_failure"
                elif terminated:
                    outcome = "task_failure"
                    failure_reason = "environment_termination"
                elif truncated:
                    outcome = "timeout"
                    failure_reason = "simulation_horizon"
                else:
                    continue

                stopped = True
                break

            if attempt["physics_steps_executed"] > 0:
                accepted_targets.append(
                    action["proposed_targets_rad"]
                )

                raw_targets.append(
                    prediction["raw_policy_targets_rad"]
                )

                correction_norms.append(
                    float(
                        np.linalg.norm(
                            action["target_correction_rad"]
                        )
                    )
                )

            if stopped:
                attempt["failure_reason"] = failure_reason
                break

        applied_attempts = [
            row for row in attempts
            if row["physics_steps_executed"] > 0
        ]

        action_attempts = [
            row for row in attempts
            if row["action"] is not None
        ]

        return {
            "schema_version": 1,
            "evaluation_protocol": "physics_step_monitored_v1",
            "variant": asdict(variant),
            "timing": asdict(timing),
            "task_config": config.to_dict(),
            "checkpoint_sha256": digest,
            "dataset_sha256": dataset_sha256,
            "seed": seed,
            "max_force_n": max_force_n,
            "outcome": outcome,
            "success": outcome == "success",
            "failure_reason": failure_reason,
            "policy_updates_attempted": len(attempts),
            "policy_updates_executed": len(applied_attempts),
            "physics_steps_executed": len(physics_trace),
            "force_check_count": force_check_count,
            "elapsed_simulation_time_s": float(
                env.simulation.data.time
            ),
            "completion_time_s": (
                float(env.simulation.data.time)
                if outcome == "success"
                else None
            ),
            "initial_observation": initial_observation,
            "randomization_sample": initial_info[
                "randomization_sample"
            ],
            "initial_insertion_depth_m": float(
                initial_info["task_insertion_depth"]
            ),
            "final_insertion_depth_m": float(
                final_info["task_insertion_depth"]
            ),
            "final_lateral_error_m": float(
                final_info["task_lateral_error"]
            ),
            "maximum_insertion_depth_m": max(
                [
                    float(initial_info["task_insertion_depth"]),
                    *[
                        row["insertion_depth_m"]
                        for row in physics_trace
                    ],
                ]
            ),
            "max_sampled_force_n": (
                max(forces) if forces else None
            ),
            "original_prediction_limit_violation_count": sum(
                bool(
                    row.get(
                        "original_prediction_outside_limits",
                        False,
                    )
                )
                for row in attempts
            ),
            "variant_prediction_limit_violation_count": sum(
                row["action"]["raw_outside_actuator_limits"]
                for row in action_attempts
            ),
            "modified_applied_target_count": sum(
                row["action"]["command_modified"]
                for row in applied_attempts
            ),
            "mean_target_correction_rad": (
                mean(correction_norms)
                if correction_norms else None
            ),
            "mean_raw_policy_target_change_rad": (
                mean_target_change(raw_targets)
            ),
            "mean_accepted_policy_target_change_rad": (
                mean_target_change(accepted_targets)
            ),
            "mean_physics_command_change_rad": (
                mean_target_change(applied_commands)
            ),
            "attempts": attempts,
            "physics_trace": physics_trace,
            "limitations": [
                "Force is sampled after every physics step.",
                "Sub-timestep force peaks remain unobserved.",
                "Interpolation is not exact ROS controller replay.",
                "Actuator limits are not a complete safety envelope.",
                "Target displacement is not measured velocity.",
                "Historical initialization is not reproduced.",
            ],
        }

    finally:
        env.close()
