"""Explicit, traceable BC observation and action ablations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from robustlearn.bc_dataset import ACTION_DIM, OBSERVATION_DIM
from robustlearn.bc_inference import BCInference

FloatArray = NDArray[np.float64]
ObservationArray = NDArray[np.float32]


@dataclass(frozen=True)
class BCAblationConfig:
    """Immutable configuration for one experimental variant."""

    name: str
    observation_clip: float | None = None
    observation_std_floor: tuple[float, ...] | None = None
    replace_wrench_with_mean: bool = False
    project_actuator_limits: bool = False
    max_target_displacement_rad: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Variant name must not be empty")

        if self.observation_clip is not None and (
            not math.isfinite(self.observation_clip)
            or self.observation_clip <= 0
        ):
            raise ValueError("Invalid observation clip")

        for values, expected_size in (
            (self.observation_std_floor, OBSERVATION_DIM),
            (self.max_target_displacement_rad, ACTION_DIM),
        ):
            if values is not None:
                if not isinstance(values, tuple):
                    raise ValueError("Configuration vectors must be tuples")

                if len(values) != expected_size:
                    raise ValueError("Invalid configuration vector size")

                if any(
                    not math.isfinite(value) or value <= 0
                    for value in values
                ):
                    raise ValueError(
                        "Configuration values must be finite and positive"
                    )

    @property
    def changes_observation(self) -> bool:
        """Identify variants that modify policy inputs."""
        return (
            self.observation_clip is not None
            or self.observation_std_floor is not None
            or self.replace_wrench_with_mean
        )


def validate_vector(
    values: FloatArray | ObservationArray,
    size: int,
    name: str,
) -> None:
    """Reject malformed or nonfinite vectors."""
    if values.shape != (size,):
        raise ValueError(f"Invalid {name} dimensions")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite {name}")


def predict_with_ablation(
    policy: BCInference,
    observation: ObservationArray,
    config: BCAblationConfig,
) -> dict[str, Any]:
    """Record original and experimental predictions independently."""
    validate_vector(
        observation,
        OBSERVATION_DIM,
        "observation",
    )

    raw_prediction = policy.predict(observation)
    normalization = policy.normalization

    original = torch.from_numpy(observation.copy())
    modified = original.clone()

    original_z = normalization.normalize_observation(original)

    scale = normalization.observation_std.clone()

    if config.replace_wrench_with_mean:
        modified[17:23] = normalization.observation_mean[17:23]

    if config.observation_std_floor is not None:
        floor = torch.tensor(
            config.observation_std_floor,
            dtype=scale.dtype,
        )

        scale = torch.maximum(scale, floor)

    variant_z = (
        modified - normalization.observation_mean
    ) / scale

    if config.observation_clip is not None:
        variant_z = torch.clamp(
            variant_z,
            min=-config.observation_clip,
            max=config.observation_clip,
        )

    if not bool(torch.isfinite(variant_z).all()):
        raise ValueError("Nonfinite experimental normalized observation")

    if config.changes_observation:
        with torch.inference_mode():
            output = policy.model(variant_z)
            prediction = normalization.denormalize_action(output)

        variant_prediction = (
            prediction.detach().cpu().numpy().copy()
        )
    else:
        variant_prediction = raw_prediction.copy()

    validate_vector(
        variant_prediction,
        ACTION_DIM,
        "variant prediction",
    )

    return {
        "observation": observation.tolist(),
        "modified_observation": modified.tolist(),
        "original_normalized_observation": original_z.tolist(),
        "variant_normalized_observation": variant_z.tolist(),
        "effective_observation_scale": scale.tolist(),
        "raw_policy_targets_rad": raw_prediction.tolist(),
        "variant_policy_targets_rad": variant_prediction.tolist(),
        "observation_intervention_active": (
            config.changes_observation
        ),
        "normalized_feature_change_count": int(
            torch.count_nonzero(original_z != variant_z).item()
        ),
    }


def constrain_targets(
    prediction: FloatArray,
    joint_positions: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    config: BCAblationConfig,
) -> dict[str, Any]:
    """Apply only explicitly configured action interventions."""
    for name, values in (
        ("prediction", prediction),
        ("joint positions", joint_positions),
        ("lower limits", lower),
        ("upper limits", upper),
    ):
        validate_vector(values, ACTION_DIM, name)

    if np.any(lower > upper):
        raise ValueError("Invalid actuator limits")

    targets = prediction.copy()

    if config.max_target_displacement_rad is not None:
        displacement = np.asarray(
            config.max_target_displacement_rad,
            dtype=np.float64,
        )

        targets = np.clip(
            targets,
            joint_positions - displacement,
            joint_positions + displacement,
        )

    after_displacement = targets.copy()

    if config.project_actuator_limits:
        targets = np.clip(targets, lower, upper)

    # Final validation is not optional.
    within_limits = bool(
        np.all(targets >= lower)
        and np.all(targets <= upper)
    )

    displacement_ok = True

    if config.max_target_displacement_rad is not None:
        displacement_ok = bool(
            np.all(
                np.abs(targets - joint_positions)
                <= displacement + 1e-12
            )
        )

    return {
        "unconstrained_targets_rad": prediction.tolist(),
        "after_displacement_constraint_rad": (
            after_displacement.tolist()
        ),
        "proposed_targets_rad": targets.tolist(),
        "joint_positions_rad": joint_positions.tolist(),
        "joint_lower_limits_rad": lower.tolist(),
        "joint_upper_limits_rad": upper.tolist(),
        "raw_outside_actuator_limits": bool(
            np.any(prediction < lower)
            or np.any(prediction > upper)
        ),
        "displacement_constraint_changed": bool(
            np.any(after_displacement != prediction)
        ),
        "actuator_projection_changed": bool(
            np.any(targets != after_displacement)
        ),
        "command_modified": bool(
            np.any(targets != prediction)
        ),
        "within_actuator_limits": within_limits,
        "within_displacement_constraint": displacement_ok,
        "eligible_for_execution": (
            within_limits and displacement_ok
        ),
        "target_correction_rad": (
            targets - prediction
        ).tolist(),
        "target_displacement_rad": (
            targets - joint_positions
        ).tolist(),
    }


def build_ablation_variants(
    training_max_displacement_rad: tuple[float, ...],
) -> tuple[BCAblationConfig, ...]:
    """Construct the explicitly declared initial experiment matrix."""
    floors = (
        *((0.001,) * 7),
        *((0.01,) * 7),
        *((0.001,) * 3),
        *((0.1,) * 3),
        *((0.001,) * 3),
    )

    return (
        BCAblationConfig(name="A0_baseline"),
        BCAblationConfig(
            name="A1_observation_clip",
            observation_clip=5.0,
        ),
        BCAblationConfig(
            name="A2_normalization_floor",
            observation_std_floor=floors,
        ),
        BCAblationConfig(
            name="A3_wrench_mean",
            replace_wrench_with_mean=True,
        ),
        BCAblationConfig(
            name="A4_actuator_projection",
            project_actuator_limits=True,
        ),
        BCAblationConfig(
            name="A5_displacement_constraint",
            max_target_displacement_rad=(
                training_max_displacement_rad
            ),
        ),
        BCAblationConfig(
            name="A6_clip_and_displacement",
            observation_clip=5.0,
            max_target_displacement_rad=(
                training_max_displacement_rad
            ),
        ),
    )
