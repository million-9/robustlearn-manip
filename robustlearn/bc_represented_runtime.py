"""Connect represented BC policies to the validated rollout runtime."""

from typing import Any

import numpy as np
import torch

from robustlearn.bc_ablation import (
    BCAblationConfig,
    ObservationArray,
    validate_vector,
)
from robustlearn.bc_dataset import ACTION_DIM, OBSERVATION_DIM
from robustlearn.bc_representation import select_observations
from robustlearn.bc_represented_inference import BCRepresentedInference


def validate_represented_runtime(
    config: BCAblationConfig,
) -> None:
    """Reject legacy observation interventions for represented policies."""
    if config.changes_observation:
        raise ValueError(
            "Represented policies require checkpoint-defined observation "
            "normalization; legacy observation interventions are unsupported"
        )


def predict_represented_targets(
    policy: BCRepresentedInference,
    observation: ObservationArray,
    config: BCAblationConfig,
) -> dict[str, Any]:
    """Record learned predictions before any runtime action constraints."""
    validate_represented_runtime(config)

    validate_vector(
        observation,
        OBSERVATION_DIM,
        "canonical observation",
    )

    tensor = torch.from_numpy(observation.copy())

    selected = select_observations(
        tensor,
        policy.representation,
    )

    normalized = (
        policy.normalization.normalize_observation(selected)
    )

    absolute_targets = policy.predict(observation)

    validate_vector(
        absolute_targets,
        ACTION_DIM,
        "absolute prediction",
    )

    displacement = (
        absolute_targets.astype(np.float64)
        - observation[:ACTION_DIM].astype(np.float64)
    )

    return {
        "observation": observation.tolist(),
        "representation": policy.representation.name,
        "observation_indices": list(
            policy.representation.observation_indices
        ),
        "action_mode": policy.representation.action_mode,
        "selected_observation": selected.tolist(),
        "original_normalized_observation": normalized.tolist(),
        "variant_normalized_observation": normalized.tolist(),
        "effective_observation_scale": (
            policy.normalization.observation_std.tolist()
        ),
        "raw_policy_targets_rad": absolute_targets.tolist(),
        "variant_policy_targets_rad": absolute_targets.tolist(),
        "decoded_target_displacement_rad": displacement.tolist(),
        "observation_intervention_active": False,
        "normalized_feature_change_count": 0,
    }
