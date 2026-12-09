"""Explicit observation and action representations for BC retraining."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import Dataset

from robustlearn.bc_dataset import (
    ACTION_DIM,
    OBSERVATION_DIM,
    BCDataset,
    BCNormalization,
)

ActionMode = Literal["absolute", "residual"]

ALL_FEATURES = tuple(range(OBSERVATION_DIM))
NO_WRENCH_FEATURES = tuple(range(17))
POSITION_FEATURES = (*range(7), *range(14, 17))

ROBUST_OBSERVATION_FLOORS = (
    *((0.001,) * 7),
    *((0.01,) * 7),
    *((0.001,) * 3),
    *((0.1,) * 3),
    *((0.001,) * 3),
)


@dataclass(frozen=True)
class BCRepresentationConfig:
    """Declare the physical semantics of a learned policy."""

    name: str
    observation_indices: tuple[int, ...] = ALL_FEATURES
    action_mode: ActionMode = "absolute"
    observation_std_floor: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Representation name must not be empty")

        indices = self.observation_indices

        if not isinstance(indices, tuple) or not indices:
            raise ValueError("Observation indices must be a nonempty tuple")

        if any(
            type(index) is not int
            or index < 0
            or index >= OBSERVATION_DIM
            for index in indices
        ):
            raise ValueError("Invalid observation index")

        if tuple(sorted(set(indices))) != indices:
            raise ValueError(
                "Observation indices must be unique and ordered"
            )

        if not set(range(ACTION_DIM)).issubset(indices):
            raise ValueError("All joint positions must be retained")

        if self.action_mode not in ("absolute", "residual"):
            raise ValueError("Unsupported action representation")

        floors = self.observation_std_floor

        if floors is not None:
            if (
                not isinstance(floors, tuple)
                or len(floors) != OBSERVATION_DIM
            ):
                raise ValueError("Invalid observation floor dimensions")

            if any(
                not math.isfinite(value) or value <= 0
                for value in floors
            ):
                raise ValueError("Invalid observation scale floor")

    @property
    def observation_dim(self) -> int:
        return len(self.observation_indices)


def build_training_representations() -> tuple[BCRepresentationConfig, ...]:
    """Return the predeclared representation experiment matrix."""
    return (
        BCRepresentationConfig(name="P0_original"),
        BCRepresentationConfig(
            name="P1_robust_normalization",
            observation_std_floor=ROBUST_OBSERVATION_FLOORS,
        ),
        BCRepresentationConfig(
            name="P2_no_wrench",
            observation_indices=NO_WRENCH_FEATURES,
            observation_std_floor=ROBUST_OBSERVATION_FLOORS,
        ),
        BCRepresentationConfig(
            name="P3_position_only",
            observation_indices=POSITION_FEATURES,
            observation_std_floor=ROBUST_OBSERVATION_FLOORS,
        ),
        BCRepresentationConfig(
            name="P4_residual",
            action_mode="residual",
            observation_std_floor=ROBUST_OBSERVATION_FLOORS,
        ),
        BCRepresentationConfig(
            name="P5_residual_no_wrench",
            observation_indices=NO_WRENCH_FEATURES,
            action_mode="residual",
            observation_std_floor=ROBUST_OBSERVATION_FLOORS,
        ),
        BCRepresentationConfig(
            name="P6_residual_position_only",
            observation_indices=POSITION_FEATURES,
            action_mode="residual",
            observation_std_floor=ROBUST_OBSERVATION_FLOORS,
        ),
    )


def validate_tensor(
    values: torch.Tensor,
    dimension: int,
    name: str,
) -> None:
    """Validate single samples and batches without changing their values."""
    if values.ndim not in (1, 2):
        raise ValueError(f"Invalid {name} rank")

    if values.shape[-1] != dimension:
        raise ValueError(f"Invalid {name} dimension")

    if values.numel() == 0:
        raise ValueError(f"Empty {name}")

    if not torch.is_floating_point(values):
        raise ValueError(f"{name} must be floating point")

    if not bool(torch.isfinite(values).all()):
        raise ValueError(f"Nonfinite {name}")


def select_observations(
    observations: torch.Tensor,
    config: BCRepresentationConfig,
) -> torch.Tensor:
    """Select features from the canonical 23-dimensional observation."""
    validate_tensor(
        observations,
        OBSERVATION_DIM,
        "observations",
    )

    return observations[
        ..., list(config.observation_indices)
    ]


def encode_actions(
    observations: torch.Tensor,
    absolute_targets: torch.Tensor,
    config: BCRepresentationConfig,
) -> torch.Tensor:
    """Convert absolute expert targets to the declared learning space."""
    validate_tensor(
        observations,
        OBSERVATION_DIM,
        "observations",
    )

    validate_tensor(
        absolute_targets,
        ACTION_DIM,
        "absolute targets",
    )

    if observations.shape[:-1] != absolute_targets.shape[:-1]:
        raise ValueError("Observation/action batch mismatch")

    if config.action_mode == "absolute":
        return absolute_targets.clone()

    result = (
        absolute_targets - observations[..., :ACTION_DIM]
    )

    validate_tensor(result, ACTION_DIM, "encoded actions")

    return result


def decode_actions(
    observations: torch.Tensor,
    represented_actions: torch.Tensor,
    config: BCRepresentationConfig,
) -> torch.Tensor:
    """Reconstruct absolute actuator targets from physical action values."""
    validate_tensor(
        observations,
        OBSERVATION_DIM,
        "observations",
    )

    validate_tensor(
        represented_actions,
        ACTION_DIM,
        "represented actions",
    )

    if observations.shape[:-1] != represented_actions.shape[:-1]:
        raise ValueError("Observation/action batch mismatch")

    if config.action_mode == "absolute":
        return represented_actions.clone()

    result = (
        observations[..., :ACTION_DIM] + represented_actions
    )

    validate_tensor(result, ACTION_DIM, "decoded actions")

    return result


def fit_representation_normalization(
    dataset: BCDataset,
    config: BCRepresentationConfig,
) -> BCNormalization:
    """Fit statistics only from the canonical training partition."""
    if dataset.split != "train":
        raise ValueError("Normalization requires the training split")

    observations = select_observations(
        dataset.observations,
        config,
    ).to(torch.float64)

    actions = encode_actions(
        dataset.observations,
        dataset.actions,
        config,
    ).to(torch.float64)

    observation_mean = observations.mean(dim=0)
    action_mean = actions.mean(dim=0)

    observation_std = observations.std(
        dim=0,
        unbiased=False,
    )

    action_std = actions.std(
        dim=0,
        unbiased=False,
    )

    if config.observation_std_floor is None:
        # Preserve the original normalization convention.
        observation_std = torch.where(
            observation_std > 1e-8,
            observation_std,
            torch.ones_like(observation_std),
        )
    else:
        floors = torch.tensor(
            config.observation_std_floor,
            dtype=torch.float64,
        )[list(config.observation_indices)]

        observation_std = torch.maximum(
            observation_std,
            floors,
        )

    action_std = torch.where(
        action_std > 1e-8,
        action_std,
        torch.ones_like(action_std),
    )

    return BCNormalization(
        observation_mean=observation_mean.float(),
        observation_std=observation_std.float(),
        action_mean=action_mean.float(),
        action_std=action_std.float(),
    )


class RepresentedBCDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor]]
):
    """Normalized read-only learning view over canonical samples."""

    def __init__(
        self,
        dataset: BCDataset,
        config: BCRepresentationConfig,
        normalization: BCNormalization,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.normalization = normalization
        self.split = dataset.split

        observations = select_observations(
            dataset.observations,
            config,
        )

        actions = encode_actions(
            dataset.observations,
            dataset.actions,
            config,
        )

        for value, dimension, name in (
            (
                normalization.observation_mean,
                config.observation_dim,
                "observation mean",
            ),
            (
                normalization.observation_std,
                config.observation_dim,
                "observation scale",
            ),
            (
                normalization.action_mean,
                ACTION_DIM,
                "action mean",
            ),
            (
                normalization.action_std,
                ACTION_DIM,
                "action scale",
            ),
        ):
            validate_tensor(value, dimension, name)

            if value.ndim != 1:
                raise ValueError(f"Invalid {name} rank")

        if (
            not bool((normalization.observation_std > 0).all())
            or not bool((normalization.action_std > 0).all())
        ):
            raise ValueError("Normalization scales must be positive")

        self.observations = normalization.normalize_observation(
            observations
        )

        self.actions = normalization.normalize_action(actions)

        validate_tensor(
            self.observations,
            config.observation_dim,
            "normalized observations",
        )

        validate_tensor(
            self.actions,
            ACTION_DIM,
            "normalized actions",
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.observations[index], self.actions[index]


def make_represented_dataloader(
    dataset: RepresentedBCDataset,
    *,
    batch_size: int = 256,
    seed: int = 42,
) -> torch.utils.data.DataLoader[
    tuple[torch.Tensor, torch.Tensor]
]:
    """Retain deterministic ordering and train-only shuffling."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Invalid batch size")

    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid seed")

    generator = torch.Generator()
    generator.manual_seed(seed)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=dataset.split == "train",
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def representation_from_metadata(
    metadata: object,
) -> BCRepresentationConfig:
    """Restore explicitly declared checkpoint representation semantics."""
    if not isinstance(metadata, dict):
        raise ValueError("Missing or invalid representation metadata")

    expected_keys = {
        "name",
        "observation_indices",
        "action_mode",
        "observation_std_floor",
    }

    if set(metadata) != expected_keys:
        raise ValueError("Invalid representation metadata fields")

    name = metadata["name"]
    indices = metadata["observation_indices"]
    action_mode = metadata["action_mode"]
    floors = metadata["observation_std_floor"]

    if not isinstance(name, str):
        raise ValueError("Invalid representation name")

    if not isinstance(indices, (list, tuple)):
        raise ValueError("Invalid representation indices")

    if any(type(index) is not int for index in indices):
        raise ValueError("Invalid representation index type")

    mode: ActionMode

    if action_mode == "absolute":
        mode = "absolute"
    elif action_mode == "residual":
        mode = "residual"
    else:
        raise ValueError("Invalid checkpoint action semantics")

    floor_values: tuple[float, ...] | None = None

    if floors is not None:
        if not isinstance(floors, (list, tuple)):
            raise ValueError("Invalid checkpoint observation floors")

        if any(type(value) not in (int, float) for value in floors):
            raise ValueError("Invalid checkpoint floor type")

        floor_values = tuple(float(value) for value in floors)

    return BCRepresentationConfig(
        name=name,
        observation_indices=tuple(indices),
        action_mode=mode,
        observation_std_floor=floor_values,
    )
