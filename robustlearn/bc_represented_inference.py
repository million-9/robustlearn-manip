"""Decode explicitly represented BC predictions into absolute targets."""

from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from robustlearn.bc_dataset import ACTION_DIM, OBSERVATION_DIM
from robustlearn.bc_representation import (
    decode_actions,
    representation_from_metadata,
    select_observations,
    validate_tensor,
)
from robustlearn.bc_training import restore_bc_training_checkpoint

FloatArray = NDArray[np.float32]


class BCRepresentedInference:
    """Restore a version-2 policy with explicit physical semantics."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        expected_dataset_sha256: str,
    ) -> None:
        if not expected_dataset_sha256:
            raise ValueError("Dataset fingerprint is required")

        (
            self.model,
            self.normalization,
            self.training_config,
            self.history,
            self.metadata,
        ) = restore_bc_training_checkpoint(
            checkpoint_path,
            device="cpu",
            expected_dataset_sha256=expected_dataset_sha256,
            allow_represented=True,
        )

        if self.metadata["format_version"] != 2:
            raise ValueError("Expected a version-2 represented checkpoint")

        self.representation = representation_from_metadata(
            self.metadata.get("representation")
        )

        floors = self.representation.observation_std_floor

        if floors is not None:
            selected_floors = torch.tensor(
                floors,
                dtype=self.normalization.observation_std.dtype,
            )[list(self.representation.observation_indices)]

            if not bool(
                (
                    self.normalization.observation_std
                    >= selected_floors
                ).all()
            ):
                raise ValueError("Checkpoint violates observation scale floors")

    def predict_tensor(
        self,
        observations: torch.Tensor,
    ) -> torch.Tensor:
        """Predict absolute targets for canonical single or batched inputs."""
        validate_tensor(
            observations,
            OBSERVATION_DIM,
            "canonical observations",
        )

        values = observations.detach().to(
            device="cpu",
            dtype=torch.float32,
        )

        with torch.inference_mode():
            selected = select_observations(
                values,
                self.representation,
            )

            normalized = (
                self.normalization.normalize_observation(selected)
            )

            validate_tensor(
                normalized,
                self.representation.observation_dim,
                "normalized observations",
            )

            prediction = self.model(normalized)

            physical_actions = (
                self.normalization.denormalize_action(prediction)
            )

            targets = decode_actions(
                values,
                physical_actions,
                self.representation,
            )

        validate_tensor(
            targets,
            ACTION_DIM,
            "absolute targets",
        )

        return targets

    def predict(
        self,
        observation: FloatArray,
    ) -> FloatArray:
        """Return seven absolute joint targets without implicit clipping."""
        values = np.asarray(
            observation,
            dtype=np.float32,
        )

        if values.shape != (OBSERVATION_DIM,):
            raise ValueError("Expected 23 canonical observation features")

        targets = self.predict_tensor(
            torch.from_numpy(values.copy())
        )

        result = targets.detach().cpu().numpy().astype(
            np.float32,
            copy=True,
        )

        if result.shape != (ACTION_DIM,):
            raise ValueError("Invalid absolute prediction dimensions")

        if not np.all(np.isfinite(result)):
            raise ValueError("Nonfinite absolute targets")

        return result

    def validation_metrics(
        self,
        observations: torch.Tensor,
        expert_targets: torch.Tensor,
    ) -> dict[str, float]:
        """Measure prediction accuracy in comparable physical units."""
        validate_tensor(
            expert_targets,
            ACTION_DIM,
            "expert targets",
        )

        predictions = self.predict_tensor(observations)

        if predictions.shape != expert_targets.shape:
            raise ValueError("Prediction and expert target shapes disagree")

        error = (
            predictions.to(torch.float64)
            - expert_targets.detach().cpu().to(torch.float64)
        )

        return {
            "mae_rad": float(error.abs().mean().item()),
            "rmse_rad": float(
                error.square().mean().sqrt().item()
            ),
            "max_absolute_error_rad": float(
                error.abs().max().item()
            ),
        }
