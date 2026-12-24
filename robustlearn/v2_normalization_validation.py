"""Externally anchored verification of V2 normalization artifacts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from robustlearn.v2_bc_dataset import (
    ACTION_DIM,
    NORMALIZATION_VERSION,
    OBSERVATION_DIM,
    V2Normalization,
    V2SplitSamples,
    load_split,
)
from robustlearn.v2_dataset_validation import (
    file_digest,
    read_json,
)
from robustlearn.v2_demonstration_contract import (
    canonical_sha256,
    demonstration_contract_sha256,
    require_sha256,
)

STATISTICS_RTOL = 1e-10
STATISTICS_ATOL = 1e-14


class NormalizationValidationError(ValueError):
    """Invalid or inconsistent normalization artifact."""


def _expected_metadata(
    samples: V2SplitSamples,
) -> dict[str, object]:
    if samples.split != "train":
        raise NormalizationValidationError("Normalization verification requires training samples")

    return {
        "normalization_version": NORMALIZATION_VERSION,
        "dataset_version": "v2.0",
        "dataset_sha256": samples.dataset_sha256,
        "split_sha256": samples.split_sha256,
        "demonstration_contract_sha256": (demonstration_contract_sha256()),
        "fit_split": "train",
        "training_episode_count": len(samples.episode_ids),
        "training_sample_count": len(samples),
        "training_episode_identity_sha256": canonical_sha256(samples.episode_ids),
        "training_sample_identity_sha256": (samples.sample_identity_sha256),
        "observation_dimension": OBSERVATION_DIM,
        "action_dimension": ACTION_DIM,
        "observation_dtype": "float32",
        "physical_action_dtype": "float64",
        "normalization_dtype": "float64",
        "action_mode": "residual",
        "algorithm": "per_dimension_z_score",
        "standard_deviation_ddof": 0,
        "zero_variance_policy": "reject",
        "implicit_clipping": False,
        "validation_samples_used": 0,
        "test_samples_used": 0,
        "normalization_fitted": True,
        "dataset_accepted": False,
    }


def _parameter_vector(
    value: object,
    dimension: int,
    name: str,
) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != dimension:
        raise NormalizationValidationError(f"Invalid parameter dimension: {name}")

    if any(type(item) is not float or not math.isfinite(item) for item in value):
        raise NormalizationValidationError(f"Invalid finite float parameter: {name}")

    return tuple(float(item) for item in value)


def _reference_statistics(
    values: ArrayLike,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    array = np.asarray(values, dtype=np.float64)

    if array.ndim != 2 or not len(array):
        raise NormalizationValidationError("Invalid reference statistics population")

    means: list[float] = []
    deviations: list[float] = []

    for column in array.T:
        data = [float(item) for item in column]

        if not all(math.isfinite(item) for item in data):
            raise NormalizationValidationError("Nonfinite reference population")

        mean = math.fsum(data) / len(data)

        variance = math.fsum((item - mean) ** 2 for item in data) / len(data)

        means.append(mean)
        deviations.append(math.sqrt(variance))

    return tuple(means), tuple(deviations)


def _require_statistics(
    observed: tuple[float, ...],
    reference: tuple[float, ...],
    name: str,
) -> None:
    if not np.allclose(
        observed,
        reference,
        rtol=STATISTICS_RTOL,
        atol=STATISTICS_ATOL,
    ):
        raise NormalizationValidationError(f"Training statistics mismatch: {name}")


def _verify_record(
    payload: object,
    samples: V2SplitSamples,
) -> V2Normalization:
    if not isinstance(payload, dict):
        raise NormalizationValidationError("Normalization artifact must be a mapping")

    expected = _expected_metadata(samples)

    if set(payload) != set(expected) | {"parameters"}:
        raise NormalizationValidationError("Unexpected normalization artifact fields")

    for key, expected_value in expected.items():
        actual = payload[key]

        if type(actual) is not type(expected_value) or actual != expected_value:
            raise NormalizationValidationError(f"Normalization metadata mismatch: {key}")

    parameters = payload["parameters"]

    required_parameters = {
        "observation_mean",
        "observation_std",
        "action_mean_rad",
        "action_std_rad",
    }

    if not isinstance(parameters, dict) or set(parameters) != required_parameters:
        raise NormalizationValidationError("Unexpected normalization parameter fields")

    normalization = V2Normalization(
        observation_mean=_parameter_vector(
            parameters["observation_mean"],
            OBSERVATION_DIM,
            "observation_mean",
        ),
        observation_std=_parameter_vector(
            parameters["observation_std"],
            OBSERVATION_DIM,
            "observation_std",
        ),
        action_mean_rad=_parameter_vector(
            parameters["action_mean_rad"],
            ACTION_DIM,
            "action_mean_rad",
        ),
        action_std_rad=_parameter_vector(
            parameters["action_std_rad"],
            ACTION_DIM,
            "action_std_rad",
        ),
    )

    observation_mean, observation_std = _reference_statistics(samples.observations)

    action_mean, action_std = _reference_statistics(samples.residual_actions_rad)

    if any(value <= 0 for value in (*observation_std, *action_std)):
        raise NormalizationValidationError("Reference population contains zero variance")

    _require_statistics(
        normalization.observation_mean,
        observation_mean,
        "observation_mean",
    )

    _require_statistics(
        normalization.observation_std,
        observation_std,
        "observation_std",
    )

    _require_statistics(
        normalization.action_mean_rad,
        action_mean,
        "action_mean_rad",
    )

    _require_statistics(
        normalization.action_std_rad,
        action_std,
        "action_std_rad",
    )

    return normalization


def load_verified_normalization(
    dataset_root: Path,
    normalization_path: Path,
    *,
    expected_dataset_sha256: str,
    expected_split_sha256: str,
    expected_normalization_sha256: str,
) -> V2Normalization:
    """Authenticate and independently verify training-only statistics.

    This checks a release candidate without granting dataset acceptance.
    The trusted fingerprints must originate outside the artifact.
    """

    require_sha256(
        expected_normalization_sha256,
        "normalization",
    )

    if normalization_path.is_symlink() or not normalization_path.is_file():
        raise NormalizationValidationError("Invalid normalization artifact path")

    if file_digest(normalization_path) != expected_normalization_sha256:
        raise NormalizationValidationError("External normalization fingerprint mismatch")

    payload = read_json(normalization_path)

    if file_digest(normalization_path) != expected_normalization_sha256:
        raise NormalizationValidationError("Normalization artifact changed during loading")

    samples = load_split(
        dataset_root,
        split="train",
        expected_dataset_sha256=expected_dataset_sha256,
        expected_split_sha256=expected_split_sha256,
    )

    return _verify_record(payload, samples)
