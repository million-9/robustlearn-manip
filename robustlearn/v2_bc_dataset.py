"""Read-only V2 demonstration dataset and training-only normalization.

This module does not admit a release candidate for model training,
modify physical actions, or modify the historical BC dataset.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from robustlearn.v2_dataset_validation import (
    file_digest,
    read_json,
    validate_release_candidate,
)
from robustlearn.v2_demonstration_contract import (
    canonical_sha256,
    demonstration_contract_sha256,
)

NORMALIZATION_VERSION = "v2_training_normalization_1"

OBSERVATION_DIM = 33
ACTION_DIM = 7

EXPECTED_COUNTS = {
    "train": (245, 15779),
    "validation": (53, 3425),
    "test": (52, 3365),
}

Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SampleIdentity:
    """Immutable row-level source identity."""

    scenario_id: str
    candidate_index: int
    candidate_sha256: str
    expert_phase: str
    interval_index: int
    decision_physics_step: int


@dataclass(frozen=True, slots=True)
class V2SplitSamples:
    """Read-only view of canonical expert decision samples."""

    split: str
    dataset_sha256: str
    split_sha256: str
    episode_ids: tuple[str, ...]
    identities: tuple[SampleIdentity, ...]
    observations: Float32Array
    residual_actions_rad: Float64Array

    def __post_init__(self) -> None:
        if self.split not in EXPECTED_COUNTS:
            raise ValueError("Invalid dataset split")

        if self.observations.dtype != np.float32:
            raise ValueError("Observation dtype must be float32")

        if self.residual_actions_rad.dtype != np.float64:
            raise ValueError("Physical action dtype must be float64")

        count = len(self.identities)

        if not count:
            raise ValueError("Empty split")

        if self.observations.shape != (count, OBSERVATION_DIM):
            raise ValueError("Invalid observation shape")

        if self.residual_actions_rad.shape != (count, ACTION_DIM):
            raise ValueError("Invalid action shape")

        if not np.all(np.isfinite(self.observations)):
            raise ValueError("Nonfinite observation")

        if not np.all(np.isfinite(self.residual_actions_rad)):
            raise ValueError("Nonfinite action")

        if len(set(self.episode_ids)) != len(self.episode_ids):
            raise ValueError("Duplicate episode identity")

        if {item.scenario_id for item in self.identities} != set(self.episode_ids):
            raise ValueError("Sample and episode identities differ")

        if len({item.candidate_sha256 for item in self.identities}) != count:
            raise ValueError("Duplicate candidate identity")

        # Immutable byte-backed arrays avoid accidental in-place changes.
        observations = np.frombuffer(
            self.observations.tobytes(),
            dtype=np.float32,
        ).reshape(count, OBSERVATION_DIM)

        actions = np.frombuffer(
            self.residual_actions_rad.tobytes(),
            dtype=np.float64,
        ).reshape(count, ACTION_DIM)

        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "residual_actions_rad", actions)

    def __len__(self) -> int:
        return len(self.identities)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[Float32Array, Float64Array]:
        return self.observations[index], self.residual_actions_rad[index]

    @property
    def sample_identity_sha256(self) -> str:
        return canonical_sha256([asdict(identity) for identity in self.identities])


def load_split(
    root: Path,
    *,
    split: str,
    expected_dataset_sha256: str,
    expected_split_sha256: str,
) -> V2SplitSamples:
    """Validate the release candidate and load one canonical split."""

    if split not in EXPECTED_COUNTS:
        raise ValueError("Invalid dataset split")

    validate_release_candidate(
        root,
        expected_dataset_sha256=expected_dataset_sha256,
        expected_split_sha256=expected_split_sha256,
    )

    manifest: Any = read_json(root / "dataset_manifest.json")

    episode_hashes = manifest["episode_sha256"]
    artifact_hashes = manifest["artifact_sha256"]

    if canonical_sha256({**episode_hashes, **artifact_hashes}) != expected_dataset_sha256:
        raise ValueError("Dataset fingerprint changed")

    if file_digest(root / "splits.json") != expected_split_sha256:
        raise ValueError("Frozen split fingerprint changed")

    episode_ids: list[str] = []
    identities: list[SampleIdentity] = []
    observation_rows: list[list[float]] = []
    action_rows: list[list[float]] = []

    for relative_path, expected_digest in sorted(episode_hashes.items()):
        path = root / relative_path

        if file_digest(path) != expected_digest:
            raise ValueError("Episode fingerprint changed")

        episode: Any = read_json(path)

        if file_digest(path) != expected_digest:
            raise ValueError("Episode changed during loading")

        # Other splits are inspected for membership, not accumulated
        # into the numerical arrays used for normalization.
        if episode["split"] != split:
            continue

        scenario_id = episode["scenario_id"]
        episode_ids.append(scenario_id)

        for envelope in episode["candidate_payloads"]:
            candidate = envelope["candidate"]

            identities.append(
                SampleIdentity(
                    scenario_id=scenario_id,
                    candidate_index=envelope["candidate_index"],
                    candidate_sha256=envelope["candidate_sha256"],
                    expert_phase=candidate["expert_phase"],
                    interval_index=candidate["interval_index"],
                    decision_physics_step=candidate["decision_physics_step"],
                )
            )

            observation_rows.append(candidate["observation"])
            action_rows.append(candidate["residual_action_rad"])

    expected_episodes, expected_samples = EXPECTED_COUNTS[split]

    if len(episode_ids) != expected_episodes:
        raise ValueError("Unexpected split episode count")

    if len(identities) != expected_samples:
        raise ValueError("Unexpected split sample count")

    return V2SplitSamples(
        split=split,
        dataset_sha256=expected_dataset_sha256,
        split_sha256=expected_split_sha256,
        episode_ids=tuple(episode_ids),
        identities=tuple(identities),
        observations=np.asarray(
            observation_rows,
            dtype=np.float32,
        ),
        residual_actions_rad=np.asarray(
            action_rows,
            dtype=np.float64,
        ),
    )


def _validated_vector(
    values: tuple[float, ...],
    dimension: int,
    *,
    positive: bool = False,
) -> Float64Array:
    array = np.asarray(values, dtype=np.float64)

    if array.shape != (dimension,):
        raise ValueError("Invalid normalization parameter dimension")

    if not np.all(np.isfinite(array)):
        raise ValueError("Nonfinite normalization parameter")

    if positive and np.any(array <= 0):
        raise ValueError("Zero or negative normalization scale")

    return array


def _validated_input(
    values: ArrayLike,
    dimension: int,
) -> Float64Array:
    raw = np.asarray(values)

    if raw.dtype.kind not in "fiu":
        raise ValueError("Invalid numeric input")

    array = np.asarray(raw, dtype=np.float64)

    if array.ndim not in (1, 2) or array.shape[-1] != dimension:
        raise ValueError("Invalid normalization input dimension")

    if not np.all(np.isfinite(array)):
        raise ValueError("Nonfinite normalization input")

    return array


def _finite_output(values: Float64Array) -> Float64Array:
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite normalization output")
    return values


@dataclass(frozen=True, slots=True)
class V2Normalization:
    """Float64 statistics fitted exclusively from training samples."""

    observation_mean: tuple[float, ...]
    observation_std: tuple[float, ...]
    action_mean_rad: tuple[float, ...]
    action_std_rad: tuple[float, ...]

    def __post_init__(self) -> None:
        _validated_vector(self.observation_mean, OBSERVATION_DIM)
        _validated_vector(
            self.observation_std,
            OBSERVATION_DIM,
            positive=True,
        )

        _validated_vector(self.action_mean_rad, ACTION_DIM)
        _validated_vector(
            self.action_std_rad,
            ACTION_DIM,
            positive=True,
        )

    def normalize_observation(self, values: ArrayLike) -> Float64Array:
        array = _validated_input(values, OBSERVATION_DIM)
        result = (array - np.asarray(self.observation_mean)) / np.asarray(self.observation_std)

        return _finite_output(result)

    def denormalize_observation(self, values: ArrayLike) -> Float64Array:
        array = _validated_input(values, OBSERVATION_DIM)
        result = array * np.asarray(self.observation_std) + np.asarray(self.observation_mean)

        return _finite_output(result)

    def normalize_action(self, values: ArrayLike) -> Float64Array:
        array = _validated_input(values, ACTION_DIM)
        result = (array - np.asarray(self.action_mean_rad)) / np.asarray(self.action_std_rad)

        return _finite_output(result)

    def denormalize_action(self, values: ArrayLike) -> Float64Array:
        array = _validated_input(values, ACTION_DIM)
        result = array * np.asarray(self.action_std_rad) + np.asarray(self.action_mean_rad)

        return _finite_output(result)


def _fit_training_samples(samples: V2SplitSamples) -> V2Normalization:
    if samples.split != "train":
        raise ValueError("Normalization requires the training split")

    observations = samples.observations.astype(np.float64)
    actions = samples.residual_actions_rad

    return V2Normalization(
        observation_mean=tuple(float(value) for value in observations.mean(axis=0)),
        observation_std=tuple(float(value) for value in observations.std(axis=0, ddof=0)),
        action_mean_rad=tuple(float(value) for value in actions.mean(axis=0)),
        action_std_rad=tuple(float(value) for value in actions.std(axis=0, ddof=0)),
    )


def fit_training_normalization(
    root: Path,
    *,
    expected_dataset_sha256: str,
    expected_split_sha256: str,
) -> dict[str, object]:
    """Fit the externally fingerprinted canonical training population."""

    samples = load_split(
        root,
        split="train",
        expected_dataset_sha256=expected_dataset_sha256,
        expected_split_sha256=expected_split_sha256,
    )

    normalization = _fit_training_samples(samples)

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
        "parameters": asdict(normalization),
    }
