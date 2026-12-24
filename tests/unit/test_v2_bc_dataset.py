"""V2 BC dataset and normalization regression tests."""

from pathlib import Path

import numpy as np
import pytest

from robustlearn.v2_bc_dataset import (
    SampleIdentity,
    V2Normalization,
    V2SplitSamples,
    _fit_training_samples,
    load_split,
)


def make_samples(split: str = "train") -> V2SplitSamples:
    observations = np.stack(
        [
            np.zeros(33, dtype=np.float32),
            np.ones(33, dtype=np.float32),
            np.full(33, 2.0, dtype=np.float32),
        ]
    )

    actions = np.stack(
        [
            np.zeros(7, dtype=np.float64),
            np.full(7, 0.01, dtype=np.float64),
            np.full(7, 0.02, dtype=np.float64),
        ]
    )

    identities = tuple(
        SampleIdentity(
            scenario_id="synthetic-episode",
            candidate_index=index,
            candidate_sha256=f"{index + 1:064x}",
            expert_phase="align",
            interval_index=index,
            decision_physics_step=index * 80,
        )
        for index in range(3)
    )

    return V2SplitSamples(
        split=split,
        dataset_sha256="a" * 64,
        split_sha256="b" * 64,
        episode_ids=("synthetic-episode",),
        identities=identities,
        observations=observations,
        residual_actions_rad=actions,
    )


def test_canonical_dtypes() -> None:
    samples = make_samples()
    assert samples.observations.dtype == np.float32
    assert samples.residual_actions_rad.dtype == np.float64


def test_read_only_storage() -> None:
    samples = make_samples()

    with pytest.raises(ValueError):
        samples.observations[0, 0] = 100

    with pytest.raises(ValueError):
        samples.residual_actions_rad[0, 0] = 100

    with pytest.raises(ValueError):
        samples.observations.setflags(write=True)


def test_sample_identity_fingerprint_deterministic() -> None:
    assert make_samples().sample_identity_sha256 == make_samples().sample_identity_sha256


def test_training_population_statistics() -> None:
    fitted = _fit_training_samples(make_samples())

    np.testing.assert_allclose(
        fitted.observation_mean,
        np.ones(33),
    )

    np.testing.assert_allclose(
        fitted.observation_std,
        np.full(33, np.sqrt(2.0 / 3.0)),
    )

    np.testing.assert_allclose(
        fitted.action_mean_rad,
        np.full(7, 0.01),
    )

    np.testing.assert_allclose(
        fitted.action_std_rad,
        np.full(7, 0.01 * np.sqrt(2.0 / 3.0)),
    )


@pytest.mark.parametrize("split", ["validation", "test"])
def test_nontraining_normalization_rejected(split: str) -> None:
    with pytest.raises(ValueError, match="training split"):
        _fit_training_samples(make_samples(split))


def test_observation_roundtrip() -> None:
    samples = make_samples()
    fitted = _fit_training_samples(samples)

    normalized = fitted.normalize_observation(samples.observations)

    reconstructed = fitted.denormalize_observation(normalized)

    np.testing.assert_allclose(
        reconstructed,
        samples.observations,
        rtol=0,
        atol=1e-14,
    )


def test_action_roundtrip() -> None:
    samples = make_samples()
    fitted = _fit_training_samples(samples)

    normalized = fitted.normalize_action(samples.residual_actions_rad)

    reconstructed = fitted.denormalize_action(normalized)

    np.testing.assert_allclose(
        reconstructed,
        samples.residual_actions_rad,
        rtol=0,
        atol=1e-14,
    )


def test_single_sample_normalization() -> None:
    samples = make_samples()
    fitted = _fit_training_samples(samples)

    assert fitted.normalize_observation(samples.observations[0]).shape == (33,)

    assert fitted.normalize_action(samples.residual_actions_rad[0]).shape == (7,)


def test_no_implicit_action_clipping() -> None:
    fitted = _fit_training_samples(make_samples())

    actions = np.full(7, 0.5)

    normalized = fitted.normalize_action(actions)

    assert np.all(normalized > 1.0)

    np.testing.assert_allclose(
        fitted.denormalize_action(normalized),
        actions,
    )


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_invalid_scale_rejected(scale: float) -> None:
    with pytest.raises(ValueError, match="normalization scale"):
        V2Normalization(
            observation_mean=(0.0,) * 33,
            observation_std=(scale,) * 33,
            action_mean_rad=(0.0,) * 7,
            action_std_rad=(1.0,) * 7,
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_rejected(value: float) -> None:
    fitted = _fit_training_samples(make_samples())

    with pytest.raises(ValueError, match="Nonfinite"):
        fitted.normalize_observation(np.full(33, value))

    with pytest.raises(ValueError, match="Nonfinite"):
        fitted.normalize_action(np.full(7, value))


def test_wrong_dimensions_rejected() -> None:
    fitted = _fit_training_samples(make_samples())

    with pytest.raises(ValueError, match="dimension"):
        fitted.normalize_observation(np.zeros(32))

    with pytest.raises(ValueError, match="dimension"):
        fitted.normalize_action(np.zeros(6))


def test_invalid_split_rejected_before_io(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid dataset split"):
        load_split(
            tmp_path / "nonexistent",
            split="combined",
            expected_dataset_sha256="a" * 64,
            expected_split_sha256="b" * 64,
        )


def test_source_arrays_unchanged() -> None:
    samples = make_samples()

    original_observations = samples.observations.copy()
    original_actions = samples.residual_actions_rad.copy()

    fitted = _fit_training_samples(samples)

    fitted.normalize_observation(samples.observations)
    fitted.normalize_action(samples.residual_actions_rad)

    np.testing.assert_array_equal(
        samples.observations,
        original_observations,
    )

    np.testing.assert_array_equal(
        samples.residual_actions_rad,
        original_actions,
    )
