"""Regression tests for BC representation and normalization semantics."""

import pytest
import torch

from robustlearn.bc_dataset import BCNormalization
from robustlearn.bc_representation import (
    POSITION_FEATURES,
    ROBUST_OBSERVATION_FLOORS,
    BCRepresentationConfig,
    RepresentedBCDataset,
    build_training_representations,
    decode_actions,
    encode_actions,
    fit_representation_normalization,
    make_represented_dataloader,
    select_observations,
)


class SyntheticDataset:
    """Small deterministic canonical observation/action dataset."""

    def __init__(self, split="train"):
        generator = torch.Generator().manual_seed(7)

        self.split = split

        self.observations = torch.randn(
            32,
            23,
            generator=generator,
        ) * 0.001

        self.observations[:, 17:] *= 0.00001

        self.actions = (
            self.observations[:, :7]
            + torch.randn(
                32,
                7,
                generator=generator,
            ) * 0.0001
        )

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, index):
        return (
            self.observations[index],
            self.actions[index],
        )


@pytest.fixture
def dataset():
    return SyntheticDataset()


def test_experiment_matrix():
    variants = build_training_representations()

    assert len(variants) == 7

    assert [
        variant.observation_dim
        for variant in variants
    ] == [23, 23, 17, 10, 23, 17, 10]

    assert len({
        variant.name for variant in variants
    }) == 7

    assert [
        variant.action_mode for variant in variants
    ] == [
        "absolute",
        "absolute",
        "absolute",
        "absolute",
        "residual",
        "residual",
        "residual",
    ]


@pytest.mark.parametrize(
    "config",
    build_training_representations(),
    ids=lambda config: config.name,
)
def test_action_round_trip(dataset, config):
    encoded = encode_actions(
        dataset.observations,
        dataset.actions,
        config,
    )

    decoded = decode_actions(
        dataset.observations,
        encoded,
        config,
    )

    torch.testing.assert_close(
        decoded,
        dataset.actions,
        rtol=0,
        atol=1e-8,
    )


def test_residual_actions_are_target_minus_position(dataset):
    config = BCRepresentationConfig(
        name="residual",
        action_mode="residual",
    )

    encoded = encode_actions(
        dataset.observations,
        dataset.actions,
        config,
    )

    assert torch.equal(
        encoded,
        dataset.actions - dataset.observations[:, :7],
    )


def test_position_feature_order(dataset):
    config = BCRepresentationConfig(
        name="positions",
        observation_indices=POSITION_FEATURES,
    )

    selected = select_observations(
        dataset.observations,
        config,
    )

    expected = torch.cat(
        (
            dataset.observations[:, :7],
            dataset.observations[:, 14:17],
        ),
        dim=1,
    )

    assert torch.equal(selected, expected)


def test_original_normalization_exact_match(dataset):
    original = BCNormalization.fit(dataset)

    represented = fit_representation_normalization(
        dataset,
        BCRepresentationConfig(name="original"),
    )

    for field in (
        "observation_mean",
        "observation_std",
        "action_mean",
        "action_std",
    ):
        assert torch.equal(
            getattr(original, field),
            getattr(represented, field),
        )


@pytest.mark.parametrize(
    "config",
    build_training_representations()[1:],
    ids=lambda config: config.name,
)
def test_robust_observation_floors(dataset, config):
    normalization = fit_representation_normalization(
        dataset,
        config,
    )

    floors = torch.tensor(
        ROBUST_OBSERVATION_FLOORS,
        dtype=torch.float32,
    )[list(config.observation_indices)]

    assert torch.all(
        normalization.observation_std >= floors
    )


@pytest.mark.parametrize("split", ["validation", "test"])
def test_normalization_rejects_nontraining_split(split):
    dataset = SyntheticDataset(split=split)

    with pytest.raises(ValueError, match="training split"):
        fit_representation_normalization(
            dataset,
            BCRepresentationConfig(name="original"),
        )


@pytest.mark.parametrize(
    "config",
    build_training_representations(),
    ids=lambda config: config.name,
)
def test_represented_dataset_shapes(dataset, config):
    normalization = fit_representation_normalization(
        dataset,
        config,
    )

    view = RepresentedBCDataset(
        dataset,
        config,
        normalization,
    )

    observation, action = view[0]

    assert observation.shape == (config.observation_dim,)
    assert action.shape == (7,)
    assert len(view) == len(dataset)

    assert torch.isfinite(view.observations).all()
    assert torch.isfinite(view.actions).all()


def test_original_data_remains_unchanged(dataset):
    observations = dataset.observations.clone()
    actions = dataset.actions.clone()

    for config in build_training_representations():
        normalization = fit_representation_normalization(
            dataset,
            config,
        )

        RepresentedBCDataset(
            dataset,
            config,
            normalization,
        )

    assert torch.equal(dataset.observations, observations)
    assert torch.equal(dataset.actions, actions)


def test_training_loader_repeatability(dataset):
    config = BCRepresentationConfig(name="original")

    view = RepresentedBCDataset(
        dataset,
        config,
        fit_representation_normalization(dataset, config),
    )

    first = make_represented_dataloader(
        view,
        batch_size=8,
        seed=42,
    )

    second = make_represented_dataloader(
        view,
        batch_size=8,
        seed=42,
    )

    for a, b in zip(first, second, strict=True):
        assert torch.equal(a[0], b[0])
        assert torch.equal(a[1], b[1])


def test_validation_loader_preserves_order(dataset):
    config = BCRepresentationConfig(name="original")

    normalization = fit_representation_normalization(
        dataset,
        config,
    )

    validation = SyntheticDataset(split="validation")

    view = RepresentedBCDataset(
        validation,
        config,
        normalization,
    )

    loader = make_represented_dataloader(
        view,
        batch_size=8,
    )

    observed = torch.cat([
        observation for observation, _ in loader
    ])

    assert torch.equal(observed, view.observations)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"observation_indices": ()},
        {"observation_indices": (0, 0, 1, 2, 3, 4, 5, 6)},
        {"observation_indices": tuple(range(6))},
        {"observation_indices": tuple(range(24))},
        {"action_mode": "unknown"},
        {"observation_std_floor": (0.001,) * 22},
        {"observation_std_floor": (0.0,) * 23},
        {"observation_std_floor": (float("nan"),) * 23},
    ],
)
def test_invalid_representation_configuration(kwargs):
    with pytest.raises(ValueError):
        BCRepresentationConfig(name="invalid", **kwargs)


def test_nonfinite_observation_rejected(dataset):
    values = dataset.observations.clone()
    values[0, 0] = float("nan")

    with pytest.raises(ValueError, match="Nonfinite"):
        select_observations(
            values,
            BCRepresentationConfig(name="original"),
        )


def test_action_batch_mismatch_rejected(dataset):
    with pytest.raises(ValueError, match="batch mismatch"):
        encode_actions(
            dataset.observations,
            dataset.actions[0],
            BCRepresentationConfig(name="original"),
        )
