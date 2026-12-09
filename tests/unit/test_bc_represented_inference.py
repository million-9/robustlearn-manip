"""Test checkpoint representation semantics and legacy isolation."""

from dataclasses import asdict

import numpy as np
import pytest
import torch

from robustlearn.bc_dataset import BCNormalization
from robustlearn.bc_inference import BCInference
from robustlearn.bc_policy import BCPolicy, BCPolicyConfig
from robustlearn.bc_representation import (
    build_training_representations,
    representation_from_metadata,
)
from robustlearn.bc_represented_inference import BCRepresentedInference
from robustlearn.bc_training import (
    BCTrainingConfig,
    BCTrainingHistory,
    build_bc_training_checkpoint,
    load_bc_training_checkpoint,
    save_bc_training_checkpoint,
)

FINGERPRINT = "a" * 64


def make_checkpoint(path, representation=None):
    dimension = (
        23 if representation is None
        else representation.observation_dim
    )

    model = BCPolicy(
        BCPolicyConfig(
            observation_dim=dimension,
            seed=42,
        )
    )

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    normalization = BCNormalization(
        observation_mean=torch.zeros(dimension),
        observation_std=torch.ones(dimension),
        action_mean=torch.full((7,), 0.005),
        action_std=torch.ones(7),
    )

    history = BCTrainingHistory()
    history.append(0.1, 0.2)

    checkpoint = build_bc_training_checkpoint(
        model,
        BCTrainingConfig(),
        normalization,
        history,
        dataset_sha256=FINGERPRINT,
        epoch=1,
        best_epoch=1,
        best_validation_loss=0.2,
        representation=representation,
    )

    save_bc_training_checkpoint(checkpoint, path)

    return checkpoint


@pytest.mark.parametrize(
    "config",
    build_training_representations(),
    ids=lambda config: config.name,
)
def test_checkpoint_metadata_round_trip(config):
    restored = representation_from_metadata(
        asdict(config)
    )

    assert restored == config


@pytest.mark.parametrize(
    "config",
    build_training_representations(),
    ids=lambda config: config.name,
)
def test_checkpoint_absolute_target_decoding(tmp_path, config):
    path = tmp_path / "represented.pt"

    make_checkpoint(path, config)

    policy = BCRepresentedInference(
        path,
        expected_dataset_sha256=FINGERPRINT,
    )

    observation = np.linspace(
        0.1, 0.3, 23,
        dtype=np.float32,
    )

    expected = np.full(
        7, 0.005,
        dtype=np.float32,
    )

    if config.action_mode == "residual":
        expected += observation[:7]

    np.testing.assert_array_equal(
        policy.predict(observation),
        expected,
    )


@pytest.mark.parametrize(
    "config",
    build_training_representations(),
    ids=lambda config: config.name,
)
def test_legacy_loader_rejects_represented_checkpoint(
    tmp_path,
    config,
):
    path = tmp_path / "represented.pt"

    make_checkpoint(path, config)

    with pytest.raises(ValueError, match="version"):
        BCInference(
            path,
            expected_dataset_sha256=FINGERPRINT,
        )


def test_legacy_checkpoint_remains_compatible(tmp_path):
    path = tmp_path / "legacy.pt"

    payload = make_checkpoint(path)

    assert payload["format_version"] == 1
    assert "representation" not in payload

    policy = BCInference(
        path,
        expected_dataset_sha256=FINGERPRINT,
    )

    np.testing.assert_array_equal(
        policy.predict(np.zeros(23, dtype=np.float32)),
        np.full(7, 0.005, dtype=np.float32),
    )


def test_represented_loader_rejects_legacy_checkpoint(tmp_path):
    path = tmp_path / "legacy.pt"

    make_checkpoint(path)

    with pytest.raises(ValueError, match="version-2"):
        BCRepresentedInference(
            path,
            expected_dataset_sha256=FINGERPRINT,
        )


def test_missing_representation_rejected(tmp_path):
    path = tmp_path / "invalid.pt"

    payload = make_checkpoint(
        path,
        build_training_representations()[4],
    )

    del payload["representation"]

    save_bc_training_checkpoint(payload, path)

    with pytest.raises(ValueError, match="representation"):
        load_bc_training_checkpoint(
            path,
            allow_represented=True,
        )


def test_unknown_action_semantics_rejected(tmp_path):
    path = tmp_path / "invalid.pt"

    payload = make_checkpoint(
        path,
        build_training_representations()[4],
    )

    payload["representation"]["action_mode"] = "unknown"

    save_bc_training_checkpoint(payload, path)

    with pytest.raises(ValueError, match="semantics"):
        BCRepresentedInference(
            path,
            expected_dataset_sha256=FINGERPRINT,
        )


def test_representation_dimension_mismatch(tmp_path):
    path = tmp_path / "invalid.pt"

    payload = make_checkpoint(
        path,
        build_training_representations()[4],
    )

    payload["representation"] = asdict(
        build_training_representations()[6]
    )

    save_bc_training_checkpoint(payload, path)

    with pytest.raises(ValueError, match="dimensions"):
        BCRepresentedInference(
            path,
            expected_dataset_sha256=FINGERPRINT,
        )


def test_dataset_fingerprint_mismatch_rejected(tmp_path):
    path = tmp_path / "represented.pt"

    make_checkpoint(
        path,
        build_training_representations()[6],
    )

    with pytest.raises(ValueError, match="fingerprint"):
        BCRepresentedInference(
            path,
            expected_dataset_sha256="b" * 64,
        )


def test_checkpoint_floor_violation_rejected(tmp_path):
    path = tmp_path / "invalid.pt"

    payload = make_checkpoint(
        path,
        build_training_representations()[4],
    )

    payload["normalization"]["observation_std"][0] = 1e-6

    save_bc_training_checkpoint(payload, path)

    with pytest.raises(ValueError, match="floors"):
        BCRepresentedInference(
            path,
            expected_dataset_sha256=FINGERPRINT,
        )


def test_batch_and_single_inference_agree(tmp_path):
    path = tmp_path / "represented.pt"

    make_checkpoint(
        path,
        build_training_representations()[6],
    )

    policy = BCRepresentedInference(
        path,
        expected_dataset_sha256=FINGERPRINT,
    )

    observations = torch.randn(10, 23)

    batched = policy.predict_tensor(observations)

    individual = torch.stack([
        torch.from_numpy(policy.predict(row.numpy()))
        for row in observations
    ])

    torch.testing.assert_close(
        batched,
        individual,
        rtol=0,
        atol=0,
    )


def test_physical_validation_metrics(tmp_path):
    path = tmp_path / "represented.pt"

    make_checkpoint(
        path,
        build_training_representations()[6],
    )

    policy = BCRepresentedInference(
        path,
        expected_dataset_sha256=FINGERPRINT,
    )

    observations = torch.zeros(4, 23)
    targets = torch.zeros(4, 7)

    metrics = policy.validation_metrics(
        observations,
        targets,
    )

    assert metrics["mae_rad"] == pytest.approx(0.005)
    assert metrics["rmse_rad"] == pytest.approx(0.005)
    assert metrics["max_absolute_error_rad"] == pytest.approx(0.005)


def test_nonfinite_canonical_observation_rejected(tmp_path):
    path = tmp_path / "represented.pt"

    make_checkpoint(
        path,
        build_training_representations()[6],
    )

    policy = BCRepresentedInference(
        path,
        expected_dataset_sha256=FINGERPRINT,
    )

    observation = np.zeros(23, dtype=np.float32)
    observation[-1] = np.nan

    with pytest.raises(ValueError, match="Nonfinite"):
        policy.predict(observation)


def test_wrong_canonical_dimension_rejected(tmp_path):
    path = tmp_path / "represented.pt"

    make_checkpoint(
        path,
        build_training_representations()[6],
    )

    policy = BCRepresentedInference(
        path,
        expected_dataset_sha256=FINGERPRINT,
    )

    with pytest.raises(ValueError, match="23"):
        policy.predict(
            np.zeros(10, dtype=np.float32)
        )
