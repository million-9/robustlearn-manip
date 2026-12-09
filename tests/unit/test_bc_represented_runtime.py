"""Verify represented policy decoding and runtime isolation."""

import numpy as np
import pytest
import torch

from robustlearn.bc_ablation import BCAblationConfig
from robustlearn.bc_ablation_rollout import run_ablation_rollout
from robustlearn.bc_control_runtime import BCControlTiming
from robustlearn.bc_dataset import BCNormalization
from robustlearn.bc_policy import BCPolicy, BCPolicyConfig
from robustlearn.bc_representation import (
    build_training_representations,
)
from robustlearn.bc_represented_inference import BCRepresentedInference
from robustlearn.bc_represented_runtime import (
    predict_represented_targets,
    validate_represented_runtime,
)
from robustlearn.bc_training import (
    BCTrainingConfig,
    BCTrainingHistory,
    build_bc_training_checkpoint,
    save_bc_training_checkpoint,
)

FINGERPRINT = "a" * 64


def make_checkpoint(path, representation):
    dimension = representation.observation_dim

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
        action_mean=torch.zeros(7),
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


@pytest.mark.parametrize(
    "representation",
    build_training_representations(),
    ids=lambda config: config.name,
)
def test_trace_records_decoded_absolute_targets(
    tmp_path,
    representation,
):
    path = tmp_path / "policy.pt"
    make_checkpoint(path, representation)

    policy = BCRepresentedInference(
        path,
        expected_dataset_sha256=FINGERPRINT,
    )

    observation = np.linspace(
        0.1, 0.3, 23,
        dtype=np.float32,
    )

    trace = predict_represented_targets(
        policy,
        observation,
        BCAblationConfig(name="raw"),
    )

    expected = (
        observation[:7]
        if representation.action_mode == "residual"
        else np.zeros(7, dtype=np.float32)
    )

    np.testing.assert_array_equal(
        trace["raw_policy_targets_rad"],
        expected,
    )

    assert (
        trace["raw_policy_targets_rad"]
        == trace["variant_policy_targets_rad"]
    )

    assert len(
        trace["selected_observation"]
    ) == representation.observation_dim

    assert (
        trace["action_mode"]
        == representation.action_mode
    )

    assert trace["observation_intervention_active"] is False


@pytest.mark.parametrize(
    "variant",
    [
        BCAblationConfig(
            name="clip",
            observation_clip=5.0,
        ),
        BCAblationConfig(
            name="floors",
            observation_std_floor=(0.001,) * 23,
        ),
        BCAblationConfig(
            name="wrench",
            replace_wrench_with_mean=True,
        ),
    ],
)
def test_legacy_observation_interventions_rejected(variant):
    with pytest.raises(
        ValueError,
        match="legacy observation interventions",
    ):
        validate_represented_runtime(variant)


def test_action_constraints_remain_supported():
    variant = BCAblationConfig(
        name="constrained",
        max_target_displacement_rad=(0.001,) * 7,
    )

    validate_represented_runtime(variant)


def test_real_simulator_residual_rollout(tmp_path):
    representation = build_training_representations()[6]

    path = tmp_path / "policy.pt"

    make_checkpoint(path, representation)

    timing = BCControlTiming(
        name="smoke",
        policy_interval_ms=10,
        horizon_ms=20,
    )

    result = run_ablation_rollout(
        path,
        FINGERPRINT,
        BCAblationConfig(name="raw"),
        timing,
        represented_checkpoint=True,
    )

    first = result["attempts"][0]
    prediction = first["prediction"]

    assert prediction["action_mode"] == "residual"

    np.testing.assert_array_equal(
        prediction["raw_policy_targets_rad"],
        prediction["observation"][:7],
    )

    assert first["action"]["eligible_for_execution"]
    assert result["physics_steps_executed"] > 0

    assert result["force_check_count"] == (
        result["physics_steps_executed"]
        + result["policy_updates_attempted"]
    )


def test_represented_checkpoint_requires_explicit_opt_in(
    tmp_path,
):
    path = tmp_path / "policy.pt"

    make_checkpoint(
        path,
        build_training_representations()[4],
    )

    with pytest.raises(ValueError, match="version"):
        run_ablation_rollout(
            path,
            FINGERPRINT,
            BCAblationConfig(name="legacy"),
            BCControlTiming(name="legacy"),
        )
