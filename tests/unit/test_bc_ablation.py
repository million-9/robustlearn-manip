"""Test explicit BC ablation configuration and traceability."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robustlearn.bc_ablation import (
    BCAblationConfig,
    build_ablation_variants,
    constrain_targets,
    predict_with_ablation,
)
from robustlearn.bc_dataset import BCNormalization


class SyntheticPolicy:
    """Deterministic policy for portable inference tests."""

    def __init__(self):
        self.normalization = BCNormalization(
            observation_mean=torch.zeros(23),
            observation_std=torch.ones(23),
            action_mean=torch.zeros(7),
            action_std=torch.ones(7),
        )

        self.model = torch.nn.Linear(23, 7, bias=False)

        with torch.no_grad():
            self.model.weight.fill_(1.0)

    def predict(self, observation):
        with torch.inference_mode():
            return self.model(
                torch.from_numpy(observation.copy())
            ).numpy().copy()


def test_baseline_preserves_raw_prediction():
    policy = SyntheticPolicy()
    observation = np.ones(23, dtype=np.float32)

    trace = predict_with_ablation(
        policy,
        observation,
        BCAblationConfig(name="baseline"),
    )

    assert trace["raw_policy_targets_rad"] == [23.0] * 7
    assert trace["variant_policy_targets_rad"] == [23.0] * 7
    assert trace["normalized_feature_change_count"] == 0


def test_observation_clip_preserves_original_prediction():
    policy = SyntheticPolicy()
    observation = np.full(23, 10.0, dtype=np.float32)

    trace = predict_with_ablation(
        policy,
        observation,
        BCAblationConfig(
            name="clip",
            observation_clip=5.0,
        ),
    )

    assert trace["raw_policy_targets_rad"] == [230.0] * 7
    assert trace["variant_policy_targets_rad"] == [115.0] * 7
    assert trace["normalized_feature_change_count"] == 23
    assert np.all(observation == 10.0)


def test_wrench_replacement_is_isolated():
    policy = SyntheticPolicy()
    observation = np.ones(23, dtype=np.float32)

    trace = predict_with_ablation(
        policy,
        observation,
        BCAblationConfig(
            name="wrench",
            replace_wrench_with_mean=True,
        ),
    )

    assert trace["modified_observation"][:17] == [1.0] * 17
    assert trace["modified_observation"][17:] == [0.0] * 6
    assert trace["raw_policy_targets_rad"] == [23.0] * 7
    assert trace["variant_policy_targets_rad"] == [17.0] * 7

    assert np.all(observation == 1.0)


def test_normalization_floor_does_not_mutate_checkpoint():
    policy = SyntheticPolicy()

    original_scale = (
        policy.normalization.observation_std.clone()
    )

    trace = predict_with_ablation(
        policy,
        np.ones(23, dtype=np.float32),
        BCAblationConfig(
            name="floor",
            observation_std_floor=(2.0,) * 23,
        ),
    )

    assert trace["effective_observation_scale"] == [2.0] * 23
    assert trace["variant_policy_targets_rad"] == [11.5] * 7

    assert torch.equal(
        policy.normalization.observation_std,
        original_scale,
    )


@pytest.fixture
def action_case():
    return SimpleNamespace(
        prediction=np.full(7, 5.0),
        positions=np.zeros(7),
        lower=np.full(7, -1.0),
        upper=np.full(7, 1.0),
    )


def test_baseline_rejects_without_clipping(action_case):
    case = action_case

    result = constrain_targets(
        case.prediction,
        case.positions,
        case.lower,
        case.upper,
        BCAblationConfig(name="baseline"),
    )

    assert result["proposed_targets_rad"] == [5.0] * 7
    assert not result["command_modified"]
    assert not result["eligible_for_execution"]


def test_explicit_actuator_projection(action_case):
    case = action_case

    result = constrain_targets(
        case.prediction,
        case.positions,
        case.lower,
        case.upper,
        BCAblationConfig(
            name="projection",
            project_actuator_limits=True,
        ),
    )

    assert result["raw_outside_actuator_limits"]
    assert result["unconstrained_targets_rad"] == [5.0] * 7
    assert result["proposed_targets_rad"] == [1.0] * 7
    assert result["actuator_projection_changed"]
    assert result["eligible_for_execution"]
    assert np.all(case.prediction == 5.0)


def test_explicit_displacement_constraint(action_case):
    case = action_case

    result = constrain_targets(
        case.prediction,
        case.positions,
        case.lower,
        case.upper,
        BCAblationConfig(
            name="displacement",
            max_target_displacement_rad=(0.1,) * 7,
        ),
    )

    assert result["unconstrained_targets_rad"] == [5.0] * 7
    assert result["proposed_targets_rad"] == [0.1] * 7
    assert result["displacement_constraint_changed"]
    assert result["eligible_for_execution"]


def test_displacement_constraint_does_not_bypass_limits():
    result = constrain_targets(
        np.full(7, 2.0),
        np.full(7, 1.0),
        np.full(7, -1.0),
        np.full(7, 1.0),
        BCAblationConfig(
            name="displacement",
            max_target_displacement_rad=(0.1,) * 7,
        ),
    )

    assert not result["within_actuator_limits"]
    assert not result["eligible_for_execution"]


def test_projection_cannot_bypass_displacement_constraint():
    result = constrain_targets(
        np.zeros(7),
        np.full(7, 2.0),
        np.full(7, -1.0),
        np.full(7, 1.0),
        BCAblationConfig(
            name="combined",
            project_actuator_limits=True,
            max_target_displacement_rad=(0.1,) * 7,
        ),
    )

    assert result["within_actuator_limits"]
    assert not result["within_displacement_constraint"]
    assert not result["eligible_for_execution"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"observation_clip": 0.0},
        {"observation_clip": float("inf")},
        {"observation_std_floor": (1.0,) * 22},
        {"observation_std_floor": (0.0,) * 23},
        {"max_target_displacement_rad": (1.0,) * 6},
        {"max_target_displacement_rad": (float("nan"),) * 7},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BCAblationConfig(name="invalid", **kwargs)


def test_nonfinite_raw_action_cannot_be_projected():
    with pytest.raises(ValueError, match="Nonfinite"):
        constrain_targets(
            np.full(7, np.inf),
            np.zeros(7),
            np.full(7, -1.0),
            np.full(7, 1.0),
            BCAblationConfig(
                name="projection",
                project_actuator_limits=True,
            ),
        )


def test_variant_configuration_is_immutable():
    config = BCAblationConfig(name="baseline")

    with pytest.raises(FrozenInstanceError):
        config.observation_clip = 5.0


def test_variant_matrix_has_unique_names():
    variants = build_ablation_variants((0.01,) * 7)

    assert len(variants) == 7
    assert len({variant.name for variant in variants}) == 7

    baseline = variants[0]

    assert not baseline.changes_observation
    assert not baseline.project_actuator_limits
    assert baseline.max_target_displacement_rad is None


def test_sequential_variants_do_not_leak_configuration():
    policy = SyntheticPolicy()
    observation = np.full(23, 10.0, dtype=np.float32)

    baseline = BCAblationConfig(name="baseline")
    clip = BCAblationConfig(
        name="clip",
        observation_clip=5.0,
    )

    first = predict_with_ablation(
        policy, observation, baseline
    )

    predict_with_ablation(
        policy, observation, clip
    )

    second = predict_with_ablation(
        policy, observation, baseline
    )

    assert first == second
