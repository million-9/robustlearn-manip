"""Regression tests for BC observation diagnostics."""

import numpy as np
import pytest
import torch

from robustlearn.bc_dataset import BCNormalization
from robustlearn.bc_diagnostics import (
    FEATURE_NAMES,
    extract_policy_inputs,
    feature_deviations,
    feature_statistics,
    joint_limit_diagnostics,
)


def test_feature_contract():
    assert len(FEATURE_NAMES) == 23
    assert len(set(FEATURE_NAMES)) == 23
    assert FEATURE_NAMES[13] == "joint_velocity_7"
    assert FEATURE_NAMES[22] == "wrist_torque_z"


def test_feature_statistics():
    observations = torch.stack([
        torch.zeros(23),
        torch.full((23,), 2.0),
    ])

    stats = feature_statistics(observations)

    assert len(stats) == 23
    assert stats[0]["mean"] == pytest.approx(1.0)
    assert stats[0]["population_std"] == pytest.approx(1.0)
    assert stats[0]["minimum"] == 0.0
    assert stats[0]["maximum"] == 2.0
    assert stats[0]["median"] == 1.0


@pytest.mark.parametrize(
    "values",
    [
        torch.zeros(0, 23),
        torch.zeros(2, 22),
        torch.zeros(23),
        torch.full((2, 23), float("nan")),
    ],
)
def test_invalid_observations(values):
    with pytest.raises(ValueError):
        feature_statistics(values)


def test_small_scale_amplification():
    normalization = BCNormalization(
        observation_mean=torch.zeros(23),
        observation_std=torch.full((23,), 1e-6),
        action_mean=torch.zeros(7),
        action_std=torch.ones(7),
    )

    training = torch.zeros(2, 23)
    observation = torch.zeros(23)
    observation[22] = 0.001

    rows = feature_deviations(
        observation,
        normalization,
        feature_statistics(training),
    )

    assert rows[22]["z_score"] == pytest.approx(1000.0)
    assert rows[22]["outside_training_range"]
    assert rows[0]["z_score"] == 0.0
    assert not rows[0]["outside_training_range"]


def test_joint_limit_violation():
    targets = [0.0] * 7
    targets[5] = -7.325173

    lower = [-3.0] * 7
    lower[5] = -0.0175

    upper = [3.0] * 7
    upper[5] = 3.7525

    rows = joint_limit_diagnostics(targets, lower, upper)

    assert len(rows) == 7
    assert not rows[5]["within_limits"]
    assert rows[5]["violation_rad"] == pytest.approx(7.307673)
    assert all(row["within_limits"] for row in rows[:5])


def test_nonfinite_target_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        joint_limit_diagnostics(
            [np.nan] * 7,
            [-1.0] * 7,
            [1.0] * 7,
        )


def test_reversed_limits_rejected():
    with pytest.raises(ValueError, match="Invalid joint limits"):
        joint_limit_diagnostics(
            [0.0] * 7,
            [1.0] * 7,
            [-1.0] * 7,
        )


def test_pre_action_timestamp_alignment():
    episode = {
        "trajectory": [
            {
                "step": 1,
                "time_s": 0.01,
                "observation": [0.0] * 23,
                "policy_targets_rad": [0.1] * 7,
            },
        ],
        "rejected_action": {
            "step": 2,
            "observation": [1.0] * 23,
            "policy_targets_rad": [-10.0] * 7,
        },
    }

    records = extract_policy_inputs(episode)

    assert len(records) == 2
    assert records[0]["observation_time_s"] == 0.0
    assert records[1]["observation_time_s"] == 0.01
    assert records[0]["accepted"]
    assert not records[1]["accepted"]


def test_empty_rollout_rejected():
    with pytest.raises(ValueError, match="No recorded"):
        extract_policy_inputs({
            "trajectory": [],
            "rejected_action": None,
        })
