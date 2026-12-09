"""Regression tests for timed BC rollout execution."""

import numpy as np
import pytest
import torch

from robustlearn import bc_ablation_rollout
from robustlearn.bc_ablation import BCAblationConfig
from robustlearn.bc_ablation_rollout import (
    mean_target_change,
    run_ablation_rollout,
)
from robustlearn.bc_control_runtime import BCControlTiming
from robustlearn.bc_dataset import BCNormalization


class SyntheticPolicy:
    """Deterministic policy with one intentionally invalid target."""

    def __init__(self, *args, **kwargs):
        self.normalization = BCNormalization(
            observation_mean=torch.zeros(23),
            observation_std=torch.ones(23),
            action_mean=torch.zeros(7),
            action_std=torch.ones(7),
        )

    def predict(self, observation):
        target = observation[:7].copy()
        target[5] = -10.0
        return target


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.pt"
    path.write_bytes(b"synthetic-checkpoint")

    monkeypatch.setattr(
        bc_ablation_rollout,
        "BCInference",
        SyntheticPolicy,
    )

    return path


@pytest.fixture
def timing():
    return BCControlTiming(
        name="test",
        policy_interval_ms=10,
        horizon_ms=20,
    )


def test_raw_unsafe_prediction_is_rejected(checkpoint, timing):
    result = run_ablation_rollout(
        checkpoint,
        "dataset",
        BCAblationConfig(name="baseline"),
        timing,
    )

    assert result["outcome"] == "unsafe_action"
    assert result["physics_steps_executed"] == 0

    attempt = result["attempts"][0]

    assert attempt["prediction"]["raw_policy_targets_rad"][5] == -10
    assert attempt["physics_steps_executed"] == 0
    assert attempt["scheduled_commands"] is None


def test_pre_action_force_stop(checkpoint, timing, monkeypatch):
    monkeypatch.setattr(
        bc_ablation_rollout,
        "measure_force",
        lambda env: 51.0,
    )

    result = run_ablation_rollout(
        checkpoint,
        "dataset",
        BCAblationConfig(
            name="projection",
            project_actuator_limits=True,
        ),
        timing,
    )

    assert result["outcome"] == "excessive_force"
    assert result["physics_steps_executed"] == 0
    assert result["attempts"][0]["prediction"] is None


def test_force_stop_inside_policy_interval(
    checkpoint,
    monkeypatch,
):
    timing = BCControlTiming(
        name="slow",
        policy_interval_ms=160,
        horizon_ms=160,
        interpolation_ms=100,
    )

    measurements = iter([0.0, 0.1, 0.2, 51.0])

    monkeypatch.setattr(
        bc_ablation_rollout,
        "measure_force",
        lambda env: next(measurements),
    )

    result = run_ablation_rollout(
        checkpoint,
        "dataset",
        BCAblationConfig(
            name="constrained",
            max_target_displacement_rad=(0.001,) * 7,
        ),
        timing,
    )

    assert result["outcome"] == "excessive_force"
    assert result["failure_reason"] == "physics_step_force_limit"

    assert result["physics_steps_executed"] == 3
    assert result["policy_updates_attempted"] == 1
    assert result["force_check_count"] == 4

    assert result["elapsed_simulation_time_s"] == pytest.approx(
        0.006
    )

    assert result["max_sampled_force_n"] == 51.0


def test_nonfinite_force_stops_execution(
    checkpoint,
    timing,
    monkeypatch,
):
    measurements = iter([0.0, float("nan")])

    monkeypatch.setattr(
        bc_ablation_rollout,
        "measure_force",
        lambda env: next(measurements),
    )

    result = run_ablation_rollout(
        checkpoint,
        "dataset",
        BCAblationConfig(
            name="constraint",
            max_target_displacement_rad=(0.001,) * 7,
        ),
        timing,
    )

    assert result["outcome"] == "sensor_failure"
    assert result["physics_steps_executed"] == 1
    assert result["physics_trace"][0]["wrist_force_n"] is None


def test_configuration_isolation(checkpoint, timing):
    baseline = BCAblationConfig(name="baseline")

    first = run_ablation_rollout(
        checkpoint, "dataset", baseline, timing
    )

    run_ablation_rollout(
        checkpoint,
        "dataset",
        BCAblationConfig(
            name="constraint",
            max_target_displacement_rad=(0.001,) * 7,
        ),
        timing,
    )

    repeated = run_ablation_rollout(
        checkpoint, "dataset", baseline, timing
    )

    assert first == repeated


def test_constrained_action_traceability(checkpoint, timing):
    result = run_ablation_rollout(
        checkpoint,
        "dataset",
        BCAblationConfig(
            name="constraint",
            max_target_displacement_rad=(0.001,) * 7,
        ),
        timing,
    )

    assert result["physics_steps_executed"] > 0

    attempt = result["attempts"][0]

    assert attempt["prediction"]["raw_policy_targets_rad"][5] == -10

    assert attempt["action"]["command_modified"]

    assert np.max(
        np.abs(attempt["action"]["target_displacement_rad"])
    ) <= 0.001 + 1e-12

    assert result["physics_trace"][0][
        "applied_actuator_controls"
    ] == attempt["scheduled_commands"][0]


def test_simulation_budget_and_force_checks(
    checkpoint,
    timing,
    monkeypatch,
):
    monkeypatch.setattr(
        bc_ablation_rollout,
        "measure_force",
        lambda env: 0.0,
    )

    result = run_ablation_rollout(
        checkpoint,
        "dataset",
        BCAblationConfig(
            name="constraint",
            max_target_displacement_rad=(0.00001,) * 7,
        ),
        timing,
    )

    assert result["physics_steps_executed"] <= 10

    assert result["force_check_count"] == (
        result["physics_steps_executed"]
        + result["policy_updates_attempted"]
    )

    assert result["elapsed_simulation_time_s"] <= 0.020 + 1e-12


def test_smoothness_requires_two_commands():
    assert mean_target_change([]) is None
    assert mean_target_change([[0.0] * 7]) is None


def test_smoothness_calculation():
    assert mean_target_change(
        [[0.0] * 7, [1.0] * 7]
    ) == pytest.approx(np.sqrt(7))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"max_force_n": 0.0},
        {"max_force_n": float("inf")},
    ],
)
def test_invalid_rollout_parameters(
    checkpoint,
    timing,
    kwargs,
):
    with pytest.raises(ValueError):
        run_ablation_rollout(
            checkpoint,
            "dataset",
            BCAblationConfig(name="baseline"),
            timing,
            **kwargs,
        )
