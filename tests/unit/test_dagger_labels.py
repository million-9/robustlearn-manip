"""Expert-label semantics and explicit abstention tests."""

from dataclasses import replace

import numpy as np
import pytest

from robustlearn.bc_representation import (
    BCRepresentationConfig,
    build_training_representations,
)
from robustlearn.dagger_labels import (
    ExpertLabelStatus,
    build_expert_label,
)
from robustlearn.dagger_recovery_state import (
    RecoveryLimits,
    RecoveryState,
    capture_recovery_state,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv


@pytest.fixture
def state() -> RecoveryState:
    env = PandaInsertionEnv()

    try:
        env.reset(seed=133010)
        return capture_recovery_state(env)
    finally:
        env.close()


@pytest.fixture
def representation() -> BCRepresentationConfig:
    return next(
        item
        for item in build_training_representations()
        if item.name == "P6_residual_position_only"
    )


def test_label_uses_measured_observation_as_residual_reference(
    state: RecoveryState,
    representation: BCRepresentationConfig,
) -> None:
    observation = np.asarray(state.observation)

    previous = np.asarray(state.previous_arm_targets_rad)
    previous[0] += 0.02

    modified = replace(
        state,
        previous_arm_targets_rad=tuple(previous.tolist()),
    )

    target = observation[:7].copy()
    target[0] += 0.001

    label = build_expert_label(
        modified,
        limits=RecoveryLimits(),
        representation=representation,
        policy_interval_ms=160,
        absolute_target_rad=target,
        phase="test_candidate",
    )

    assert label.has_candidate
    assert label.status is ExpertLabelStatus.CANDIDATE
    assert label.absolute_target_rad is not None
    assert label.represented_action_rad is not None

    np.testing.assert_allclose(
        label.represented_action_rad,
        target - observation[:7],
        atol=1e-12,
        rtol=0.0,
    )

    assert not np.allclose(
        label.represented_action_rad,
        target - previous,
    )

    np.testing.assert_allclose(
        observation[:7] + np.asarray(label.represented_action_rad),
        label.absolute_target_rad,
        atol=1e-12,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        (None, "expert_target_unavailable"),
        ([0.0] * 6, "invalid_expert_target_shape"),
        ([float("nan")] * 7, "nonfinite_expert_target"),
        ([100.0] * 7, "expert_target_outside_actuator_limits"),
    ],
)
def test_invalid_labels_abstain_without_fabricating_actions(
    state: RecoveryState,
    representation: BCRepresentationConfig,
    target: list[float] | None,
    reason: str,
) -> None:
    label = build_expert_label(
        state,
        limits=RecoveryLimits(),
        representation=representation,
        policy_interval_ms=160,
        absolute_target_rad=target,
    )

    assert label.status is ExpertLabelStatus.ABSTAIN
    assert not label.has_candidate
    assert label.reason == reason
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None


def test_excessive_depth_overrides_proposed_action(
    state: RecoveryState,
    representation: BCRepresentationConfig,
) -> None:
    modified = replace(state, insertion_depth_m=0.020)

    label = build_expert_label(
        modified,
        limits=RecoveryLimits(),
        representation=representation,
        policy_interval_ms=160,
        absolute_target_rad=state.measured_joints_rad,
    )

    assert label.status is ExpertLabelStatus.ABSTAIN
    assert label.reason == "excessive_depth"
    assert label.absolute_target_rad is None
    assert label.represented_action_rad is None


def test_explicit_abstention_preserves_reason(
    state: RecoveryState,
    representation: BCRepresentationConfig,
) -> None:
    label = build_expert_label(
        state,
        limits=RecoveryLimits(),
        representation=representation,
        policy_interval_ms=160,
        absolute_target_rad=None,
        abstention_reason="recovery_not_supported",
    )

    assert label.status is ExpertLabelStatus.ABSTAIN
    assert label.reason == "recovery_not_supported"
    assert label.absolute_target_rad is None


def test_abstention_cannot_include_an_action(
    state: RecoveryState,
    representation: BCRepresentationConfig,
) -> None:
    with pytest.raises(ValueError, match="Abstention"):
        build_expert_label(
            state,
            limits=RecoveryLimits(),
            representation=representation,
            policy_interval_ms=160,
            absolute_target_rad=state.measured_joints_rad,
            abstention_reason="unsupported",
        )


def test_absolute_representation_retains_target(
    state: RecoveryState,
) -> None:
    representation = BCRepresentationConfig(name="absolute_test")

    target = np.asarray(state.measured_joints_rad)
    target[0] += 0.001

    label = build_expert_label(
        state,
        limits=RecoveryLimits(),
        representation=representation,
        policy_interval_ms=160,
        absolute_target_rad=target,
    )

    assert label.has_candidate
    assert label.absolute_target_rad == label.represented_action_rad


def test_label_query_does_not_mutate_physics(
    representation: BCRepresentationConfig,
) -> None:
    env = PandaInsertionEnv()

    try:
        env.reset(seed=133011)

        state_before = capture_recovery_state(env)

        target = np.asarray(state_before.measured_joints_rad)
        target[0] += 0.001

        limits = RecoveryLimits()

        first = build_expert_label(
            state_before,
            limits=limits,
            representation=representation,
            policy_interval_ms=160,
            absolute_target_rad=target,
        )

        second = build_expert_label(
            state_before,
            limits=limits,
            representation=representation,
            policy_interval_ms=160,
            absolute_target_rad=target,
        )

        assert first == second
        assert capture_recovery_state(env) == state_before

    finally:
        env.close()
