"""Regression and contract tests for versioned insertion objectives."""

from dataclasses import replace

import numpy as np
import pytest

from robustlearn.config import (
    FloatRange,
    PandaInsertionRandomizationConfig,
    PandaInsertionTaskConfig,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.task import evaluate_insertion_task
from robustlearn.task_profiles import (
    DEEP_INSERTION_PROFILE,
    PRIMARY_INSERTION_PROFILE,
    SHALLOW_INSERTION_PROFILE,
    InsertionTaskVersion,
    get_task_profile,
)


def test_historical_default_remains_unchanged() -> None:
    config = PandaInsertionTaskConfig()

    assert config.success_insertion_depth_m == 0.010
    assert config.frame_skip == 5
    assert config.max_episode_steps == 200


def test_primary_profile_is_deep_insertion() -> None:
    assert PRIMARY_INSERTION_PROFILE is DEEP_INSERTION_PROFILE
    assert PRIMARY_INSERTION_PROFILE.target_depth_m == 0.045


def test_historical_profile_preserves_benchmark_timing() -> None:
    profile = SHALLOW_INSERTION_PROFILE

    assert profile.target_depth_m == 0.010
    assert profile.timing.horizon_ms == 8160
    assert profile.timing.maximum_policy_updates == 51
    assert profile.timing.maximum_physics_steps == 4080


def test_deep_profile_timing() -> None:
    profile = DEEP_INSERTION_PROFILE

    assert profile.timing.horizon_ms == 24000
    assert profile.timing.maximum_policy_updates == 150
    assert profile.timing.maximum_physics_steps == 12000
    assert profile.timing.interpolation_steps == 50
    assert profile.timing.physics_steps_per_policy_update == 80


def test_deep_profile_builds_matching_environment_config() -> None:
    config = DEEP_INSERTION_PROFILE.task_config()

    assert config.success_insertion_depth_m == 0.045
    assert config.success_lateral_tolerance_m == 0.001
    assert config.failure_lateral_error_m == 0.0022
    assert config.frame_skip == 1
    assert config.max_episode_steps == 12000


def test_deep_profile_builds_matching_recovery_limits() -> None:
    limits = DEEP_INSERTION_PROFILE.recovery_limits()

    assert limits.maximum_depth_m == 0.050
    assert limits.maximum_wrist_force_n == 50.0
    assert limits.loaded_contact_threshold_n == 0.01


def test_profile_preserves_explicit_randomization() -> None:
    randomization = PandaInsertionRandomizationConfig(
        enabled=True,
        receptacle_x_offset_m=FloatRange(-0.002, 0.002),
    )

    config = DEEP_INSERTION_PROFILE.task_config(
        randomization=randomization,
    )

    assert config.randomization == randomization


@pytest.mark.parametrize(
    ("depth_m", "expected_shallow", "expected_deep"),
    [
        (0.009, False, False),
        (0.010, True, False),
        (0.020, True, False),
        (0.030, True, False),
        (0.040, True, False),
        (0.044999, True, False),
        (0.045, True, True),
        (0.046, True, True),
    ],
)
def test_task_versions_have_distinct_success_boundaries(
    depth_m: float,
    expected_shallow: bool,
    expected_deep: bool,
) -> None:
    tip = np.array([0.0, 0.0, -depth_m])
    center = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])

    shallow = evaluate_insertion_task(
        tip,
        center,
        axis,
        config=SHALLOW_INSERTION_PROFILE.task_config(),
    )

    deep = evaluate_insertion_task(
        tip,
        center,
        axis,
        config=DEEP_INSERTION_PROFILE.task_config(),
    )

    assert shallow.success is expected_shallow
    assert deep.success is expected_deep


def test_deep_insertion_still_requires_lateral_alignment() -> None:
    status = evaluate_insertion_task(
        np.array([0.0015, 0.0, -0.045]),
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        config=DEEP_INSERTION_PROFILE.task_config(),
    )

    assert not status.success
    assert not status.failure


def test_depth_cutoff_is_separate_from_geometric_success() -> None:
    profile = DEEP_INSERTION_PROFILE

    status = evaluate_insertion_task(
        np.array([0.0, 0.0, -0.051]),
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        config=profile.task_config(),
    )

    # The legacy geometric evaluator does not enforce the independent
    # experimental depth cutoff. Runtime monitoring must do so.
    assert status.success
    assert status.insertion_depth > profile.recovery_limits().maximum_depth_m


@pytest.mark.parametrize(
    "maximum_depth",
    [0.010, 0.040, 0.045, 0.060, 0.070, float("nan")],
)
def test_invalid_deep_cutoffs_are_rejected(
    maximum_depth: float,
) -> None:
    with pytest.raises(ValueError):
        replace(
            DEEP_INSERTION_PROFILE,
            maximum_depth_m=maximum_depth,
        )


def test_task_version_cannot_silently_change_depth() -> None:
    with pytest.raises(ValueError, match="disagrees"):
        replace(
            DEEP_INSERTION_PROFILE,
            target_depth_m=0.010,
        )


def test_profile_resolution() -> None:
    assert get_task_profile(
        InsertionTaskVersion.V1_SHALLOW_10MM,
    ) is SHALLOW_INSERTION_PROFILE

    assert get_task_profile(
        InsertionTaskVersion.V2_DEEP_45MM,
    ) is DEEP_INSERTION_PROFILE


def test_profile_fingerprints_are_stable_and_distinct() -> None:
    shallow = SHALLOW_INSERTION_PROFILE
    deep = DEEP_INSERTION_PROFILE

    assert len(shallow.sha256) == 64
    assert len(deep.sha256) == 64
    assert shallow.sha256 != deep.sha256
    assert replace(deep).sha256 == deep.sha256


def test_profile_fingerprint_changes_with_monitoring_threshold() -> None:
    modified = replace(
        DEEP_INSERTION_PROFILE,
        maximum_depth_m=0.049,
    )

    assert modified.sha256 != DEEP_INSERTION_PROFILE.sha256


def test_deep_environment_reset_is_valid() -> None:
    profile = DEEP_INSERTION_PROFILE

    env = PandaInsertionEnv(config=profile.task_config())

    try:
        observation, info = env.reset(seed=133300)

        profile.timing.verify_physics_timestep(
            env.simulation.timestep,
        )

        assert np.all(np.isfinite(observation))
        assert not info["task_success"]
        assert not info["task_failure"]
        assert info["task_insertion_depth"] < 0.0
        assert env.simulation.data.ncon == 0

    finally:
        env.close()
