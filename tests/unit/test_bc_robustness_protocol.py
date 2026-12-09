"""Verify held-out scenario design and reset feasibility."""

import math

import pytest

from robustlearn.bc_robustness_protocol import (
    DEVELOPMENT_SEEDS,
    build_conditions,
    initial_reference,
    validate_scenario_matrix,
)
from robustlearn.config import PandaInsertionTaskConfig
from robustlearn.envs.panda_insertion import PandaInsertionEnv


def test_complete_condition_matrix():
    conditions = build_conditions()

    assert len(conditions) == 6
    assert sum(row.scenario_count for row in conditions) == 1001
    assert sum(row.scenario_count * 4 for row in conditions) == 4004


def test_unique_condition_names():
    conditions = build_conditions()

    assert len({row.name for row in conditions}) == 6


def test_disjoint_held_out_seeds():
    seeds = [
        seed
        for condition in build_conditions()
        for seed in condition.seeds()
    ]

    assert len(seeds) == 1001
    assert len(set(seeds)) == 1001
    assert not set(seeds).intersection(DEVELOPMENT_SEEDS)


def test_nominal_condition_is_not_randomized():
    condition = build_conditions()[0]

    assert condition.scenario_count == 1
    assert not condition.randomization().enabled


def test_translation_ranges():
    conditions = build_conditions()[1:5]

    assert [
        row.xy_limit_m for row in conditions
    ] == [0.00025, 0.0005, 0.001, 0.002]

    for condition in conditions:
        assert condition.scenario_count == 200
        assert condition.yaw_limit_rad == 0.0

        config = condition.randomization()

        assert config.enabled
        assert config.receptacle_x_offset_m.low == (
            -condition.xy_limit_m
        )
        assert config.receptacle_y_offset_m.high == (
            condition.xy_limit_m
        )


def test_yaw_condition_is_isolated():
    condition = build_conditions()[-1]

    assert condition.xy_limit_m == 0.0
    assert condition.yaw_limit_rad == math.radians(10.0)

    config = condition.randomization()

    assert config.receptacle_x_offset_m.low == 0.0
    assert config.receptacle_y_offset_m.high == 0.0
    assert config.receptacle_yaw_offset_rad.high == (
        math.radians(10.0)
    )


@pytest.mark.parametrize(
    "condition",
    build_conditions(),
    ids=lambda condition: condition.name,
)
def test_real_simulator_reset_is_reproducible(condition):
    env = PandaInsertionEnv(
        config=PandaInsertionTaskConfig(
            frame_skip=1,
            max_episode_steps=4080,
            randomization=condition.randomization(),
        )
    )

    try:
        seed = condition.first_seed

        first = initial_reference(env, seed)
        second = initial_reference(env, seed)

        assert first == second
        assert first["initial_state_valid"]
        assert first["initial_contact_count"] == 0
        assert first["initial_insertion_depth_m"] < 0.0

    finally:
        env.close()


def test_incomplete_scenario_matrix_rejected():
    with pytest.raises(ValueError, match="Incomplete"):
        validate_scenario_matrix([])
