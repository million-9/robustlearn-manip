"""Regression tests for orientation-qualified V2 termination."""

from dataclasses import replace
from math import radians

import pytest

from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_telemetry import V2TelemetrySampler
from robustlearn.v2_termination import (
    DEFAULT_TERMINATION_CONFIG,
    EpisodePhase,
    StopReason,
    TerminationConfig,
    TerminationSample,
    V2TerminationMonitor,
    sample_from_telemetry,
)


def sample(
    step: int,
    *,
    depth: float = 0.045,
    lateral: float = 0.0001,
    orientation_deg: float = 0.1,
    linear_speed: float = 0.0001,
    angular_speed_deg: float = 0.1,
    force: float = 0.5,
    collision: bool = False,
) -> TerminationSample:
    return TerminationSample(
        physics_step=step,
        time_s=step * 0.002,
        depth_m=depth,
        lateral_error_m=lateral,
        orientation_error_rad=radians(orientation_deg),
        linear_speed_m_s=linear_speed,
        angular_speed_rad_s=radians(angular_speed_deg),
        wrist_force_n=force,
        unintended_loaded_contact=collision,
    )


def test_default_contract() -> None:
    config = DEFAULT_TERMINATION_CONFIG

    assert config.target_depth_m == 0.045
    assert config.maximum_depth_m == 0.050
    assert config.dwell_steps == 80
    assert config.maximum_hold_steps == 500
    assert config.maximum_episode_steps == 12000

    assert len(config.sha256) == 64
    assert config.sha256 == TerminationConfig().sha256

    assert config.sha256 != replace(
        config,
        dwell_steps=81,
    ).sha256


def test_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        TerminationConfig(dwell_steps=0)

    with pytest.raises(ValueError):
        TerminationConfig(maximum_depth_m=0.044)

    with pytest.raises(ValueError):
        TerminationConfig(maximum_linear_speed_m_s=float("nan"))

    with pytest.raises(ValueError):
        TerminationConfig(dwell_steps=501)


def test_initial_approach() -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        sample(0, depth=-0.0195)
    )

    assert result.phase is EpisodePhase.APPROACH
    assert not result.finished
    assert not result.hold_required


def test_geometric_arrival_is_not_success() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0, depth=0.044))

    result = monitor.update(
        sample(1, linear_speed=0.004)
    )

    assert result.qualified_arrival
    assert result.phase is EpisodePhase.SETTLING
    assert result.hold_required
    assert not result.success


def test_dwell_counts_elapsed_intervals() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0, depth=0.044))

    first = monitor.update(sample(1))

    assert first.phase is EpisodePhase.DWELL
    assert first.dwell_elapsed_steps == 0

    for step in range(2, 81):
        result = monitor.update(sample(step))
        assert not result.finished

    result = monitor.update(sample(81))

    assert result.success
    assert result.terminated
    assert not result.truncated
    assert result.dwell_elapsed_steps == 80
    assert result.hold_elapsed_steps == 80


def test_velocity_violation_resets_dwell() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0))

    for step in range(1, 21):
        monitor.update(sample(step))

    result = monitor.update(
        sample(21, linear_speed=0.001)
    )

    assert result.phase is EpisodePhase.SETTLING
    assert result.dwell_elapsed_steps == 0

    result = monitor.update(sample(22))

    assert result.phase is EpisodePhase.DWELL
    assert result.dwell_elapsed_steps == 0

    for step in range(23, 102):
        assert not monitor.update(sample(step)).finished

    assert monitor.update(sample(102)).success


def test_angular_velocity_resets_dwell() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0))

    result = monitor.update(
        sample(1, angular_speed_deg=0.6)
    )

    assert result.phase is EpisodePhase.SETTLING
    assert result.dwell_elapsed_steps == 0


def test_exact_success_thresholds() -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        sample(
            0,
            depth=0.045,
            lateral=0.001,
            orientation_deg=0.5,
            linear_speed=0.0005,
            angular_speed_deg=0.5,
        )
    )

    assert result.qualified_arrival
    assert result.velocity_qualified
    assert result.phase is EpisodePhase.DWELL


def test_orientation_unqualified_arrival() -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        sample(0, orientation_deg=0.51)
    )

    assert result.reason is StopReason.ORIENTATION_FAILURE
    assert result.terminated
    assert not result.success


@pytest.mark.parametrize(
    "depth,lateral",
    [
        (0.04499, 0.0001),
        (0.045, 0.00101),
    ],
)
def test_qualified_arrival_loss(
    depth: float,
    lateral: float,
) -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0))

    result = monitor.update(
        sample(1, depth=depth, lateral=lateral)
    )

    assert result.reason is StopReason.ARRIVAL_LOST
    assert result.terminated


def test_depth_limit_precedes_success() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0))

    for step in range(1, 80):
        monitor.update(sample(step))

    result = monitor.update(
        sample(80, depth=0.050)
    )

    assert result.reason is StopReason.EXCESSIVE_DEPTH
    assert not result.success


def test_force_limit_precedes_success() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0))

    for step in range(1, 80):
        monitor.update(sample(step))

    result = monitor.update(
        sample(80, force=50.0)
    )

    assert result.reason is StopReason.FORCE_LIMIT
    assert not result.success


def test_collision_precedes_success() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0))

    for step in range(1, 80):
        monitor.update(sample(step))

    result = monitor.update(
        sample(80, collision=True)
    )

    assert result.reason is StopReason.UNINTENDED_CONTACT


def test_simultaneous_monitoring_violations() -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        sample(
            0,
            depth=0.050,
            force=50.0,
            collision=True,
            lateral=0.003,
        )
    )

    assert result.reason is StopReason.EXCESSIVE_DEPTH


def test_lateral_failure_boundary() -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        sample(0, depth=0.001, lateral=0.0022)
    )

    assert result.reason is StopReason.LATERAL_FAILURE


def test_no_insertion_lateral_failure_above_opening() -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        sample(0, depth=-0.001, lateral=0.003)
    )

    assert result.phase is EpisodePhase.APPROACH


def test_episode_timeout() -> None:
    config = TerminationConfig(
        dwell_steps=2,
        maximum_hold_steps=3,
        maximum_episode_steps=4,
    )

    monitor = V2TerminationMonitor(config)

    monitor.reset(sample(0, depth=0.044))

    for step in range(1, 4):
        assert not monitor.update(
            sample(step, depth=0.044)
        ).finished

    result = monitor.update(
        sample(4, depth=0.044)
    )

    assert result.reason is StopReason.EPISODE_HORIZON
    assert result.truncated
    assert not result.terminated


def test_hold_timeout() -> None:
    config = TerminationConfig(
        dwell_steps=2,
        maximum_hold_steps=3,
        maximum_episode_steps=10,
    )

    monitor = V2TerminationMonitor(config)

    monitor.reset(sample(0, linear_speed=0.002))

    for step in range(1, 3):
        monitor.update(sample(step, linear_speed=0.002))

    result = monitor.update(
        sample(3, linear_speed=0.002)
    )

    assert result.reason is StopReason.HOLD_BUDGET
    assert result.truncated


def test_success_precedes_both_timeouts() -> None:
    config = TerminationConfig(
        dwell_steps=2,
        maximum_hold_steps=2,
        maximum_episode_steps=2,
    )

    monitor = V2TerminationMonitor(config)

    monitor.reset(sample(0))
    monitor.update(sample(1))

    result = monitor.update(sample(2))

    assert result.success
    assert result.terminated
    assert not result.truncated


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_samples_fail_closed(value: float) -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        replace(sample(0), depth_m=value)
    )

    assert result.reason is StopReason.INVALID_STATE
    assert result.terminated


def test_invalid_sample_precedes_depth_violation() -> None:
    monitor = V2TerminationMonitor()

    result = monitor.reset(
        replace(
            sample(0, depth=0.060),
            wrist_force_n=float("nan"),
        )
    )

    assert result.reason is StopReason.INVALID_STATE


@pytest.mark.parametrize("step", [0, 2, 3])
def test_missing_or_duplicate_boundary(step: int) -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0, depth=0.044))

    result = monitor.update(sample(step))

    assert result.reason is StopReason.INVALID_STATE


def test_invalid_timestamp() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0))

    result = monitor.update(
        replace(sample(1), time_s=0.1)
    )

    assert result.reason is StopReason.INVALID_STATE


def test_finished_episode_is_latched() -> None:
    monitor = V2TerminationMonitor()

    first = monitor.reset(sample(0, force=50.0))

    with pytest.raises(RuntimeError, match="already finished"):
        monitor.update(sample(1))

    assert monitor.latest == first
    assert monitor.invalidate() == first


def test_reset_clears_previous_episode() -> None:
    monitor = V2TerminationMonitor()

    monitor.reset(sample(0, force=50.0))

    result = monitor.reset(
        sample(0, depth=-0.0195)
    )

    assert result.phase is EpisodePhase.APPROACH
    assert not result.finished
    assert result.arrival_step is None


def test_real_telemetry_adapter() -> None:
    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        sampler = V2TelemetrySampler(env)

        telemetry = sampler.reset(seed=139600)

        physical = sample_from_telemetry(telemetry)

        assert physical.physics_step == 0
        assert physical.depth_m < 0.0

        monitor = V2TerminationMonitor()

        result = monitor.update_telemetry(telemetry)

        assert result.phase is EpisodePhase.APPROACH

        command = env.simulation.data.ctrl.copy()

        for step in range(1, 11):
            telemetry = sampler.advance(command)

            result = monitor.update_telemetry(telemetry)

            assert result.physics_step == step
            assert not result.finished

    finally:
        env.close()


def test_inconsistent_telemetry_geometry_fails_closed() -> None:
    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        telemetry = V2TelemetrySampler(env).reset(seed=139601)

        invalid = replace(
            telemetry,
            current=replace(
                telemetry.current,
                insertion_depth_m=0.045,
            ),
        )

        monitor = V2TerminationMonitor()

        result = monitor.update_telemetry(invalid)

        assert result.reason is StopReason.INVALID_STATE
        assert result.terminated

    finally:
        env.close()
