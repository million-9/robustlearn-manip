"""Regression tests for detached provenance and square-peg symmetry."""

from collections.abc import Iterator
from dataclasses import asdict, replace
from math import cos, radians, sin

import numpy as np
import pytest

from robustlearn.dagger_recovery_expert import (
    square_peg_orientation_correction,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import (
    V2ActionMode,
    decode_action,
)
from robustlearn.v2_expert import (
    EXPERT_CONFIG,
    SCREEN_CONFIG,
    expert_label_contract,
)
from robustlearn.v2_observation import (
    V2Observation,
    build_observation,
)
from robustlearn.v2_telemetry import (
    TelemetrySampleKind,
    V2TelemetrySampler,
)

Matrix = tuple[tuple[float, ...], ...]


@pytest.fixture
def env() -> Iterator[PandaInsertionEnv]:
    instance = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def observation(
    env: PandaInsertionEnv,
) -> V2Observation:
    sampler = V2TelemetrySampler(env)

    return build_observation(
        sampler.reset(seed=139900)
    )


def test_detached_negative_timestamp(
    observation: V2Observation,
) -> None:
    modified = replace(
        observation,
        time_s=-0.002,
    )

    with pytest.raises(ValueError, match="timestamp"):
        modified.as_array()


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_detached_nonfinite_timestamp(
    observation: V2Observation,
    value: float,
) -> None:
    modified = replace(
        observation,
        wrench_configuration_time_s=value,
    )

    with pytest.raises(ValueError, match="timestamp"):
        modified.as_array()


def test_detached_step_mismatch(
    observation: V2Observation,
) -> None:
    modified = replace(
        observation,
        physics_step=1,
    )

    with pytest.raises(ValueError, match="timestamp"):
        modified.as_array()


def test_detached_invalid_reset_kind(
    observation: V2Observation,
) -> None:
    modified = replace(
        observation,
        physics_step=1,
        time_s=0.002,
    )

    with pytest.raises(ValueError, match="reset"):
        modified.as_array()


def test_detached_invalid_transition_kind(
    observation: V2Observation,
) -> None:
    modified = replace(
        observation,
        sample_kind=TelemetrySampleKind.COMPLETED_TRANSITION,
    )

    with pytest.raises(ValueError, match="completed"):
        modified.as_array()


def test_completed_wrench_timestamp(
    env: PandaInsertionEnv,
) -> None:
    sampler = V2TelemetrySampler(env)
    sampler.reset(seed=139901)

    telemetry = sampler.advance(
        env.simulation.data.ctrl.copy()
    )

    observation = build_observation(telemetry)

    observation.as_array()

    modified = replace(
        observation,
        wrench_configuration_time_s=observation.time_s,
    )

    with pytest.raises(ValueError, match="wrench timestamp"):
        modified.as_array()


def test_noncanonical_detached_value_rejected(
    observation: V2Observation,
) -> None:
    values = list(observation.values)
    values[0] = 0.1

    modified = replace(
        observation,
        values=tuple(values),
    )

    with pytest.raises(ValueError, match="canonical float32"):
        modified.as_array()


def test_action_codec_rejects_invalid_timestamp(
    observation: V2Observation,
) -> None:
    modified = replace(
        observation,
        time_s=100.0,
    )

    with pytest.raises(ValueError, match="timestamp"):
        decode_action(
            modified,
            np.zeros(7),
            V2ActionMode.RESIDUAL,
        )


def test_valid_detached_observation_is_preserved(
    observation: V2Observation,
) -> None:
    copied = replace(observation)

    np.testing.assert_array_equal(
        copied.as_array(),
        observation.as_array(),
    )


def matrix(values: np.ndarray) -> Matrix:
    return tuple(
        tuple(float(value) for value in row)
        for row in values
    )


def aligned_peg_rotation(
    yaw_deg: float,
) -> Matrix:
    yaw = radians(yaw_deg)

    fixture_yaw = np.asarray(
        (
            (cos(yaw), -sin(yaw), 0.0),
            (sin(yaw), cos(yaw), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )

    nominal_alignment = np.asarray(
        (
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )

    return matrix(
        fixture_yaw @ nominal_alignment
    )


FIXTURE_ROTATION: Matrix = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@pytest.mark.parametrize(
    "yaw_deg",
    [0.0, 90.0, 180.0, 270.0, 360.0],
)
def test_fourfold_symmetry_equivalence(
    yaw_deg: float,
) -> None:
    correction = square_peg_orientation_correction(
        aligned_peg_rotation(yaw_deg),
        FIXTURE_ROTATION,
    )

    assert correction.error_angle_rad == pytest.approx(
        0.0,
        abs=1e-7,
    )

    assert np.linalg.norm(
        correction.error_vector_world_rad
    ) <= 1e-7


@pytest.mark.parametrize(
    "yaw_deg",
    [-10.0, 7.0, 20.0],
)
def test_orientation_error_is_periodic(
    yaw_deg: float,
) -> None:
    first = square_peg_orientation_correction(
        aligned_peg_rotation(yaw_deg),
        FIXTURE_ROTATION,
    )

    equivalent = square_peg_orientation_correction(
        aligned_peg_rotation(yaw_deg + 90.0),
        FIXTURE_ROTATION,
    )

    np.testing.assert_allclose(
        first.error_vector_world_rad,
        equivalent.error_vector_world_rad,
        atol=1e-9,
        rtol=0.0,
    )


def test_symmetry_boundary_is_deterministic() -> None:
    peg = aligned_peg_rotation(45.0)

    first = square_peg_orientation_correction(
        peg,
        FIXTURE_ROTATION,
    )

    second = square_peg_orientation_correction(
        peg,
        FIXTURE_ROTATION,
    )

    assert first == second

    assert first.error_angle_rad == pytest.approx(
        radians(45.0),
        abs=1e-9,
    )


def test_symmetry_boundary_direction_switch() -> None:
    before = square_peg_orientation_correction(
        aligned_peg_rotation(44.999),
        FIXTURE_ROTATION,
    )

    after = square_peg_orientation_correction(
        aligned_peg_rotation(45.001),
        FIXTURE_ROTATION,
    )

    assert before.error_angle_rad == pytest.approx(
        radians(44.999),
        abs=1e-9,
    )

    assert after.error_angle_rad == pytest.approx(
        radians(44.999),
        abs=1e-9,
    )

    assert float(
        np.dot(
            before.error_vector_world_rad,
            after.error_vector_world_rad,
        )
    ) < 0.0


def test_expert_parameters_are_fingerprinted() -> None:
    contract = expert_label_contract()

    assert contract["expert_configuration"] == asdict(
        EXPERT_CONFIG
    )

    assert contract["screening_configuration"] == asdict(
        SCREEN_CONFIG
    )
