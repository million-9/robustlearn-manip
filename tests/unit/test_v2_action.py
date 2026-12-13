"""Tests for V2 absolute and residual joint-target semantics."""

from dataclasses import replace

import numpy as np
import pytest

from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_action import (
    V2ActionMode,
    action_contract,
    action_contract_sha256,
    decode_action,
    encode_action,
    validate_absolute_target,
    validate_action,
)
from robustlearn.v2_observation import (
    V2Observation,
    build_observation,
)
from robustlearn.v2_telemetry import V2TelemetrySampler


@pytest.fixture
def observation() -> V2Observation:
    env = PandaInsertionEnv(
        config=DEEP_INSERTION_PROFILE.task_config()
    )

    try:
        sampler = V2TelemetrySampler(env)

        return build_observation(
            sampler.reset(seed=139401)
        )

    finally:
        env.close()


def test_mode_specific_fingerprints() -> None:
    absolute = action_contract_sha256(
        V2ActionMode.ABSOLUTE
    )

    residual = action_contract_sha256(
        V2ActionMode.RESIDUAL
    )

    assert len(absolute) == 64
    assert len(residual) == 64
    assert absolute != residual

    assert residual == action_contract_sha256(
        V2ActionMode.RESIDUAL
    )

    assert action_contract(
        V2ActionMode.RESIDUAL
    )["implicit_clipping"] is False


@pytest.mark.parametrize(
    "mode",
    [
        V2ActionMode.ABSOLUTE,
        V2ActionMode.RESIDUAL,
    ],
)
def test_action_roundtrip(
    observation: V2Observation,
    mode: V2ActionMode,
) -> None:
    measured = observation.as_array()[:7].astype(np.float64)

    target = measured + np.linspace(
        -0.02, 0.02, 7
    )

    encoded = encode_action(
        observation,
        target,
        mode,
    )

    decoded = decode_action(
        observation,
        encoded,
        mode,
    )

    assert encoded.dtype == np.float64

    np.testing.assert_allclose(
        decoded,
        target,
        atol=1e-12,
        rtol=0.0,
    )


def test_residual_reference_is_measured_position(
    observation: V2Observation,
) -> None:
    values = observation.as_array()

    values[26:33] += np.float32(0.01)

    modified = replace(
        observation,
        values=tuple(float(value) for value in values),
    )

    target = values[:7].astype(np.float64) + 0.005

    residual = encode_action(
        modified,
        target,
        V2ActionMode.RESIDUAL,
    )

    np.testing.assert_allclose(
        residual,
        np.full(7, 0.005),
        atol=1e-12,
        rtol=0.0,
    )

    np.testing.assert_allclose(
        decode_action(
            modified,
            residual,
            V2ActionMode.RESIDUAL,
        ),
        target,
        atol=1e-12,
        rtol=0.0,
    )


def test_absolute_action_is_not_clipped(
    observation: V2Observation,
) -> None:
    target = np.full(7, 1000.0)

    result = decode_action(
        observation,
        target,
        V2ActionMode.ABSOLUTE,
    )

    np.testing.assert_array_equal(
        result,
        target,
    )

    with pytest.raises(ValueError, match="outside"):
        validate_absolute_target(
            result,
            np.full(7, -3.0),
            np.full(7, 3.0),
        )


@pytest.mark.parametrize("dimension", [0, 6, 8, 33])
def test_invalid_action_dimensions(
    dimension: int,
) -> None:
    with pytest.raises(ValueError, match="dimension"):
        validate_action(
            np.zeros(dimension)
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_action(value: float) -> None:
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_action(
            np.full(7, value)
        )


def test_invalid_action_dtype() -> None:
    with pytest.raises(ValueError, match="dtype"):
        validate_action(
            ["0.0"] * 7
        )


def test_invalid_actuator_limits() -> None:
    with pytest.raises(ValueError, match="Invalid actuator limits"):
        validate_absolute_target(
            np.zeros(7),
            np.ones(7),
            -np.ones(7),
        )


def test_exact_actuator_boundaries() -> None:
    lower = -np.ones(7)
    upper = np.ones(7)

    np.testing.assert_array_equal(
        validate_absolute_target(lower, lower, upper),
        lower,
    )

    np.testing.assert_array_equal(
        validate_absolute_target(upper, lower, upper),
        upper,
    )


def test_absolute_action_is_detached(
    observation: V2Observation,
) -> None:
    original = np.zeros(7)

    encoded = encode_action(
        observation,
        original,
        V2ActionMode.ABSOLUTE,
    )

    encoded[0] = 10.0

    assert original[0] == 0.0


def test_invalid_observation_provenance(
    observation: V2Observation,
) -> None:
    invalid = replace(
        observation,
        contract_sha256="wrong",
    )

    with pytest.raises(ValueError, match="fingerprint"):
        encode_action(
            invalid,
            np.zeros(7),
            V2ActionMode.RESIDUAL,
        )
