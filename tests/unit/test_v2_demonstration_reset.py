"""Regression tests for V2 physical reset isolation."""

from dataclasses import replace

import numpy as np
import pytest

from robustlearn.prospective_recovery_protocol import (
    ResetReference,
    array_digest,
)
from robustlearn.v2_demonstration_isolation import ScenarioIsolationError
from robustlearn.v2_demonstration_reset import (
    PhysicalResetFingerprint,
    ProtectedResetRegistry,
    fingerprint_reset_arrays,
    validate_collection_resets,
)


def make_reset(
    *,
    receptacle_x: float = 0.001,
) -> PhysicalResetFingerprint:
    return fingerprint_reset_arrays(
        integration_state=np.arange(20, dtype=np.float64),
        receptacle_position_m=(receptacle_x, 0.0, 0.05),
        receptacle_rotation_world=np.eye(3),
        joint_positions_rad=(0.0,) * 7,
        joint_velocities_rad_s=(0.0,) * 7,
        actuator_controls=(0.0,) * 8,
        observation=np.zeros(33, dtype=np.float32),
        actuator_context_sha256="a" * 64,
    )


@pytest.fixture
def protected() -> PhysicalResetFingerprint:
    return make_reset()


@pytest.fixture
def reference(
    protected: PhysicalResetFingerprint,
) -> ResetReference:
    return ResetReference(
        scenario_id="protected-001",
        integration_state_sha256=(protected.integration_state_sha256),
        physical_configuration_sha256=(protected.physical_configuration_sha256),
        observation_sha256=protected.observation_sha256,
        robot_configuration_sha256=(protected.robot_configuration_sha256),
        actuator_context_sha256=(protected.actuator_context_sha256),
    )


@pytest.fixture
def registry(
    reference: ResetReference,
) -> ProtectedResetRegistry:
    return ProtectedResetRegistry((reference,))


def test_fingerprint_matches_issue140_recipe() -> None:
    actual = make_reset()

    integration = np.arange(20, dtype=np.float64)
    position = np.array([0.001, 0.0, 0.05])
    rotation = np.eye(3).ravel()
    robot = np.zeros(22, dtype=np.float64)

    expected_physical = array_digest(np.concatenate((integration, position, rotation, robot)))

    assert actual.physical_configuration_sha256 == expected_physical
    assert actual.integration_state_sha256 == array_digest(integration)
    assert actual.robot_configuration_sha256 == array_digest(robot)


def test_deterministic_fingerprint() -> None:
    assert make_reset() == make_reset()


def test_reference_conversion(
    reference: ResetReference,
    protected: PhysicalResetFingerprint,
) -> None:
    assert PhysicalResetFingerprint.from_reference(reference) == protected


def test_receptacle_change_changes_full_physical_identity() -> None:
    first = make_reset(receptacle_x=0.001)
    second = make_reset(receptacle_x=0.002)

    assert first.integration_state_sha256 == (second.integration_state_sha256)

    assert first.robot_configuration_sha256 == (second.robot_configuration_sha256)

    assert first.physical_configuration_sha256 != (second.physical_configuration_sha256)


def test_protected_reset_rejected(
    registry: ProtectedResetRegistry,
    protected: PhysicalResetFingerprint,
) -> None:
    with pytest.raises(
        ScenarioIsolationError,
        match="Protected physical reset collision",
    ):
        registry.require_fresh(protected)


def test_same_robot_different_receptacle_permitted(
    registry: ProtectedResetRegistry,
) -> None:
    registry.require_fresh(make_reset(receptacle_x=0.002))


def test_duplicate_collection_reset_rejected(
    registry: ProtectedResetRegistry,
) -> None:
    fresh = make_reset(receptacle_x=0.002)

    with pytest.raises(
        ScenarioIsolationError,
        match="Duplicate collection physical reset",
    ):
        validate_collection_resets(
            (fresh, fresh),
            registry,
        )


def test_distinct_collection_resets_permitted(
    registry: ProtectedResetRegistry,
) -> None:
    validate_collection_resets(
        (
            make_reset(receptacle_x=0.002),
            make_reset(receptacle_x=0.003),
        ),
        registry,
    )


def test_coverage_pass(
    registry: ProtectedResetRegistry,
) -> None:
    registry.require_coverage(("protected-001",))


def test_missing_coverage_rejected(
    registry: ProtectedResetRegistry,
) -> None:
    with pytest.raises(
        ScenarioIsolationError,
        match="Missing protected reset references",
    ):
        registry.require_coverage(("protected-001", "protected-002"))


def test_duplicate_reference_rejected(
    reference: ResetReference,
) -> None:
    with pytest.raises(ScenarioIsolationError):
        ProtectedResetRegistry((reference, reference))


def test_invalid_fingerprint_rejected(
    protected: PhysicalResetFingerprint,
) -> None:
    with pytest.raises(ValueError):
        replace(
            protected,
            physical_configuration_sha256="invalid",
        )


def test_nonfinite_reset_rejected() -> None:
    with pytest.raises(
        ScenarioIsolationError,
        match="Nonfinite reset vector",
    ):
        make_reset(receptacle_x=float("nan"))


def test_empty_collection_rejected(
    registry: ProtectedResetRegistry,
) -> None:
    with pytest.raises(ScenarioIsolationError):
        validate_collection_resets((), registry)
