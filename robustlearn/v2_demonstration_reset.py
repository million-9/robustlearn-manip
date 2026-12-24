"""Physical reset identity and isolation for V2 demonstrations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from robustlearn.prospective_recovery_protocol import (
    ResetReference,
    array_digest,
)
from robustlearn.v2_demonstration_contract import require_sha256
from robustlearn.v2_demonstration_isolation import ScenarioIsolationError
from robustlearn.v2_execution import ExecutionBoundary
from robustlearn.v2_observation import validate_observation

Float64Array = NDArray[np.float64]


def _vector(
    values: ArrayLike,
    name: str,
    dimension: int | None = None,
) -> Float64Array:
    array = np.asarray(values, dtype=np.float64)

    if array.ndim != 1 or array.size == 0:
        raise ScenarioIsolationError(f"Invalid reset vector: {name}")

    if dimension is not None and array.size != dimension:
        raise ScenarioIsolationError(f"Invalid reset dimension: {name}")

    if not np.all(np.isfinite(array)):
        raise ScenarioIsolationError(f"Nonfinite reset vector: {name}")

    return array


@dataclass(frozen=True, slots=True)
class PhysicalResetFingerprint:
    """Reset hashes using the finalized #140 fingerprint semantics."""

    integration_state_sha256: str
    physical_configuration_sha256: str
    observation_sha256: str
    robot_configuration_sha256: str
    actuator_context_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "integration_state_sha256",
            "physical_configuration_sha256",
            "observation_sha256",
            "robot_configuration_sha256",
            "actuator_context_sha256",
        ):
            require_sha256(getattr(self, name), name)

    @classmethod
    def from_reference(
        cls,
        reference: ResetReference,
    ) -> PhysicalResetFingerprint:
        return cls(
            integration_state_sha256=(reference.integration_state_sha256),
            physical_configuration_sha256=(reference.physical_configuration_sha256),
            observation_sha256=reference.observation_sha256,
            robot_configuration_sha256=(reference.robot_configuration_sha256),
            actuator_context_sha256=(reference.actuator_context_sha256),
        )


def fingerprint_reset_arrays(
    *,
    integration_state: ArrayLike,
    receptacle_position_m: ArrayLike,
    receptacle_rotation_world: ArrayLike,
    joint_positions_rad: ArrayLike,
    joint_velocities_rad_s: ArrayLike,
    actuator_controls: ArrayLike,
    observation: ArrayLike,
    actuator_context_sha256: str,
) -> PhysicalResetFingerprint:
    """Construct the same combined reset digest used by #140."""

    integration = _vector(
        integration_state,
        "integration_state",
    )

    receptacle_position = _vector(
        receptacle_position_m,
        "receptacle_position",
        3,
    )

    rotation = np.asarray(
        receptacle_rotation_world,
        dtype=np.float64,
    )

    if rotation.shape not in ((3, 3), (9,)):
        raise ScenarioIsolationError("Invalid receptacle rotation shape")

    rotation_flat = _vector(
        rotation.ravel(),
        "receptacle_rotation",
        9,
    )

    positions = _vector(
        joint_positions_rad,
        "joint_positions",
        7,
    )

    velocities = _vector(
        joint_velocities_rad_s,
        "joint_velocities",
        7,
    )

    controls = _vector(
        actuator_controls,
        "actuator_controls",
    )

    canonical_observation = validate_observation(observation)

    robot_configuration = np.concatenate((positions, velocities, controls))

    physical_configuration = np.concatenate(
        (
            integration,
            receptacle_position,
            rotation_flat,
            robot_configuration,
        )
    )

    return PhysicalResetFingerprint(
        integration_state_sha256=array_digest(integration),
        physical_configuration_sha256=array_digest(physical_configuration),
        observation_sha256=array_digest(
            canonical_observation,
            dtype="<f4",
        ),
        robot_configuration_sha256=array_digest(robot_configuration),
        actuator_context_sha256=actuator_context_sha256,
    )


def fingerprint_reset_boundary(
    boundary: ExecutionBoundary,
    integration_state: ArrayLike,
) -> PhysicalResetFingerprint:
    """Fingerprint an active, zero-step decision boundary.

    The caller must supply the actual simulator integration state
    captured at this same boundary.
    """

    telemetry = boundary.telemetry
    current = telemetry.current

    if (
        telemetry.physics_step != 0
        or boundary.observation.physics_step != 0
        or boundary.decision.physics_step != 0
        or current.time_s != 0.0
        or boundary.observation.time_s != 0.0
        or boundary.decision.finished
        or boundary.decision.hold_required
    ):
        raise ScenarioIsolationError("Expected active zero-step reset boundary")

    return fingerprint_reset_arrays(
        integration_state=integration_state,
        receptacle_position_m=current.receptacle_position_m,
        receptacle_rotation_world=current.receptacle_rotation_world,
        joint_positions_rad=current.joint_positions_rad,
        joint_velocities_rad_s=current.joint_velocities_rad_s,
        actuator_controls=telemetry.transition.actuator_controls,
        observation=boundary.observation.as_array(),
        actuator_context_sha256=boundary.actuator_context.sha256,
    )


@dataclass(frozen=True, slots=True)
class ProtectedResetRegistry:
    """Protected full physical reset fingerprints."""

    references: tuple[ResetReference, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.references, tuple) or not self.references:
            raise ScenarioIsolationError("Empty protected reset registry")

        seen: set[str] = set()

        for reference in self.references:
            if not isinstance(reference, ResetReference):
                raise ScenarioIsolationError("Invalid reset reference")

            if not reference.scenario_id:
                raise ScenarioIsolationError("Missing reset identity")

            if reference.scenario_id in seen:
                raise ScenarioIsolationError("Duplicate protected reset identity")

            PhysicalResetFingerprint.from_reference(reference)

            seen.add(reference.scenario_id)

    def scenario_ids(self) -> frozenset[str]:
        return frozenset(reference.scenario_id for reference in self.references)

    def require_coverage(
        self,
        required_scenario_ids: Sequence[str],
    ) -> None:
        missing = set(required_scenario_ids) - self.scenario_ids()

        if missing:
            raise ScenarioIsolationError(f"Missing protected reset references: {len(missing)}")

    def require_fresh(
        self,
        candidate: PhysicalResetFingerprint,
    ) -> None:
        if any(
            candidate.physical_configuration_sha256 == reference.physical_configuration_sha256
            for reference in self.references
        ):
            raise ScenarioIsolationError("Protected physical reset collision")


def validate_collection_resets(
    candidates: Sequence[PhysicalResetFingerprint],
    registry: ProtectedResetRegistry,
) -> None:
    """Reject protected and repeated physical reset configurations."""

    if not candidates:
        raise ScenarioIsolationError("Empty collection reset population")

    seen: set[str] = set()

    for candidate in candidates:
        registry.require_fresh(candidate)

        digest = candidate.physical_configuration_sha256

        if digest in seen:
            raise ScenarioIsolationError("Duplicate collection physical reset")

        seen.add(digest)
