"""Versioned O33 learner observation for V2 insertion.

The observation contains deployment-oriented features, not privileged
contact-pair identities or forces. Simulation availability does not
establish hardware measurement availability.

Current kinematics and original transition wrench measurements have
different temporal semantics, explicitly defined by the telemetry contract.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from robustlearn.dagger_recovery_expert import (
    square_peg_orientation_correction,
)
from robustlearn.v2_telemetry import (
    PHYSICS_TIMESTEP_S,
    TELEMETRY_VERSION,
    TIME_TOLERANCE_S,
    TelemetrySampleKind,
    V2Telemetry,
    telemetry_contract_sha256,
)

Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]

OBSERVATION_VERSION = "v2_o33_2"
OBSERVATION_DIM = 33

JOINT_POSITION_SLICE = slice(0, 7)
JOINT_VELOCITY_SLICE = slice(7, 14)
RELATIVE_POSITION_SLICE = slice(14, 17)
FORCE_SLICE = slice(17, 20)
TORQUE_SLICE = slice(20, 23)
ORIENTATION_SLICE = slice(23, 26)
PREVIOUS_TARGET_SLICE = slice(26, 33)

P6_INDICES = (*range(7), *range(14, 17))


def observation_contract() -> dict[str, object]:
    """Describe the ordered learner feature contract."""
    return {
        "schema_version": 1,
        "observation_version": OBSERVATION_VERSION,
        "dimension": OBSERVATION_DIM,
        "dtype": "float32",
        "telemetry_contract_sha256": telemetry_contract_sha256(),
        "features": [
            {
                "name": "current_joint_position",
                "start": 0,
                "stop": 7,
                "unit": "rad",
                "source": "current_integrated_state",
            },
            {
                "name": "current_joint_velocity",
                "start": 7,
                "stop": 14,
                "unit": "rad/s",
                "source": "current_integrated_state",
            },
            {
                "name": "receptacle_center_minus_peg_tip",
                "start": 14,
                "stop": 17,
                "unit": "m",
                "frame": "world",
                "source": "current_kinematics",
            },
            {
                "name": "sampled_wrist_force",
                "start": 17,
                "stop": 20,
                "unit": "N",
                "frame": "world",
                "source": "original_transition_telemetry",
            },
            {
                "name": "sampled_wrist_torque",
                "start": 20,
                "stop": 23,
                "unit": "Nm",
                "frame": "world",
                "source": "original_transition_telemetry",
            },
            {
                "name": "square_peg_orientation_error",
                "start": 23,
                "stop": 26,
                "unit": "rad",
                "frame": "world",
                "source": "current_kinematics",
                "symmetry": "nearest_fourfold_equivalent_rotation",
                "convention": (
                    "robustlearn.dagger_recovery_expert."
                    "square_peg_orientation_correction"
                ),
            },
            {
                "name": "previous_arm_targets",
                "start": 26,
                "stop": 33,
                "unit": "rad",
                "source": "last_applied_arm_actuator_controls",
            },
        ],
        "tracking_error": "previous_targets_minus_current_joint_positions",
        "privileged_contact_features": False,
        "sampling_semantics": "dual_source_not_simultaneous",
        "reset_wrench_source": "reset_forward_initialization",
        "detached_timestamp_validation": True,
        "detached_values": "exact_float32_roundtrip",
        "hardware_availability_validated": False,
    }


def observation_contract_sha256() -> str:
    """Fingerprint feature order, units and source semantics."""
    payload = json.dumps(
        observation_contract(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def _physical_array(
    values: ArrayLike,
    shape: tuple[int, ...],
    name: str,
) -> Float64Array:
    raw = np.asarray(values)

    if raw.dtype.kind not in "fiu":
        raise ValueError(f"Invalid numeric dtype for {name}")

    result = np.asarray(raw, dtype=np.float64)

    if result.shape != shape:
        raise ValueError(f"Invalid {name} shape: {result.shape}")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"Nonfinite {name}")

    return result.copy()


def validate_observation(values: ArrayLike) -> Float32Array:
    """Validate one canonical observation and return a detached copy."""
    raw = np.asarray(values)

    if raw.dtype != np.dtype(np.float32):
        raise ValueError("V2 observation must use float32")

    if raw.shape != (OBSERVATION_DIM,):
        raise ValueError("Invalid V2 observation dimension")

    if not np.all(np.isfinite(raw)):
        raise ValueError("Nonfinite V2 observation")

    return np.asarray(raw, dtype=np.float32).copy()


def _validate_rotation(
    values: ArrayLike,
    name: str,
) -> Float64Array:
    result = _physical_array(values, (3, 3), name)

    if not np.allclose(
        result.T @ result,
        np.eye(3),
        atol=1e-8,
        rtol=0.0,
    ):
        raise ValueError(f"Nonorthogonal {name}")

    if not math.isclose(
        float(np.linalg.det(result)),
        1.0,
        abs_tol=1e-8,
        rel_tol=0.0,
    ):
        raise ValueError(f"Improper {name}")

    return result


def _validate_timing(telemetry: V2Telemetry) -> None:
    if telemetry.contract_version != TELEMETRY_VERSION:
        raise ValueError("Unsupported telemetry version")

    if telemetry.contract_sha256 != telemetry_contract_sha256():
        raise ValueError("Telemetry fingerprint mismatch")

    step = telemetry.physics_step

    if type(step) is not int or step < 0:
        raise ValueError("Invalid physics step")

    current = telemetry.current
    transition = telemetry.transition

    times = (
        current.time_s,
        transition.configuration_time_s,
        transition.available_time_s,
    )

    if not all(
        math.isfinite(value) and value >= 0.0
        for value in times
    ):
        raise ValueError("Invalid telemetry timestamps")

    def same_time(first: float, second: float) -> bool:
        return math.isclose(
            first,
            second,
            abs_tol=TIME_TOLERANCE_S,
            rel_tol=0.0,
        )

    if not same_time(
        current.time_s,
        step * PHYSICS_TIMESTEP_S,
    ):
        raise ValueError("Physics step and current time disagree")

    if not same_time(
        transition.available_time_s,
        current.time_s,
    ):
        raise ValueError("Telemetry availability time mismatch")

    if transition.kind is TelemetrySampleKind.RESET:
        if (
            step != 0
            or current.time_s != 0.0
            or transition.configuration_time_s != 0.0
            or transition.transition_start_s is not None
            or transition.transition_end_s is not None
        ):
            raise ValueError("Invalid reset telemetry timing")

        return

    if transition.kind is not TelemetrySampleKind.COMPLETED_TRANSITION:
        raise ValueError("Unsupported telemetry sample kind")

    start = transition.transition_start_s
    end = transition.transition_end_s

    if (
        step == 0
        or start is None
        or end is None
        or not math.isfinite(start)
        or not math.isfinite(end)
        or start < 0.0
        or end <= start
    ):
        raise ValueError("Invalid completed transition timing")

    if (
        not same_time(end, current.time_s)
        or not same_time(start, transition.configuration_time_s)
        or not same_time(end - start, PHYSICS_TIMESTEP_S)
    ):
        raise ValueError("Transition timestamps disagree")


@dataclass(frozen=True)
class V2Observation:
    """Detached learner vector with source provenance."""

    version: str
    contract_sha256: str
    telemetry_sha256: str
    physics_step: int
    time_s: float
    wrench_configuration_time_s: float
    sample_kind: TelemetrySampleKind
    values: tuple[float, ...]

    def as_array(self) -> Float32Array:
        """Return a validated, independent canonical array."""
        if self.version != OBSERVATION_VERSION:
            raise ValueError("Unsupported observation version")

        if self.contract_sha256 != observation_contract_sha256():
            raise ValueError("Observation fingerprint mismatch")

        if self.telemetry_sha256 != telemetry_contract_sha256():
            raise ValueError("Observation telemetry fingerprint mismatch")

        if type(self.physics_step) is not int or self.physics_step < 0:
            raise ValueError("Invalid observation physics step")

        if not all(
            math.isfinite(value) and value >= 0.0
            for value in (self.time_s, self.wrench_configuration_time_s)
        ):
            raise ValueError("Invalid observation timestamp")

        expected_time = self.physics_step * PHYSICS_TIMESTEP_S

        if not math.isclose(
            self.time_s,
            expected_time,
            abs_tol=TIME_TOLERANCE_S,
            rel_tol=0.0,
        ):
            raise ValueError("Observation step and timestamp disagree")

        if self.sample_kind is TelemetrySampleKind.RESET:
            if (
                self.physics_step != 0
                or self.time_s != 0.0
                or self.wrench_configuration_time_s != 0.0
            ):
                raise ValueError("Invalid reset observation timestamp")

        elif self.sample_kind is TelemetrySampleKind.COMPLETED_TRANSITION:
            if self.physics_step == 0:
                raise ValueError("Invalid completed observation step")

            if not math.isclose(
                self.wrench_configuration_time_s,
                self.time_s - PHYSICS_TIMESTEP_S,
                abs_tol=TIME_TOLERANCE_S,
                rel_tol=0.0,
            ):
                raise ValueError("Observation wrench timestamp mismatch")

        else:
            raise ValueError("Unsupported observation sample kind")

        raw = _physical_array(
            self.values,
            (OBSERVATION_DIM,),
            "observation values",
        )

        with np.errstate(over="ignore", invalid="ignore"):
            result = raw.astype(np.float32)

        validated = validate_observation(result)

        if not np.array_equal(
            raw,
            validated.astype(np.float64),
        ):
            raise ValueError("Detached observation is not canonical float32")

        return validated


def build_observation(
    telemetry: V2Telemetry,
) -> V2Observation:
    """Construct O33 from one validated telemetry boundary."""
    _validate_timing(telemetry)

    current = telemetry.current
    transition = telemetry.transition

    joints = _physical_array(
        current.joint_positions_rad, (7,), "joint positions"
    )

    velocities = _physical_array(
        current.joint_velocities_rad_s, (7,), "joint velocities"
    )

    center = _physical_array(
        current.receptacle_position_m, (3,), "receptacle center"
    )

    peg = _physical_array(
        current.peg_tip_position_m, (3,), "peg position"
    )

    force = _physical_array(
        transition.wrist_force_world_n, (3,), "sampled world force"
    )

    torque = _physical_array(
        transition.wrist_torque_world_nm, (3,), "sampled world torque"
    )

    sampled_rotation = _validate_rotation(
        transition.wrist_rotation_world,
        "sampled wrist rotation",
    )

    local_force = _physical_array(
        transition.wrist_force_local_n, (3,), "sampled local force"
    )

    local_torque = _physical_array(
        transition.wrist_torque_local_nm, (3,), "sampled local torque"
    )

    if not np.allclose(
        force,
        sampled_rotation @ local_force,
        atol=1e-10,
        rtol=0.0,
    ):
        raise ValueError("Sampled force frames disagree")

    if not np.allclose(
        torque,
        sampled_rotation @ local_torque,
        atol=1e-10,
        rtol=0.0,
    ):
        raise ValueError("Sampled torque frames disagree")

    peg_rotation = _validate_rotation(
        current.peg_rotation_world,
        "peg rotation",
    )

    fixture_rotation = _validate_rotation(
        current.receptacle_rotation_world,
        "fixture rotation",
    )

    correction = square_peg_orientation_correction(
        tuple(tuple(float(v) for v in row) for row in peg_rotation),
        tuple(tuple(float(v) for v in row) for row in fixture_rotation),
    )

    orientation = _physical_array(
        correction.error_vector_world_rad,
        (3,),
        "orientation error",
    )

    previous = _physical_array(
        current.previous_arm_targets_rad,
        (7,),
        "previous targets",
    )

    physical = np.concatenate(
        (
            joints,
            velocities,
            center - peg,
            force,
            torque,
            orientation,
            previous,
        )
    )

    with np.errstate(over="ignore", invalid="ignore"):
        encoded = physical.astype(np.float32)

    observation = validate_observation(encoded)

    return V2Observation(
        version=OBSERVATION_VERSION,
        contract_sha256=observation_contract_sha256(),
        telemetry_sha256=telemetry.contract_sha256,
        physics_step=telemetry.physics_step,
        time_s=current.time_s,
        wrench_configuration_time_s=transition.configuration_time_s,
        sample_kind=transition.kind,
        values=tuple(float(value) for value in observation),
    )


def tracking_error_rad(
    observation: V2Observation,
) -> Float64Array:
    """Compute tracking error from canonical learner features."""
    values = observation.as_array().astype(np.float64)

    return np.asarray(
        values[PREVIOUS_TARGET_SLICE]
        - values[JOINT_POSITION_SLICE],
        dtype=np.float64,
    )
