"""Independent reconstruction of persisted V2 physical evidence."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robustlearn.prospective_recovery import PhysicalMeasurement
from robustlearn.prospective_recovery_integrity import (
    EvidenceIntegrityError,
    count,
    require,
)
from robustlearn.v2_termination import DEFAULT_TERMINATION_CONFIG, StopReason

CONFIG = DEFAULT_TERMINATION_CONFIG

FloatArray = NDArray[np.float64]

ABSOLUTE_TOLERANCE = 1e-10
RELATIVE_TOLERANCE = 1e-10


def physical_array(
    values: Any,
    shape: tuple[int, ...],
) -> FloatArray:
    raw = np.asarray(values)

    require(
        raw.dtype.kind in "fiu",
        "Invalid physical array dtype",
    )

    result = np.asarray(
        raw,
        dtype=np.float64,
    )

    require(
        result.shape == shape,
        "Invalid physical array shape",
    )

    require(
        bool(np.all(np.isfinite(result))),
        "Nonfinite physical array",
    )

    return result


def scalar(value: Any) -> float:
    require(
        type(value) in (int, float),
        "Invalid physical scalar",
    )

    result = float(value)

    require(
        math.isfinite(result),
        "Nonfinite physical scalar",
    )

    return result


def magnitude(value: Any) -> float:
    result = scalar(value)

    require(
        result >= 0.0,
        "Negative physical magnitude",
    )

    return result


def boolean(value: Any) -> bool:
    if type(value) is not bool:
        raise EvidenceIntegrityError("Invalid physical boolean")

    return value


def close(
    first: float,
    second: float,
    *,
    message: str,
    atol: float = ABSOLUTE_TOLERANCE,
    rtol: float = RELATIVE_TOLERANCE,
) -> None:
    require(
        math.isclose(
            first,
            second,
            abs_tol=atol,
            rel_tol=rtol,
        ),
        message,
    )


def rotation_matrix(values: Any) -> FloatArray:
    rotation = physical_array(
        values,
        (3, 3),
    )

    require(
        bool(
            np.allclose(
                rotation.T @ rotation,
                np.eye(3),
                atol=1e-8,
                rtol=0.0,
            )
        ),
        "Nonorthogonal rotation",
    )

    close(
        float(np.linalg.det(rotation)),
        1.0,
        message="Improper rotation",
        atol=1e-8,
        rtol=0.0,
    )

    return rotation


def nearest_square_orientation(
    peg_rotation: Any,
    fixture_rotation: Any,
) -> tuple[float, FloatArray]:
    """Independently evaluate all four square-peg symmetries."""

    peg = rotation_matrix(peg_rotation)
    fixture = rotation_matrix(fixture_rotation)

    nominal = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )

    candidates: list[tuple[float, int, FloatArray]] = []

    for index in range(4):
        yaw = index * math.pi / 2.0

        c = math.cos(yaw)
        s = math.sin(yaw)

        yaw_matrix = np.asarray(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        error = fixture @ yaw_matrix @ nominal @ peg.T

        cosine = float(
            np.clip(
                (np.trace(error) - 1.0) / 2.0,
                -1.0,
                1.0,
            )
        )

        candidates.append((math.acos(cosine), index, error))

    angle, _, error = min(
        candidates,
        key=lambda item: (item[0], item[1]),
    )

    skew = np.asarray(
        [
            error[2, 1] - error[1, 2],
            error[0, 2] - error[2, 0],
            error[1, 0] - error[0, 1],
        ],
        dtype=np.float64,
    )

    if angle < 1e-7:
        vector = np.asarray(
            0.5 * skew,
            dtype=np.float64,
        )
    else:
        require(
            angle < math.pi - 1e-4,
            "Unsupported near-antipodal orientation",
        )

        vector = np.asarray(
            angle / (2.0 * math.sin(angle)) * skew,
            dtype=np.float64,
        )

    return angle, vector


def reconstruct_measurement(
    boundary: dict[str, Any],
) -> PhysicalMeasurement:
    """Reconstruct geometry, motion, tracking and contact loads."""

    telemetry = boundary["telemetry"]
    current = telemetry["current"]
    transition = telemetry["transition"]
    observation = boundary["observation"]

    step = count(telemetry["physics_step"])

    require(
        step <= CONFIG.maximum_episode_steps,
        "Physics horizon exceeded",
    )

    peg = physical_array(
        current["peg_tip_position_m"],
        (3,),
    )

    center = physical_array(
        current["receptacle_position_m"],
        (3,),
    )

    axis = physical_array(
        current["insertion_axis_world"],
        (3,),
    )

    close(
        float(np.linalg.norm(axis)),
        1.0,
        message="Invalid insertion axis",
        atol=1e-8,
        rtol=0.0,
    )

    fixture = rotation_matrix(current["receptacle_rotation_world"])

    require(
        bool(
            np.allclose(
                fixture[:, 2],
                axis,
                atol=1e-8,
                rtol=0.0,
            )
        ),
        "Fixture axis mismatch",
    )

    relative = peg - center

    axial = float(np.dot(relative, axis))

    depth = -axial

    lateral = float(np.linalg.norm(relative - axial * axis))

    close(
        depth,
        scalar(current["insertion_depth_m"]),
        message="Stored kinematic depth mismatch",
    )

    close(
        lateral,
        magnitude(current["lateral_error_m"]),
        message="Stored kinematic lateral error mismatch",
    )

    orientation, orientation_vector = nearest_square_orientation(
        current["peg_rotation_world"],
        current["receptacle_rotation_world"],
    )

    joints = physical_array(
        current["joint_positions_rad"],
        (7,),
    )

    velocities = physical_array(
        current["joint_velocities_rad_s"],
        (7,),
    )

    previous_targets = physical_array(
        current["previous_arm_targets_rad"],
        (7,),
    )

    force = physical_array(
        transition["wrist_force_world_n"],
        (3,),
    )

    torque = physical_array(
        transition["wrist_torque_world_nm"],
        (3,),
    )

    sampled_rotation = rotation_matrix(transition["wrist_rotation_world"])

    for local_name, world_vector in (
        ("wrist_force_local_n", force),
        ("wrist_torque_local_nm", torque),
    ):
        local = physical_array(
            transition[local_name],
            (3,),
        )

        require(
            bool(
                np.allclose(
                    sampled_rotation @ local,
                    world_vector,
                    atol=1e-10,
                    rtol=0.0,
                )
            ),
            "Sampled wrench frame mismatch",
        )

    linear_velocity = physical_array(
        current["peg_tip_linear_velocity_world_m_s"],
        (3,),
    )

    angular_velocity = physical_array(
        current["peg_tip_angular_velocity_world_rad_s"],
        (3,),
    )

    expected_observation = np.concatenate(
        (
            joints,
            velocities,
            center - peg,
            force,
            torque,
            orientation_vector,
            previous_targets,
        )
    ).astype(np.float32)

    stored_observation = physical_array(
        observation["values"],
        (33,),
    )

    require(
        bool(
            np.array_equal(
                expected_observation.astype(np.float64),
                stored_observation,
            )
        ),
        "O33 reconstruction mismatch",
    )

    peg_normal = 0.0
    unintended_normal = 0.0

    loaded_peg = False
    unintended_loaded = False

    for contact in transition["contacts"]:
        scalar(contact["distance_m"])

        normal = magnitude(contact["normal_force_n"])

        tangent = magnitude(contact["tangential_force_n"])

        force_magnitude = magnitude(contact["force_magnitude_n"])

        close(
            force_magnitude,
            math.hypot(normal, tangent),
            message="Contact force magnitude mismatch",
            atol=1e-9,
            rtol=1e-9,
        )

        loaded = force_magnitude >= CONFIG.loaded_contact_threshold_n

        if boolean(contact["peg_fixture_contact"]):
            peg_normal += normal
            loaded_peg = loaded_peg or loaded

        else:
            unintended_normal += normal
            unintended_loaded = unintended_loaded or loaded

    return PhysicalMeasurement(
        physics_step=step,
        depth_m=depth,
        lateral_error_m=lateral,
        orientation_error_rad=orientation,
        linear_speed_m_s=float(np.linalg.norm(linear_velocity)),
        angular_speed_rad_s=float(np.linalg.norm(angular_velocity)),
        tracking_error_rad=float(np.max(np.abs(previous_targets - joints))),
        wrist_force_n=float(np.linalg.norm(force)),
        peg_normal_load_n=peg_normal,
        unintended_normal_load_n=unintended_normal,
        loaded_peg_contact=loaded_peg,
        unintended_loaded_contact=unintended_loaded,
    )


def compare_measurement(
    reconstructed: PhysicalMeasurement,
    recorded: dict[str, Any],
) -> None:
    expected = asdict(reconstructed)

    require(
        set(recorded) == set(expected),
        "Physical measurement schema mismatch",
    )

    for name, value in expected.items():
        stored = recorded[name]

        if type(value) is bool:
            require(
                boolean(stored) == value,
                f"Physical measurement mismatch: {name}",
            )

        elif type(value) is int:
            require(
                count(stored) == value,
                f"Physical measurement mismatch: {name}",
            )

        else:
            close(
                scalar(value),
                scalar(stored),
                message=(f"Physical measurement mismatch: {name}"),
            )


def physically_qualified(
    measurement: PhysicalMeasurement,
) -> bool:
    return (
        CONFIG.target_depth_m <= measurement.depth_m < CONFIG.maximum_depth_m
        and measurement.lateral_error_m <= CONFIG.success_lateral_tolerance_m
        and measurement.orientation_error_rad <= CONFIG.orientation_tolerance_rad
        and measurement.linear_speed_m_s <= CONFIG.maximum_linear_speed_m_s
        and measurement.angular_speed_rad_s <= CONFIG.maximum_angular_speed_rad_s
        and measurement.wrist_force_n < CONFIG.maximum_wrist_force_n
        and not measurement.unintended_loaded_contact
    )


@dataclass
class IndependentTermination:
    """Reconstruct monitor decisions from physical measurements."""

    last_step: int = 0
    arrival_step: int | None = None
    dwell_start_step: int | None = None
    finished: bool = False

    def update(
        self,
        measurement: PhysicalMeasurement,
    ) -> dict[str, Any]:
        step = measurement.physics_step

        require(
            not self.finished,
            "Physical boundary after termination",
        )

        require(
            step == self.last_step + 1,
            "Nonconsecutive physical reconstruction",
        )

        self.last_step = step

        reason: str | None = None

        qualified = False
        velocity_qualified = False

        phase = "approach"

        if measurement.depth_m >= CONFIG.maximum_depth_m:
            reason = StopReason.EXCESSIVE_DEPTH.value

        elif measurement.wrist_force_n >= CONFIG.maximum_wrist_force_n:
            reason = StopReason.FORCE_LIMIT.value

        elif measurement.unintended_loaded_contact:
            reason = StopReason.UNINTENDED_CONTACT.value

        elif (
            measurement.depth_m > 0.0
            and measurement.lateral_error_m >= CONFIG.failure_lateral_error_m
        ):
            reason = StopReason.LATERAL_FAILURE.value

        geometric = (
            measurement.depth_m >= CONFIG.target_depth_m
            and measurement.lateral_error_m <= CONFIG.success_lateral_tolerance_m
        )

        if reason is None:
            qualified = (
                geometric and measurement.orientation_error_rad <= CONFIG.orientation_tolerance_rad
            )

            velocity_qualified = (
                measurement.linear_speed_m_s <= CONFIG.maximum_linear_speed_m_s
                and measurement.angular_speed_rad_s <= CONFIG.maximum_angular_speed_rad_s
            )

            if geometric and not qualified:
                reason = StopReason.ORIENTATION_FAILURE.value

            elif self.arrival_step is not None and not qualified:
                reason = StopReason.ARRIVAL_LOST.value

        if reason is not None:
            qualified = False
            velocity_qualified = False
            self.dwell_start_step = None

        elif qualified:
            if self.arrival_step is None:
                self.arrival_step = step

            if velocity_qualified:
                phase = "dwell"

                if self.dwell_start_step is None:
                    self.dwell_start_step = step

                if step - self.dwell_start_step >= CONFIG.dwell_steps:
                    reason = StopReason.SUCCESS.value

            else:
                self.dwell_start_step = None
                phase = "settling"

        else:
            self.dwell_start_step = None

        dwell = 0 if self.dwell_start_step is None else step - self.dwell_start_step

        hold = 0 if self.arrival_step is None else step - self.arrival_step

        if reason is None:
            if step >= CONFIG.maximum_episode_steps:
                reason = StopReason.EPISODE_HORIZON.value

            elif self.arrival_step is not None and hold >= CONFIG.maximum_hold_steps:
                reason = StopReason.HOLD_BUDGET.value

        truncated = reason in {
            StopReason.EPISODE_HORIZON.value,
            StopReason.HOLD_BUDGET.value,
        }

        terminated = reason is not None and not truncated

        self.finished = reason is not None

        if self.finished:
            phase = "finished"

        return {
            "physics_step": step,
            "phase": phase,
            "terminated": terminated,
            "truncated": truncated,
            "reason": reason,
            "qualified_arrival": qualified,
            "velocity_qualified": velocity_qualified,
            "arrival_step": self.arrival_step,
            "dwell_elapsed_steps": dwell,
            "hold_elapsed_steps": hold,
        }


def verify_physical_transition(
    transition: dict[str, Any],
    monitor: IndependentTermination,
) -> PhysicalMeasurement:
    boundary = transition["boundary"]

    measurement = reconstruct_measurement(boundary)

    compare_measurement(
        measurement,
        transition["measurement"],
    )

    decision = monitor.update(measurement)

    require(
        decision == boundary["decision"],
        (f"Independent termination decision mismatch at physics step {measurement.physics_step}"),
    )

    return measurement
