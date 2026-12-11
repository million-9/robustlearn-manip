"""Read-only physical diagnostics for DAgger recovery experiments.

Experimental thresholds are not validated hardware safety limits.
The original insertion task evaluator remains unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy as np
from numpy.typing import NDArray

from robustlearn.bc_sim_adapter import bc_observation_from_env
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import (
    current_control_targets,
    panda_arm_actuator_ids,
    panda_site_spatial_jacobian,
)

FloatArray = NDArray[np.float64]


class RecoveryStateKind(StrEnum):
    """Eligibility classifications, not proven recovery outcomes."""

    CANDIDATE = "candidate"
    TERMINAL_SUCCESS = "terminal_success"
    TERMINAL_FAILURE = "terminal_failure"
    EXCESSIVE_DEPTH = "excessive_depth"
    UNINTENDED_CONTACT = "unintended_contact"
    FORCE_LIMIT = "force_limit"
    INVALID_STATE = "invalid_state"


@dataclass(frozen=True)
class RecoveryLimits:
    """Provisional simulation-only experimental limits."""

    maximum_depth_m: float = 0.015
    maximum_wrist_force_n: float = 50.0
    loaded_contact_threshold_n: float = 0.01

    def __post_init__(self) -> None:
        for name in (
            "maximum_depth_m",
            "maximum_wrist_force_n",
            "loaded_contact_threshold_n",
        ):
            value = getattr(self, name)

            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class RecoveryContact:
    """One sampled MuJoCo contact, expressed in physical units."""

    geom1_id: int
    geom2_id: int
    geom1_name: str
    geom2_name: str
    body1_name: str
    body2_name: str
    distance_m: float
    normal_force_n: float
    tangential_force_n: float
    force_magnitude_n: float
    peg_fixture_contact: bool


@dataclass(frozen=True)
class RecoveryState:
    """Detached state for expert queries at a policy decision boundary."""

    time_s: float
    observation: tuple[float, ...]
    measured_joints_rad: tuple[float, ...]
    previous_arm_targets_rad: tuple[float, ...]
    actuator_controls: tuple[float, ...]
    arm_lower_rad: tuple[float, ...]
    arm_upper_rad: tuple[float, ...]
    peg_tip_position_m: tuple[float, ...]
    receptacle_position_m: tuple[float, ...]
    insertion_axis_world: tuple[float, ...]
    lateral_vector_m: tuple[float, ...]
    peg_rotation_world: tuple[tuple[float, ...], ...]
    receptacle_rotation_world: tuple[tuple[float, ...], ...]
    peg_tip_jacobian: tuple[tuple[float, ...], ...]
    wrist_force_world_n: tuple[float, ...]
    wrist_torque_world_nm: tuple[float, ...]
    insertion_depth_m: float
    lateral_error_m: float
    success_depth_m: float
    success_lateral_tolerance_m: float
    wrist_force_magnitude_n: float
    task_success: bool
    task_failure: bool
    contacts: tuple[RecoveryContact, ...]


def _vector(
    values: FloatArray,
    shape: tuple[int, ...],
    name: str,
) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)

    if array.shape != shape:
        raise ValueError(f"Invalid {name} shape: {array.shape}")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"Nonfinite {name}")

    return array.copy()


def _tuple(values: FloatArray) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def _matrix(values: FloatArray) -> tuple[tuple[float, ...], ...]:
    return tuple(_tuple(row) for row in values)


def _required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    result = int(mujoco.mj_name2id(model, object_type, name))

    if result < 0:
        raise RuntimeError(f"Required MuJoCo object missing: {name}")

    return result


def _object_name(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    object_id: int,
    prefix: str,
) -> str:
    name = mujoco.mj_id2name(model, object_type, object_id)
    return str(name) if name is not None else f"{prefix}_{object_id}"


def _fixture_descendant(
    model: mujoco.MjModel,
    body_id: int,
    fixture_id: int,
) -> bool:
    current = body_id

    while current > 0:
        if current == fixture_id:
            return True

        current = int(model.body_parentid[current])

    return False


def read_recovery_contacts(
    env: PandaInsertionEnv,
) -> tuple[RecoveryContact, ...]:
    """Read contacts without advancing or refreshing live physics."""

    model = env.simulation.model
    data = env.simulation.data

    peg_id = _required_id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "peg_collision"
    )

    fixture_id = _required_id(
        model, mujoco.mjtObj.mjOBJ_BODY, "insertion_fixture"
    )

    records: list[RecoveryContact] = []

    for index in range(int(data.ncon)):
        contact = data.contact[index]

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        if not (
            0 <= geom1 < model.ngeom
            and 0 <= geom2 < model.ngeom
        ):
            raise ValueError("Unsupported contact geometry IDs")

        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])

        force = np.zeros(6, dtype=np.float64)

        mujoco.mj_contactForce(model, data, index, force)

        distance = float(contact.dist)

        if not math.isfinite(distance):
            raise ValueError("Nonfinite contact distance")

        if not np.all(np.isfinite(force)):
            raise ValueError("Nonfinite contact wrench")

        intended = (
            geom1 == peg_id
            and _fixture_descendant(model, body2, fixture_id)
        ) or (
            geom2 == peg_id
            and _fixture_descendant(model, body1, fixture_id)
        )

        records.append(
            RecoveryContact(
                geom1_id=geom1,
                geom2_id=geom2,
                geom1_name=_object_name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, geom1, "geom"
                ),
                geom2_name=_object_name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, geom2, "geom"
                ),
                body1_name=_object_name(
                    model, mujoco.mjtObj.mjOBJ_BODY, body1, "body"
                ),
                body2_name=_object_name(
                    model, mujoco.mjtObj.mjOBJ_BODY, body2, "body"
                ),
                distance_m=distance,
                normal_force_n=float(abs(force[0])),
                tangential_force_n=float(np.linalg.norm(force[1:3])),
                force_magnitude_n=float(np.linalg.norm(force[:3])),
                peg_fixture_contact=intended,
            )
        )

    return tuple(records)


def capture_recovery_state(
    env: PandaInsertionEnv,
) -> RecoveryState:
    """Read the existing simulator telemetry convention without mutation.

    The caller must provide a paused simulator at a decision boundary.
    No mj_step, mj_forward, reset, or control assignment is performed.
    """

    simulation = env.simulation
    model = simulation.model
    data = simulation.data

    time_s = float(data.time)

    if not math.isfinite(time_s) or time_s < 0.0:
        raise ValueError("Invalid simulation time")

    for name in (
        "qpos",
        "qvel",
        "act",
        "ctrl",
        "qacc_warmstart",
        "qfrc_applied",
        "xfrc_applied",
        "sensordata",
    ):
        if not np.all(np.isfinite(getattr(data, name))):
            raise ValueError(f"Nonfinite simulator state: {name}")

    observation = _vector(
        bc_observation_from_env(env).astype(np.float64),
        (23,),
        "canonical observation",
    )

    sensors = simulation.sensor_snapshot()

    measured_joints = _vector(
        sensors.joint_positions, (7,), "measured joints"
    )

    if not np.array_equal(
        observation[:7],
        measured_joints.astype(np.float32).astype(np.float64),
    ):
        raise ValueError("Observation and joint feedback disagree")

    arm_ids = list(panda_arm_actuator_ids(model))

    controls = _vector(
        current_control_targets(data), (8,), "actuator controls"
    )

    bounds = _vector(
        model.actuator_ctrlrange, (8, 2), "actuator limits"
    )

    if (
        np.any(bounds[:, 0] > bounds[:, 1])
        or np.any(controls < bounds[:, 0])
        or np.any(controls > bounds[:, 1])
    ):
        raise ValueError("Invalid current actuator controls")

    peg_id = _required_id(
        model, mujoco.mjtObj.mjOBJ_SITE, "peg_tip"
    )

    center_id = _required_id(
        model, mujoco.mjtObj.mjOBJ_SITE, "receptacle_center"
    )

    axis_id = _required_id(
        model, mujoco.mjtObj.mjOBJ_SITE, "insertion_axis"
    )

    wrist_id = _required_id(
        model, mujoco.mjtObj.mjOBJ_SITE, "panda_wrist_ft"
    )

    peg = _vector(data.site_xpos[peg_id], (3,), "peg position")
    center = _vector(
        data.site_xpos[center_id], (3,), "receptacle position"
    )

    axis = (
        _vector(data.site_xpos[axis_id], (3,), "axis position")
        - center
    )

    norm = float(np.linalg.norm(axis))

    if not math.isfinite(norm) or norm <= np.finfo(np.float64).eps:
        raise ValueError("Invalid insertion axis")

    axis = axis / norm

    delta = peg - center
    axial_offset = float(np.dot(delta, axis))
    lateral = delta - axial_offset * axis

    peg_rotation = _vector(
        data.site_xmat[peg_id].reshape(3, 3),
        (3, 3),
        "peg rotation",
    )

    receptacle_rotation = _vector(
        data.site_xmat[center_id].reshape(3, 3),
        (3, 3),
        "receptacle rotation",
    )

    wrist_rotation = _vector(
        data.site_xmat[wrist_id].reshape(3, 3),
        (3, 3),
        "wrist rotation",
    )

    force = _vector(
        wrist_rotation @ sensors.wrist_force,
        (3,),
        "world wrist force",
    )

    torque = _vector(
        wrist_rotation @ sensors.wrist_torque,
        (3,),
        "world wrist torque",
    )

    jacobian = _vector(
        panda_site_spatial_jacobian(model, data, "peg_tip"),
        (6, 7),
        "peg-tip Jacobian",
    )

    task = simulation.task_status(config=env.config)

    if float(data.time) != time_s:
        raise RuntimeError("Simulation advanced during state capture")

    return RecoveryState(
        time_s=time_s,
        observation=_tuple(observation),
        measured_joints_rad=_tuple(measured_joints),
        previous_arm_targets_rad=_tuple(controls[arm_ids]),
        actuator_controls=_tuple(controls),
        arm_lower_rad=_tuple(bounds[arm_ids, 0]),
        arm_upper_rad=_tuple(bounds[arm_ids, 1]),
        peg_tip_position_m=_tuple(peg),
        receptacle_position_m=_tuple(center),
        insertion_axis_world=_tuple(axis),
        lateral_vector_m=_tuple(lateral),
        peg_rotation_world=_matrix(peg_rotation),
        receptacle_rotation_world=_matrix(receptacle_rotation),
        peg_tip_jacobian=_matrix(jacobian),
        wrist_force_world_n=_tuple(force),
        wrist_torque_world_nm=_tuple(torque),
        insertion_depth_m=float(task.insertion_depth),
        lateral_error_m=float(task.lateral_error),
        success_depth_m=env.config.success_insertion_depth_m,
        success_lateral_tolerance_m=(
            env.config.success_lateral_tolerance_m
        ),
        wrist_force_magnitude_n=float(np.linalg.norm(force)),
        task_success=task.success,
        task_failure=task.failure,
        contacts=read_recovery_contacts(env),
    )


def classify_recovery_state(
    state: RecoveryState,
    limits: RecoveryLimits,
) -> RecoveryStateKind:
    """Classify a captured state without declaring recovery feasibility.

    Independent experimental violations take precedence over task success.
    """

    scalar_values = (
        state.time_s,
        state.insertion_depth_m,
        state.lateral_error_m,
        state.wrist_force_magnitude_n,
        state.success_depth_m,
        state.success_lateral_tolerance_m,
    )

    if not all(math.isfinite(value) for value in scalar_values):
        return RecoveryStateKind.INVALID_STATE

    vectors = (
        (state.observation, (23,)),
        (state.measured_joints_rad, (7,)),
        (state.previous_arm_targets_rad, (7,)),
        (state.actuator_controls, (8,)),
        (state.arm_lower_rad, (7,)),
        (state.arm_upper_rad, (7,)),
        (state.peg_tip_position_m, (3,)),
        (state.receptacle_position_m, (3,)),
        (state.insertion_axis_world, (3,)),
        (state.lateral_vector_m, (3,)),
        (state.peg_rotation_world, (3, 3)),
        (state.receptacle_rotation_world, (3, 3)),
        (state.peg_tip_jacobian, (6, 7)),
        (state.wrist_force_world_n, (3,)),
        (state.wrist_torque_world_nm, (3,)),
    )

    for values, shape in vectors:
        array = np.asarray(values, dtype=np.float64)

        if array.shape != shape or not np.all(np.isfinite(array)):
            return RecoveryStateKind.INVALID_STATE

    if (
        state.time_s < 0.0
        or state.lateral_error_m < 0.0
        or state.wrist_force_magnitude_n < 0.0
        or state.success_depth_m <= 0.0
        or state.success_lateral_tolerance_m <= 0.0
        or limits.maximum_depth_m <= state.success_depth_m
        or (state.task_success and state.task_failure)
        or np.any(
            np.asarray(state.arm_lower_rad)
            > np.asarray(state.arm_upper_rad)
        )
    ):
        return RecoveryStateKind.INVALID_STATE

    for contact in state.contacts:
        if not all(
            math.isfinite(value)
            for value in (
                contact.distance_m,
                contact.normal_force_n,
                contact.tangential_force_n,
                contact.force_magnitude_n,
            )
        ):
            return RecoveryStateKind.INVALID_STATE

        if (
            contact.normal_force_n < 0.0
            or contact.tangential_force_n < 0.0
            or contact.force_magnitude_n < 0.0
        ):
            return RecoveryStateKind.INVALID_STATE

    if state.insertion_depth_m >= limits.maximum_depth_m:
        return RecoveryStateKind.EXCESSIVE_DEPTH

    if state.wrist_force_magnitude_n >= limits.maximum_wrist_force_n:
        return RecoveryStateKind.FORCE_LIMIT

    if any(
        not contact.peg_fixture_contact
        and contact.force_magnitude_n >= limits.loaded_contact_threshold_n
        for contact in state.contacts
    ):
        return RecoveryStateKind.UNINTENDED_CONTACT

    if state.task_failure:
        return RecoveryStateKind.TERMINAL_FAILURE

    if state.task_success:
        return RecoveryStateKind.TERMINAL_SUCCESS

    return RecoveryStateKind.CANDIDATE
