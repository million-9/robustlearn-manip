"""Versioned, dual-source telemetry for V2 insertion experiments.

Current-state kinematics are reconstructed on scratch MuJoCo data.
Original transition sensor and contact measurements are preserved.

This module owns its physics stepping but does not implement episode
termination, settling, expert eligibility, or hardware safety.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy as np
from numpy.typing import ArrayLike, NDArray

from robustlearn.dagger_recovery_state import (
    RecoveryContact,
    read_recovery_contacts,
)
from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.sim.control import (
    panda_arm_actuator_ids,
    panda_site_spatial_jacobian,
)
from robustlearn.sim.panda import PANDA_ARM_JOINT_NAMES
from robustlearn.sim.sensing import PandaSensorReader
from robustlearn.sim.task import evaluate_insertion_task

FloatArray = NDArray[np.float64]
Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]

TELEMETRY_VERSION = "v2_dual_source_telemetry_1"

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

PHYSICS_TIMESTEP_S = 0.002
TIME_TOLERANCE_S = 1e-10


class TelemetrySampleKind(StrEnum):
    """Distinguish reset initialization from executed transitions."""

    RESET = "reset"
    COMPLETED_TRANSITION = "completed_transition"


def telemetry_contract() -> dict[str, object]:
    """Return explicit source and temporal semantics."""
    return {
        "schema_version": 1,
        "telemetry_version": TELEMETRY_VERSION,
        "physics_timestep_s": PHYSICS_TIMESTEP_S,
        "integrator": "implicitfast",
        "kinematic_source": "post_integration_scratch_kinematics_compos",
        "joint_state_source": "current_integrated_qpos_qvel",
        "wrench_source": "original_cached_transition_sensordata",
        "wrench_rotation_source": "original_cached_wrist_rotation",
        "contact_source": "original_cached_transition_contacts",
        "transition_joint_source": "cached_pre_integration_sensors",
        "reset_source": "reset_forward_initialization",
        "command_source": "last_applied_actuator_controls",
        "sampling_semantics": "explicit_dual_source_not_simultaneous",
        "measurement_timestamp_semantics": (
            "transition_evaluation_configuration_not_hardware_timestamp"
        ),
        "scratch_dynamics_recomputation": False,
    }


def telemetry_contract_sha256() -> str:
    """Fingerprint the telemetry semantics."""
    payload = json.dumps(
        telemetry_contract(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class TransitionTelemetry:
    """Original sampled values associated with a physics transition."""

    kind: TelemetrySampleKind
    configuration_time_s: float
    available_time_s: float
    transition_start_s: float | None
    transition_end_s: float | None

    sampled_joint_positions_rad: Vector
    sampled_joint_velocities_rad_s: Vector

    wrist_rotation_world: Matrix
    wrist_force_local_n: Vector
    wrist_torque_local_nm: Vector
    wrist_force_world_n: Vector
    wrist_torque_world_nm: Vector

    contacts: tuple[RecoveryContact, ...]
    actuator_controls: Vector


@dataclass(frozen=True)
class CurrentKinematics:
    """Kinematics reconstructed at the current integration boundary."""

    time_s: float
    joint_positions_rad: Vector
    joint_velocities_rad_s: Vector
    previous_arm_targets_rad: Vector

    peg_tip_position_m: Vector
    receptacle_position_m: Vector
    insertion_axis_world: Vector
    lateral_vector_m: Vector

    peg_rotation_world: Matrix
    receptacle_rotation_world: Matrix
    wrist_rotation_world: Matrix

    peg_tip_jacobian: Matrix

    peg_tip_linear_velocity_world_m_s: Vector
    peg_tip_angular_velocity_world_rad_s: Vector

    insertion_depth_m: float
    lateral_error_m: float


@dataclass(frozen=True)
class V2Telemetry:
    """Detached telemetry without a false simultaneity guarantee."""

    contract_version: str
    contract_sha256: str
    physics_step: int
    current: CurrentKinematics
    transition: TransitionTelemetry


def _array(
    values: ArrayLike,
    shape: tuple[int, ...],
    name: str,
) -> FloatArray:
    result = np.asarray(values, dtype=np.float64)

    if result.shape != shape:
        raise ValueError(f"Invalid {name} shape: {result.shape}")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"Nonfinite {name}")

    return result.copy()


def _vector(
    values: ArrayLike,
    length: int,
    name: str,
) -> Vector:
    result = _array(values, (length,), name)

    return tuple(float(value) for value in result)


def _matrix(
    values: ArrayLike,
    rows: int,
    columns: int,
    name: str,
) -> Matrix:
    result = _array(values, (rows, columns), name)

    return tuple(
        tuple(float(value) for value in row)
        for row in result
    )


def _rotation(
    values: ArrayLike,
    name: str,
) -> FloatArray:
    rotation = _array(values, (3, 3), name)

    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-8,
        rtol=0.0,
    ):
        raise ValueError(f"Nonorthogonal {name}")

    if not math.isclose(
        float(np.linalg.det(rotation)),
        1.0,
        abs_tol=1e-8,
        rel_tol=0.0,
    ):
        raise ValueError(f"Improper {name}")

    return rotation


def _object_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    result = int(
        mujoco.mj_name2id(model, object_type, name)
    )

    if result < 0:
        raise ValueError(f"Required model object missing: {name}")

    return result


def _integration_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> FloatArray:
    values = np.empty(
        mujoco.mj_stateSize(model, STATE_SPEC),
        dtype=np.float64,
    )

    mujoco.mj_getState(model, data, values, STATE_SPEC)

    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite integration state")

    return values


class V2TelemetrySampler:
    """Own a reset and single-physics-step telemetry sequence.

    The caller must provide an exclusively controlled environment.
    Do not call env.step(), simulation.step(), mj_forward(), or
    otherwise modify simulator data between sampler operations.

    This sampler does not use or maintain the legacy Gymnasium
    elapsed-step counter. A subsequent V2 execution runtime must
    own episode termination and truncation.
    """

    def __init__(self, env: PandaInsertionEnv) -> None:
        self.env = env
        self.model = env.simulation.model
        self.data = env.simulation.data

        if env.frame_skip != 1:
            raise ValueError("V2 telemetry requires frame_skip=1")

        if not math.isclose(
            env.simulation.timestep,
            PHYSICS_TIMESTEP_S,
            abs_tol=1e-12,
            rel_tol=0.0,
        ):
            raise ValueError("Unsupported physics timestep")

        if int(self.model.opt.integrator) != int(
            mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        ):
            raise ValueError("Unsupported telemetry integrator")

        if self.model.nu != 8:
            raise ValueError("Unexpected actuator dimension")

        self._scratch = mujoco.MjData(self.model)
        self._reader = PandaSensorReader(self.model)

        self._arm_ids = list(
            panda_arm_actuator_ids(self.model)
        )

        self._qpos_ids: list[int] = []
        self._dof_ids: list[int] = []

        for name in PANDA_ARM_JOINT_NAMES:
            joint_id = _object_id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            if int(self.model.jnt_type[joint_id]) != int(
                mujoco.mjtJoint.mjJNT_HINGE
            ):
                raise ValueError("Expected Panda hinge joint")

            self._qpos_ids.append(
                int(self.model.jnt_qposadr[joint_id])
            )

            self._dof_ids.append(
                int(self.model.jnt_dofadr[joint_id])
            )

        self._site_ids = {
            name: _object_id(
                self.model,
                mujoco.mjtObj.mjOBJ_SITE,
                name,
            )
            for name in (
                "peg_tip",
                "receptacle_center",
                "insertion_axis",
                "panda_wrist_ft",
            )
        }

        self._contract_sha256 = telemetry_contract_sha256()

        self._last: V2Telemetry | None = None
        self._expected_state: FloatArray | None = None
        self._expected_body_pos: FloatArray | None = None
        self._expected_body_quat: FloatArray | None = None

    @property
    def latest(self) -> V2Telemetry:
        """Return the last immutable sample without recomputation."""
        if self._last is None:
            raise RuntimeError("Telemetry sampler requires reset")

        return self._last

    def _verify_ownership(self) -> None:
        if (
            self.env.simulation.model is not self.model
            or self.env.simulation.data is not self.data
        ):
            self._last = None
            self._expected_state = None

            raise RuntimeError("Simulator ownership changed")

        if (
            self._expected_state is None
            or self._expected_body_pos is None
            or self._expected_body_quat is None
        ):
            raise RuntimeError("Telemetry sampler requires reset")

        unchanged = (
            np.array_equal(
                _integration_state(self.model, self.data),
                self._expected_state,
            )
            and np.array_equal(
                self.model.body_pos,
                self._expected_body_pos,
            )
            and np.array_equal(
                self.model.body_quat,
                self._expected_body_quat,
            )
        )

        if not unchanged:
            self._last = None
            self._expected_state = None

            raise RuntimeError(
                "Simulator changed outside telemetry sampler"
            )

    def reset(self, *, seed: int | None = None) -> V2Telemetry:
        """Reset the environment and capture initialization telemetry."""
        self._last = None
        self._expected_state = None

        if (
            self.env.simulation.model is not self.model
            or self.env.simulation.data is not self.data
        ):
            raise RuntimeError("Simulator ownership changed")

        self.env.reset(seed=seed)

        if float(self.data.time) != 0.0:
            raise RuntimeError("Expected zero-time reset")

        result = self._capture(
            physics_step=0,
            transition_start_s=None,
        )

        np.testing.assert_array_equal(
            result.current.joint_positions_rad,
            result.transition.sampled_joint_positions_rad,
        )

        np.testing.assert_array_equal(
            result.current.joint_velocities_rad_s,
            result.transition.sampled_joint_velocities_rad_s,
        )

        self._remember(result)

        return result

    def _remember(self, result: V2Telemetry) -> None:
        self._expected_state = _integration_state(
            self.model,
            self.data,
        )

        self._expected_body_pos = self.model.body_pos.copy()
        self._expected_body_quat = self.model.body_quat.copy()

        self._last = result

    def advance(self, command: ArrayLike) -> V2Telemetry:
        """Execute one physics step and capture its two telemetry sources."""
        self._verify_ownership()

        previous = self.latest

        action = _array(command, (8,), "actuator command")

        if not self.env.action_space.contains(action):
            raise ValueError("Actuator command outside limits")

        start = float(self.data.time)

        # A failed transition must not leave the sampler usable
        # with an obsolete successful sample.
        self._last = None
        self._expected_state = None

        self.data.ctrl[:] = action

        self.env.simulation.step(1)

        end = float(self.data.time)

        if not math.isclose(
            end - start,
            PHYSICS_TIMESTEP_S,
            abs_tol=TIME_TOLERANCE_S,
            rel_tol=0.0,
        ):
            raise RuntimeError("Unexpected physics transition duration")

        result = self._capture(
            physics_step=previous.physics_step + 1,
            transition_start_s=start,
        )

        if (
            result.transition.sampled_joint_positions_rad
            != previous.current.joint_positions_rad
            or result.transition.sampled_joint_velocities_rad_s
            != previous.current.joint_velocities_rad_s
        ):
            raise RuntimeError(
                "Cached joint measurements disagree with "
                "the previous integration boundary"
            )

        self._remember(result)

        return result

    def _capture(
        self,
        *,
        physics_step: int,
        transition_start_s: float | None,
    ) -> V2Telemetry:
        model = self.model
        data = self.data

        time_s = float(data.time)

        if not math.isfinite(time_s) or time_s < 0.0:
            raise ValueError("Invalid simulation time")

        before = _integration_state(model, data)

        # Read original sensor and contact records BEFORE
        # reconstructing current-state kinematics.
        sensors = self._reader.snapshot(data)
        contacts = read_recovery_contacts(self.env)

        sampled_wrist_rotation = _rotation(
            data.site_xmat[
                self._site_ids["panda_wrist_ft"]
            ].reshape(3, 3),
            "sampled wrist rotation",
        )

        local_force = _array(
            sensors.wrist_force,
            (3,),
            "sampled local force",
        )

        local_torque = _array(
            sensors.wrist_torque,
            (3,),
            "sampled local torque",
        )

        controls = _array(
            data.ctrl,
            (8,),
            "actuator controls",
        )

        if not self.env.action_space.contains(controls):
            raise ValueError("Invalid current actuator controls")

        if transition_start_s is None:
            kind = TelemetrySampleKind.RESET
            configuration_time_s = time_s
            transition_end_s = None
        else:
            kind = TelemetrySampleKind.COMPLETED_TRANSITION
            configuration_time_s = transition_start_s
            transition_end_s = time_s

        transition = TransitionTelemetry(
            kind=kind,
            configuration_time_s=configuration_time_s,
            available_time_s=time_s,
            transition_start_s=transition_start_s,
            transition_end_s=transition_end_s,
            sampled_joint_positions_rad=_vector(
                sensors.joint_positions, 7, "sampled joints"
            ),
            sampled_joint_velocities_rad_s=_vector(
                sensors.joint_velocities, 7, "sampled velocities"
            ),
            wrist_rotation_world=_matrix(
                sampled_wrist_rotation, 3, 3, "sampled wrist rotation"
            ),
            wrist_force_local_n=_vector(
                local_force, 3, "local force"
            ),
            wrist_torque_local_nm=_vector(
                local_torque, 3, "local torque"
            ),
            wrist_force_world_n=_vector(
                sampled_wrist_rotation @ local_force,
                3,
                "sampled world force",
            ),
            wrist_torque_world_nm=_vector(
                sampled_wrist_rotation @ local_torque,
                3,
                "sampled world torque",
            ),
            contacts=contacts,
            actuator_controls=_vector(
                controls, 8, "actuator controls"
            ),
        )

        # Only the required kinematic stages are evaluated.
        # Scratch sensor and contact outputs are never consumed.
        scratch = self._scratch

        mujoco.mj_resetData(model, scratch)

        mujoco.mj_setState(
            model,
            scratch,
            before,
            STATE_SPEC,
        )

        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)

        def site_position(name: str) -> FloatArray:
            return _array(
                scratch.site_xpos[self._site_ids[name]],
                (3,),
                name,
            )

        def site_rotation(name: str) -> FloatArray:
            return _rotation(
                scratch.site_xmat[
                    self._site_ids[name]
                ].reshape(3, 3),
                name,
            )

        peg = site_position("peg_tip")
        center = site_position("receptacle_center")
        axis_position = site_position("insertion_axis")

        axis = axis_position - center

        norm = float(np.linalg.norm(axis))

        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Invalid insertion axis")

        axis = axis / norm

        delta = peg - center

        lateral = delta - float(np.dot(delta, axis)) * axis

        peg_rotation = site_rotation("peg_tip")
        fixture_rotation = site_rotation("receptacle_center")
        wrist_rotation = site_rotation("panda_wrist_ft")

        if not np.allclose(
            fixture_rotation[:, 2],
            axis,
            atol=1e-8,
            rtol=0.0,
        ):
            raise ValueError("Fixture orientation and axis disagree")

        joints = _array(
            scratch.qpos[self._qpos_ids],
            (7,),
            "integrated joint positions",
        )

        velocities = _array(
            scratch.qvel[self._dof_ids],
            (7,),
            "integrated joint velocities",
        )

        jacobian = _array(
            panda_site_spatial_jacobian(
                model, scratch, "peg_tip"
            ),
            (6, 7),
            "current peg-tip Jacobian",
        )

        twist = jacobian @ velocities

        task = evaluate_insertion_task(
            peg,
            center,
            axis_position,
            config=self.env.config,
        )

        current = CurrentKinematics(
            time_s=time_s,
            joint_positions_rad=_vector(
                joints, 7, "integrated joints"
            ),
            joint_velocities_rad_s=_vector(
                velocities, 7, "integrated velocities"
            ),
            previous_arm_targets_rad=_vector(
                controls[self._arm_ids], 7, "previous targets"
            ),
            peg_tip_position_m=_vector(
                peg, 3, "peg position"
            ),
            receptacle_position_m=_vector(
                center, 3, "receptacle position"
            ),
            insertion_axis_world=_vector(
                axis, 3, "insertion axis"
            ),
            lateral_vector_m=_vector(
                lateral, 3, "lateral vector"
            ),
            peg_rotation_world=_matrix(
                peg_rotation, 3, 3, "peg rotation"
            ),
            receptacle_rotation_world=_matrix(
                fixture_rotation, 3, 3, "fixture rotation"
            ),
            wrist_rotation_world=_matrix(
                wrist_rotation, 3, 3, "current wrist rotation"
            ),
            peg_tip_jacobian=_matrix(
                jacobian, 6, 7, "peg-tip Jacobian"
            ),
            peg_tip_linear_velocity_world_m_s=_vector(
                twist[:3], 3, "peg linear velocity"
            ),
            peg_tip_angular_velocity_world_rad_s=_vector(
                twist[3:], 3, "peg angular velocity"
            ),
            insertion_depth_m=float(task.insertion_depth),
            lateral_error_m=float(task.lateral_error),
        )

        if not np.array_equal(
            _integration_state(model, data),
            before,
        ):
            raise RuntimeError(
                "Scratch reconstruction modified live integration state"
            )

        return V2Telemetry(
            contract_version=TELEMETRY_VERSION,
            contract_sha256=self._contract_sha256,
            physics_step=physics_step,
            current=current,
            transition=transition,
        )
