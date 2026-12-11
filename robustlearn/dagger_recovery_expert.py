"""Orientation-aware recovery expert for simulated Panda insertion.

This module proposes actions without advancing physics.

A proposed action is a structurally valid recovery candidate,
not a demonstrated safe or physically successful command.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from robustlearn.bc_representation import BCRepresentationConfig
from robustlearn.dagger_labels import ExpertLabel, build_expert_label
from robustlearn.dagger_recovery_state import (
    RecoveryState,
    RecoveryStateKind,
    classify_recovery_state,
)
from robustlearn.task_profiles import (
    DEEP_INSERTION_PROFILE,
    InsertionTaskProfile,
)

FloatArray = NDArray[np.float64]

# Numerical comparison tolerance only; not a physical allowance.
JOINT_COMPARISON_TOLERANCE_RAD = 1e-12


class RecoveryPhase(StrEnum):
    """Stateless recovery action classifications."""

    RETREAT = "retreat"
    ORIENT = "orient"
    ALIGN = "align"
    INSERT = "insert"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class RecoveryExpertConfig:
    """Provisional simulation-only recovery controller parameters."""

    insertion_step_m: float = 0.001
    lateral_step_m: float = 0.001
    retreat_step_m: float = 0.001
    retreat_clearance_m: float = 0.003

    alignment_tolerance_m: float = 0.0003
    orientation_tolerance_rad: float = math.radians(0.5)

    # Strict alignment and retreat eligibility are separate.
    retreat_lateral_threshold_m: float = 0.0008
    retreat_orientation_threshold_rad: float = math.radians(1.0)
    insertion_lateral_step_m: float = 0.0002
    maximum_angular_step_rad: float = math.radians(2.0)

    damping: float = 0.05

    maximum_joint_step_rad: float = 0.03
    maximum_tracking_error_rad: float = 0.03

    axial_recovery_force_n: float = 10.0
    lateral_recovery_force_n: float = 5.0

    def __post_init__(self) -> None:
        for name in (
            "insertion_step_m",
            "lateral_step_m",
            "retreat_step_m",
            "retreat_clearance_m",
            "alignment_tolerance_m",
            "orientation_tolerance_rad",
            "retreat_lateral_threshold_m",
            "retreat_orientation_threshold_rad",
            "insertion_lateral_step_m",
            "maximum_angular_step_rad",
            "damping",
            "maximum_joint_step_rad",
            "maximum_tracking_error_rad",
            "axial_recovery_force_n",
            "lateral_recovery_force_n",
        ):
            value = getattr(self, name)

            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        if (
            self.retreat_lateral_threshold_m
            <= self.alignment_tolerance_m
        ):
            raise ValueError(
                "Retreat lateral threshold must exceed alignment tolerance"
            )

        if (
            self.retreat_orientation_threshold_rad
            <= self.orientation_tolerance_rad
        ):
            raise ValueError(
                "Retreat orientation threshold must exceed orientation tolerance"
            )

        if self.retreat_orientation_threshold_rad >= math.pi / 4:
            raise ValueError("Retreat orientation threshold is excessive")

        if self.insertion_lateral_step_m > self.lateral_step_m:
            raise ValueError(
                "Insertion lateral correction exceeds free-space step"
            )

        if self.orientation_tolerance_rad >= math.pi / 4:
            raise ValueError("Orientation tolerance is excessive")

        if self.maximum_angular_step_rad >= math.pi / 4:
            raise ValueError("Angular step is excessive")


@dataclass(frozen=True)
class OrientationCorrection:
    """Nearest square-symmetric target and world-frame rotation error."""

    target_rotation_world: tuple[tuple[float, ...], ...]
    error_vector_world_rad: tuple[float, ...]
    error_angle_rad: float
    symmetry_index: int


def _rotation_matrix(
    values: ArrayLike,
    name: str,
) -> FloatArray:
    rotation = np.asarray(values, dtype=np.float64)

    if rotation.shape != (3, 3):
        raise ValueError(f"Invalid {name} shape")

    if not np.all(np.isfinite(rotation)):
        raise ValueError(f"Nonfinite {name}")

    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-6,
        rtol=0.0,
    ):
        raise ValueError(f"{name} is not orthogonal")

    if not math.isclose(
        float(np.linalg.det(rotation)),
        1.0,
        abs_tol=1e-6,
        rel_tol=0.0,
    ):
        raise ValueError(f"{name} is not a proper rotation")

    return rotation


def _rotation_angle(rotation: FloatArray) -> float:
    cosine = float(
        np.clip(
            (np.trace(rotation) - 1.0) / 2.0,
            -1.0,
            1.0,
        )
    )

    return math.acos(cosine)


def _rotation_vector(rotation: FloatArray) -> FloatArray:
    """Compute a world-frame SO(3) logarithm for bounded errors."""

    angle = _rotation_angle(rotation)

    skew = np.asarray(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=np.float64,
    )

    if angle < 1e-7:
        return np.asarray(0.5 * skew, dtype=np.float64)

    if angle >= math.pi - 1e-4:
        raise ValueError("Near-antipodal orientation is unsupported")

    return np.asarray(
        angle / (2.0 * math.sin(angle)) * skew,
        dtype=np.float64,
    )


def square_peg_orientation_correction(
    peg_rotation_world: ArrayLike,
    fixture_rotation_world: ArrayLike,
) -> OrientationCorrection:
    """Select the closest of four ideal square-peg orientations."""

    peg = _rotation_matrix(
        peg_rotation_world, "peg rotation"
    )

    fixture = _rotation_matrix(
        fixture_rotation_world, "fixture rotation"
    )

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

        cosine = math.cos(yaw)
        sine = math.sin(yaw)

        rotation_z = np.asarray(
            [
                [cosine, -sine, 0.0],
                [sine, cosine, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        target = fixture @ rotation_z @ nominal

        error = target @ peg.T

        candidates.append(
            (_rotation_angle(error), index, target)
        )

    angle, index, target = min(
        candidates,
        key=lambda item: (item[0], item[1]),
    )

    vector = _rotation_vector(target @ peg.T)

    return OrientationCorrection(
        target_rotation_world=tuple(
            tuple(float(value) for value in row)
            for row in target
        ),
        error_vector_world_rad=tuple(
            float(value) for value in vector
        ),
        error_angle_rad=angle,
        symmetry_index=index,
    )


def _bounded_vector(
    values: FloatArray,
    maximum_norm: float,
) -> FloatArray:
    magnitude = float(np.linalg.norm(values))

    if not math.isfinite(magnitude):
        raise ValueError("Nonfinite correction magnitude")

    if magnitude <= maximum_norm:
        return values.copy()

    return np.asarray(
        values * maximum_norm / magnitude,
        dtype=np.float64,
    )


def _scale_feasible_joint_correction(
    delta: FloatArray,
    previous: FloatArray,
    measured: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    *,
    maximum_joint_step_rad: float,
    maximum_tracking_error_rad: float,
) -> FloatArray:
    """Preserve correction direction while respecting joint constraints.

    The caller must establish that the current command is eligible.
    Zero output indicates that no positive scaling is feasible.
    """

    if not np.all(np.isfinite(delta)):
        raise ValueError("Nonfinite joint correction")

    feasible_lower = np.maximum(
        lower,
        measured - maximum_tracking_error_rad,
    )

    feasible_upper = np.minimum(
        upper,
        measured + maximum_tracking_error_rad,
    )

    alpha = 1.0

    largest = float(np.max(np.abs(delta)))

    if largest > maximum_joint_step_rad:
        alpha = min(
            alpha,
            maximum_joint_step_rad / largest,
        )

    for index, direction in enumerate(delta):
        if direction > 0.0:
            available = (
                feasible_upper[index] - previous[index]
            )

            alpha = min(
                alpha,
                max(0.0, float(available / direction)),
            )

        elif direction < 0.0:
            available = (
                previous[index] - feasible_lower[index]
            )

            alpha = min(
                alpha,
                max(0.0, float(available / -direction)),
            )

    if alpha <= 0.0:
        return np.zeros_like(delta)

    # Move a constrained scale one representable value towards zero.
    # This avoids unnecessarily rounding towards the constraint.
    if alpha < 1.0:
        alpha = float(np.nextafter(alpha, 0.0))

    return np.asarray(
        alpha * delta,
        dtype=np.float64,
    )


@dataclass(frozen=True)
class RecoveryProposal:
    """Expert decision and diagnostic information."""

    phase: RecoveryPhase
    label: ExpertLabel
    orientation_error_rad: float | None = None
    axial_force_n: float | None = None
    lateral_force_n: float | None = None
    tracking_error_rad: float | None = None
    desired_translation_m: tuple[float, ...] | None = None
    desired_rotation_rad: tuple[float, ...] | None = None


class RecoveryInsertionExpert:
    """Stateless recovery candidate generator for deep insertion."""

    def __init__(
        self,
        *,
        profile: InsertionTaskProfile = DEEP_INSERTION_PROFILE,
        config: RecoveryExpertConfig | None = None,
    ) -> None:
        self.profile = profile
        self.config = (
            RecoveryExpertConfig()
            if config is None
            else config
        )

        if (
            self.config.alignment_tolerance_m
            > self.profile.success_lateral_tolerance_m
        ):
            raise ValueError(
                "Expert alignment tolerance exceeds task tolerance"
            )

    def query(
        self,
        state: RecoveryState,
        representation: BCRepresentationConfig,
    ) -> RecoveryProposal:
        """Return a candidate or explicit abstention without side effects."""

        config = self.config
        limits = self.profile.recovery_limits()

        def abstain(reason: str) -> RecoveryProposal:
            label = build_expert_label(
                state,
                limits=limits,
                representation=representation,
                policy_interval_ms=(
                    self.profile.timing.policy_interval_ms
                ),
                absolute_target_rad=None,
                phase=RecoveryPhase.ABSTAIN.value,
                abstention_reason=reason,
            )

            return RecoveryProposal(
                phase=RecoveryPhase.ABSTAIN,
                label=label,
            )

        if not math.isclose(
            state.success_depth_m,
            self.profile.target_depth_m,
            abs_tol=1e-12,
            rel_tol=0.0,
        ):
            return abstain("task_profile_depth_mismatch")

        kind = classify_recovery_state(state, limits)

        if kind is not RecoveryStateKind.CANDIDATE:
            return abstain(kind.value)

        try:
            axis = np.asarray(
                state.insertion_axis_world,
                dtype=np.float64,
            )

            if not math.isclose(
                float(np.linalg.norm(axis)),
                1.0,
                abs_tol=1e-6,
                rel_tol=0.0,
            ):
                return abstain("invalid_insertion_axis")

            orientation = square_peg_orientation_correction(
                state.peg_rotation_world,
                state.receptacle_rotation_world,
            )

            fixture = np.asarray(
                state.receptacle_rotation_world,
                dtype=np.float64,
            )

            if not np.allclose(
                fixture[:, 2],
                axis,
                atol=1e-6,
                rtol=0.0,
            ):
                return abstain("fixture_axis_mismatch")

            measured = np.asarray(
                state.measured_joints_rad,
                dtype=np.float64,
            )

            previous = np.asarray(
                state.previous_arm_targets_rad,
                dtype=np.float64,
            )

            lower = np.asarray(state.arm_lower_rad)
            upper = np.asarray(state.arm_upper_rad)

            if np.any(measured < lower) or np.any(measured > upper):
                return abstain("measured_joints_outside_limits")

            if np.any(previous < lower) or np.any(previous > upper):
                return abstain("previous_targets_outside_limits")

            tracking_error = float(
                np.max(np.abs(previous - measured))
            )

            if tracking_error > (
                config.maximum_tracking_error_rad
                + JOINT_COMPARISON_TOLERANCE_RAD
            ):
                return abstain("excessive_target_tracking_error")

            force = np.asarray(
                state.wrist_force_world_n,
                dtype=np.float64,
            )

            axial_component = float(np.dot(force, axis))

            axial_force = abs(axial_component)

            lateral_force = float(
                np.linalg.norm(force - axial_component * axis)
            )

            loaded_peg_contact = any(
                contact.peg_fixture_contact
                and (
                    contact.force_magnitude_n
                    >= limits.loaded_contact_threshold_n
                )
                for contact in state.contacts
            )

            force_recovery = (
                axial_force >= config.axial_recovery_force_n
                or lateral_force >= config.lateral_recovery_force_n
            )

            needs_orientation = (
                orientation.error_angle_rad
                > config.orientation_tolerance_rad
            )

            needs_alignment = (
                state.lateral_error_m
                > config.alignment_tolerance_m
            )

            sufficient_clearance = (
                state.insertion_depth_m
                <= -config.retreat_clearance_m
            )

            excessive_lateral_error = (
                state.lateral_error_m
                > config.retreat_lateral_threshold_m
            )

            excessive_orientation_error = (
                orientation.error_angle_rad
                > config.retreat_orientation_threshold_rad
            )

            translation = np.zeros(3, dtype=np.float64)
            rotation = np.zeros(3, dtype=np.float64)

            orientation_vector = np.asarray(
                orientation.error_vector_world_rad,
                dtype=np.float64,
            )

            if (
                force_recovery
                or loaded_peg_contact
                or (
                    not sufficient_clearance
                    and (
                        excessive_orientation_error
                        or excessive_lateral_error
                    )
                )
            ):
                phase = RecoveryPhase.RETREAT

                translation = (
                    config.retreat_step_m * axis
                )

            elif sufficient_clearance and needs_orientation:
                phase = RecoveryPhase.ORIENT

                rotation = _bounded_vector(
                    orientation_vector,
                    config.maximum_angular_step_rad,
                )

            elif sufficient_clearance and needs_alignment:
                phase = RecoveryPhase.ALIGN

                translation = _bounded_vector(
                    -np.asarray(
                        state.lateral_vector_m,
                        dtype=np.float64,
                    ),
                    config.lateral_step_m,
                )

                rotation = _bounded_vector(
                    orientation_vector,
                    config.maximum_angular_step_rad,
                )

            else:
                phase = RecoveryPhase.INSERT

                remaining = (
                    self.profile.target_depth_m
                    - state.insertion_depth_m
                )

                if remaining <= 0.0:
                    return abstain(
                        "target_depth_reached_without_valid_success"
                    )

                lateral_correction = _bounded_vector(
                    -np.asarray(
                        state.lateral_vector_m,
                        dtype=np.float64,
                    ),
                    config.insertion_lateral_step_m,
                )

                # Continue bounded centering during insertion.
                # This is not a contact compliance controller.
                translation = (
                    -min(config.insertion_step_m, remaining)
                    * axis
                    + lateral_correction
                )

                rotation = _bounded_vector(
                    orientation_vector,
                    config.maximum_angular_step_rad,
                )

            desired_twist = np.concatenate(
                (translation, rotation)
            )

            jacobian = np.asarray(
                state.peg_tip_jacobian,
                dtype=np.float64,
            )

            system = (
                jacobian @ jacobian.T
                + config.damping**2 * np.eye(6)
            )

            delta = jacobian.T @ np.linalg.solve(
                system,
                desired_twist,
            )

            if not np.all(np.isfinite(delta)):
                return abstain("nonfinite_joint_correction")

            if float(np.linalg.norm(delta)) <= 1e-12:
                return abstain("no_effective_joint_correction")

            delta = _scale_feasible_joint_correction(
                delta,
                previous,
                measured,
                lower,
                upper,
                maximum_joint_step_rad=config.maximum_joint_step_rad,
                maximum_tracking_error_rad=config.maximum_tracking_error_rad,
            )

            if float(np.linalg.norm(delta)) <= 1e-12:
                return abstain("no_feasible_joint_correction")

            predicted_twist = jacobian @ delta

            if phase is RecoveryPhase.RETREAT:
                if float(np.dot(predicted_twist[:3], axis)) <= 0.0:
                    return abstain("retreat_direction_not_supported")

            if phase is RecoveryPhase.INSERT:
                if float(np.dot(predicted_twist[:3], axis)) >= 0.0:
                    return abstain("insertion_direction_not_supported")

            if phase is RecoveryPhase.ORIENT:
                if float(
                    np.dot(predicted_twist[3:], rotation)
                ) <= 0.0:
                    return abstain("orientation_direction_not_supported")

            if phase is RecoveryPhase.ALIGN:
                if float(
                    np.dot(predicted_twist[:3], translation)
                ) <= 0.0:
                    return abstain("alignment_direction_not_supported")

            target = previous + delta

            if np.any(target < lower) or np.any(target > upper):
                return abstain("proposed_target_outside_limits")

            if (
                np.max(np.abs(target - previous))
                > (
                    config.maximum_joint_step_rad
                    + JOINT_COMPARISON_TOLERANCE_RAD
                )
            ):
                return abstain("proposed_joint_increment_excessive")

            if (
                np.max(np.abs(target - measured))
                > (
                    config.maximum_tracking_error_rad
                    + JOINT_COMPARISON_TOLERANCE_RAD
                )
            ):
                return abstain("proposed_tracking_error_excessive")

            label = build_expert_label(
                state,
                limits=limits,
                representation=representation,
                policy_interval_ms=(
                    self.profile.timing.policy_interval_ms
                ),
                absolute_target_rad=target,
                phase=phase.value,
            )

            return RecoveryProposal(
                phase=(
                    phase
                    if label.has_candidate
                    else RecoveryPhase.ABSTAIN
                ),
                label=label,
                orientation_error_rad=(
                    orientation.error_angle_rad
                ),
                axial_force_n=axial_force,
                lateral_force_n=lateral_force,
                tracking_error_rad=tracking_error,
                desired_translation_m=tuple(
                    float(value) for value in translation
                ),
                desired_rotation_rad=tuple(
                    float(value) for value in rotation
                ),
            )

        except (
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            return abstain(
                f"recovery_computation_failed: {exc}"
            )
