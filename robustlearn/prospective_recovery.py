"""Measurement and accounting for prospective V2 recovery experiments.

This module does not own simulation execution, change production
screening, or accept training labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from robustlearn.v2_execution import (
    ExecutionBoundary,
    ExecutionResult,
)
from robustlearn.v2_termination import (
    DEFAULT_TERMINATION_CONFIG,
    StopReason,
    sample_from_telemetry,
)

CONFIG = DEFAULT_TERMINATION_CONFIG


class HandoffRegime(StrEnum):
    """Frozen prospective physical handoff categories."""

    UNLOADED_APPROACH = "unloaded_approach"
    LOADED_SHALLOW = "loaded_shallow"
    LOADED_INTERMEDIATE = "loaded_intermediate"
    LOADED_DEEP = "loaded_deep"
    LOADED_VERY_DEEP = "loaded_very_deep"


@dataclass(frozen=True)
class PhysicalMeasurement:
    """Detached measurements at one captured physics boundary."""

    physics_step: int
    depth_m: float
    lateral_error_m: float
    orientation_error_rad: float
    linear_speed_m_s: float
    angular_speed_rad_s: float
    tracking_error_rad: float
    wrist_force_n: float
    peg_normal_load_n: float
    unintended_normal_load_n: float
    loaded_peg_contact: bool
    unintended_loaded_contact: bool

    def __post_init__(self) -> None:
        if (
            type(self.physics_step) is not int
            or self.physics_step < 0
            or self.physics_step > CONFIG.maximum_episode_steps
        ):
            raise ValueError("Invalid physics step")

        if not math.isfinite(self.depth_m):
            raise ValueError("Nonfinite insertion depth")

        nonnegative = (
            self.lateral_error_m,
            self.orientation_error_rad,
            self.linear_speed_m_s,
            self.angular_speed_rad_s,
            self.tracking_error_rad,
            self.wrist_force_n,
            self.peg_normal_load_n,
            self.unintended_normal_load_n,
        )

        if any(not math.isfinite(value) or value < 0.0 for value in nonnegative):
            raise ValueError("Invalid physical measurement")

    @property
    def remaining_episode_steps(self) -> int:
        return CONFIG.maximum_episode_steps - self.physics_step


def measure_boundary(
    boundary: ExecutionBoundary,
) -> PhysicalMeasurement:
    """Extract current geometry and original transition loads."""

    telemetry = boundary.telemetry

    if not (
        telemetry.physics_step
        == boundary.observation.physics_step
        == boundary.decision.physics_step
    ):
        raise ValueError("Boundary step identities disagree")

    sample = sample_from_telemetry(telemetry)

    current = telemetry.current

    previous = np.asarray(
        current.previous_arm_targets_rad,
        dtype=np.float64,
    )

    measured = np.asarray(
        current.joint_positions_rad,
        dtype=np.float64,
    )

    if previous.shape != (7,) or measured.shape != (7,):
        raise ValueError("Invalid tracking-error dimensions")

    if not (np.all(np.isfinite(previous)) and np.all(np.isfinite(measured))):
        raise ValueError("Invalid tracking-error values")

    peg_normal = 0.0
    unintended_normal = 0.0
    loaded_peg = False

    for contact in telemetry.transition.contacts:
        normal = float(contact.normal_force_n)
        magnitude = float(contact.force_magnitude_n)

        if (
            not math.isfinite(normal)
            or not math.isfinite(magnitude)
            or normal < 0.0
            or magnitude < 0.0
        ):
            raise ValueError("Invalid sampled contact load")

        if contact.peg_fixture_contact:
            peg_normal += normal

            if magnitude >= CONFIG.loaded_contact_threshold_n:
                loaded_peg = True
        else:
            unintended_normal += normal

    return PhysicalMeasurement(
        physics_step=telemetry.physics_step,
        depth_m=float(sample.depth_m),
        lateral_error_m=float(sample.lateral_error_m),
        orientation_error_rad=float(sample.orientation_error_rad),
        linear_speed_m_s=float(sample.linear_speed_m_s),
        angular_speed_rad_s=float(sample.angular_speed_rad_s),
        tracking_error_rad=float(np.max(np.abs(previous - measured))),
        wrist_force_n=float(sample.wrist_force_n),
        peg_normal_load_n=peg_normal,
        unintended_normal_load_n=unintended_normal,
        loaded_peg_contact=loaded_peg,
        unintended_loaded_contact=(sample.unintended_loaded_contact),
    )


def matches_handoff_regime(
    measurement: PhysicalMeasurement,
    regime: HandoffRegime,
    *,
    policy_queryable: bool,
) -> bool:
    """Select by physical criteria, never screening or future outcome."""

    if not isinstance(regime, HandoffRegime):
        raise ValueError("Unknown handoff regime")

    if not policy_queryable:
        return False

    if measurement.unintended_loaded_contact:
        return False

    depth = measurement.depth_m

    if regime is HandoffRegime.UNLOADED_APPROACH:
        return not measurement.loaded_peg_contact and -0.008 <= depth < 0.0

    if not measurement.loaded_peg_contact:
        return False

    if regime is HandoffRegime.LOADED_SHALLOW:
        return 0.0 <= depth < 0.005

    if regime is HandoffRegime.LOADED_INTERMEDIATE:
        return 0.005 <= depth <= 0.015

    if regime is HandoffRegime.LOADED_DEEP:
        return 0.015 < depth < 0.030

    return 0.030 <= depth < 0.045


@dataclass
class LoadPeaks:
    """Peak sampled measurements over a specified episode phase."""

    samples: int = 0
    peak_wrist_force_n: float | None = None
    peak_peg_normal_load_n: float | None = None
    peak_unintended_normal_load_n: float | None = None
    maximum_depth_m: float | None = None
    minimum_depth_m: float | None = None
    peak_tracking_error_rad: float | None = None
    peak_linear_speed_m_s: float | None = None
    peak_angular_speed_rad_s: float | None = None
    loaded_peg_samples: int = 0
    unintended_loaded_samples: int = 0

    @staticmethod
    def _maximum(
        previous: float | None,
        value: float,
    ) -> float:
        return value if previous is None else max(previous, value)

    def update(self, measurement: PhysicalMeasurement) -> None:
        self.samples += 1

        self.peak_wrist_force_n = self._maximum(
            self.peak_wrist_force_n,
            measurement.wrist_force_n,
        )

        self.peak_peg_normal_load_n = self._maximum(
            self.peak_peg_normal_load_n,
            measurement.peg_normal_load_n,
        )

        self.peak_unintended_normal_load_n = self._maximum(
            self.peak_unintended_normal_load_n,
            measurement.unintended_normal_load_n,
        )

        self.maximum_depth_m = self._maximum(
            self.maximum_depth_m,
            measurement.depth_m,
        )

        self.minimum_depth_m = (
            measurement.depth_m
            if self.minimum_depth_m is None
            else min(
                self.minimum_depth_m,
                measurement.depth_m,
            )
        )

        self.peak_tracking_error_rad = self._maximum(
            self.peak_tracking_error_rad,
            measurement.tracking_error_rad,
        )

        self.peak_linear_speed_m_s = self._maximum(
            self.peak_linear_speed_m_s,
            measurement.linear_speed_m_s,
        )

        self.peak_angular_speed_rad_s = self._maximum(
            self.peak_angular_speed_rad_s,
            measurement.angular_speed_rad_s,
        )

        self.loaded_peg_samples += int(measurement.loaded_peg_contact)

        self.unintended_loaded_samples += int(measurement.unintended_loaded_contact)


@dataclass(frozen=True)
class LoadAmplification:
    absolute_increase_n: float
    ratio: float | None


def load_amplification(
    handoff_load_n: float,
    recovery_peak_n: float | None,
) -> LoadAmplification | None:
    """Calculate amplification using the frozen minimum denominator."""

    if not math.isfinite(handoff_load_n) or handoff_load_n < 0.0:
        raise ValueError("Invalid handoff load")

    if recovery_peak_n is None:
        return None

    if not math.isfinite(recovery_peak_n) or recovery_peak_n < handoff_load_n:
        raise ValueError("Recovery peak must include the handoff")

    return LoadAmplification(
        absolute_increase_n=(recovery_peak_n - handoff_load_n),
        ratio=(recovery_peak_n / handoff_load_n if handoff_load_n >= 0.01 else None),
    )


def safe_rate(
    numerator: int,
    denominator: int,
) -> float | None:
    """Return null for unavailable rates, never a synthetic zero."""

    if (
        type(numerator) is not int
        or type(denominator) is not int
        or numerator < 0
        or denominator < 0
        or numerator > denominator
    ):
        raise ValueError("Invalid rate counts")

    if denominator == 0:
        return None

    return numerator / denominator


@dataclass
class ExecutionAccounting:
    """Retain execution totals, errors and integrity violations."""

    initial_step: int = 0
    results: int = 0
    planned_steps: int = 0
    attempted_steps: int = 0
    observed_completed_steps: int = 0
    captured_steps: int = 0
    uncaptured_physics_steps: int = 0
    uncaptured_attempts: int = 0
    accounting_uncertain_attempts: int = 0
    errors: list[str] = field(default_factory=list)
    integrity_violations: list[str] = field(default_factory=list)

    @property
    def expected_next_step(self) -> int:
        return self.initial_step + self.captured_steps

    @property
    def integrity_passed(self) -> bool:
        return (
            not self.errors
            and not self.integrity_violations
            and self.uncaptured_physics_steps == 0
            and self.uncaptured_attempts == 0
            and self.accounting_uncertain_attempts == 0
            and (self.attempted_steps == self.observed_completed_steps == self.captured_steps)
        )

    def record(
        self,
        result: ExecutionResult,
        peaks: LoadPeaks,
    ) -> None:
        expected_start = self.expected_next_step

        self.results += 1
        self.planned_steps += result.planned_steps
        self.attempted_steps += result.attempted_steps
        self.observed_completed_steps += result.observed_completed_physics_steps
        self.captured_steps += result.captured_steps
        self.uncaptured_physics_steps += result.uncaptured_physics_steps
        self.uncaptured_attempts += result.uncaptured_attempts
        self.accounting_uncertain_attempts += result.accounting_uncertain_attempts

        if result.error is not None:
            self.errors.append(result.error)

        if result.start_step != expected_start:
            self.integrity_violations.append("noncontiguous_execution_start")

        if not result.physics_accounting_complete:
            self.integrity_violations.append("incomplete_physics_accounting")

        if result.error is None and result.captured_steps == 0:
            self.integrity_violations.append("empty_error_free_execution")

        if result.attempted_steps > result.planned_steps:
            self.integrity_violations.append("attempted_steps_exceed_plan")

        for offset, transition in enumerate(
            result.transitions,
            start=1,
        ):
            boundary = transition.boundary

            expected_step = result.start_step + offset

            if boundary.telemetry.physics_step != expected_step:
                self.integrity_violations.append("noncontiguous_transition")

            if transition.command != (boundary.telemetry.transition.actuator_controls):
                self.integrity_violations.append("applied_command_mismatch")

            try:
                measurement = measure_boundary(boundary)

            except (ValueError, RuntimeError) as error:
                self.integrity_violations.append(f"invalid_measurement:{error}")
            else:
                peaks.update(measurement)

        if result.error is None and (
            result.decision.physics_step != result.start_step + result.captured_steps
        ):
            self.integrity_violations.append("final_decision_step_mismatch")


def is_strict_success(
    boundary: ExecutionBoundary,
) -> bool:
    """Independently verify the frozen V2 success requirements."""

    decision = boundary.decision

    if (
        decision.reason is not StopReason.SUCCESS
        or not decision.terminated
        or decision.truncated
        or not decision.qualified_arrival
        or not decision.velocity_qualified
        or decision.dwell_elapsed_steps < CONFIG.dwell_steps
    ):
        return False

    try:
        measurement = measure_boundary(boundary)
    except (ValueError, RuntimeError):
        return False

    return (
        CONFIG.target_depth_m <= measurement.depth_m < CONFIG.maximum_depth_m
        and (measurement.lateral_error_m <= CONFIG.success_lateral_tolerance_m)
        and (measurement.orientation_error_rad <= CONFIG.orientation_tolerance_rad)
        and (measurement.linear_speed_m_s <= CONFIG.maximum_linear_speed_m_s)
        and (measurement.angular_speed_rad_s <= CONFIG.maximum_angular_speed_rad_s)
        and measurement.wrist_force_n < CONFIG.maximum_wrist_force_n
        and not measurement.unintended_loaded_contact
    )
