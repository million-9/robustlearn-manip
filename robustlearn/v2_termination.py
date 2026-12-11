"""Versioned V2 insertion termination and sampled settling semantics.

This monitor does not advance physics, issue commands, or certify
hardware safety. Runtime enforcement must consume every physics boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np

from robustlearn.dagger_recovery_expert import (
    square_peg_orientation_correction,
)
from robustlearn.task_profiles import DEEP_INSERTION_PROFILE
from robustlearn.v2_observation import (
    build_observation,
    observation_contract_sha256,
)
from robustlearn.v2_telemetry import (
    PHYSICS_TIMESTEP_S,
    TIME_TOLERANCE_S,
    V2Telemetry,
    telemetry_contract_sha256,
)

TERMINATION_VERSION = "v2_orientation_settled_termination_1"


class EpisodePhase(StrEnum):
    APPROACH = "approach"
    SETTLING = "settling"
    DWELL = "dwell"
    FINISHED = "finished"


class StopReason(StrEnum):
    INVALID_STATE = "invalid_state"
    EXCESSIVE_DEPTH = "excessive_depth"
    FORCE_LIMIT = "force_limit"
    UNINTENDED_CONTACT = "unintended_loaded_contact"
    LATERAL_FAILURE = "lateral_failure"
    ORIENTATION_FAILURE = "orientation_unqualified_arrival"
    ARRIVAL_LOST = "qualified_arrival_lost"
    SUCCESS = "success"
    EPISODE_HORIZON = "episode_horizon"
    HOLD_BUDGET = "terminal_hold_budget"


@dataclass(frozen=True)
class TerminationConfig:
    """Initial V2 simulation termination configuration."""

    target_depth_m: float = DEEP_INSERTION_PROFILE.target_depth_m

    maximum_depth_m: float = DEEP_INSERTION_PROFILE.maximum_depth_m

    success_lateral_tolerance_m: float = (
        DEEP_INSERTION_PROFILE.success_lateral_tolerance_m
    )

    failure_lateral_error_m: float = (
        DEEP_INSERTION_PROFILE.failure_lateral_error_m
    )

    orientation_tolerance_rad: float = math.radians(0.5)

    maximum_linear_speed_m_s: float = 0.0005

    maximum_angular_speed_rad_s: float = math.radians(0.5)

    maximum_wrist_force_n: float = (
        DEEP_INSERTION_PROFILE.maximum_wrist_force_n
    )

    loaded_contact_threshold_n: float = (
        DEEP_INSERTION_PROFILE.loaded_contact_threshold_n
    )

    dwell_steps: int = 80

    maximum_hold_steps: int = 500

    maximum_episode_steps: int = (
        DEEP_INSERTION_PROFILE.timing.maximum_physics_steps
    )

    def __post_init__(self) -> None:
        physical = (
            self.target_depth_m,
            self.maximum_depth_m,
            self.success_lateral_tolerance_m,
            self.failure_lateral_error_m,
            self.orientation_tolerance_rad,
            self.maximum_linear_speed_m_s,
            self.maximum_angular_speed_rad_s,
            self.maximum_wrist_force_n,
            self.loaded_contact_threshold_n,
        )

        if not all(
            math.isfinite(value) and value > 0.0
            for value in physical
        ):
            raise ValueError("Invalid physical termination threshold")

        if self.target_depth_m != DEEP_INSERTION_PROFILE.target_depth_m:
            raise ValueError("V2 target depth mismatch")

        if not self.target_depth_m < self.maximum_depth_m < 0.060:
            raise ValueError("Invalid maximum depth")

        if (
            self.failure_lateral_error_m
            <= self.success_lateral_tolerance_m
        ):
            raise ValueError("Invalid lateral tolerances")

        if self.orientation_tolerance_rad > math.pi:
            raise ValueError("Invalid orientation tolerance")

        for value in (
            self.dwell_steps,
            self.maximum_hold_steps,
            self.maximum_episode_steps,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("Invalid termination step budget")

        if not (
            self.dwell_steps
            <= self.maximum_hold_steps
            <= self.maximum_episode_steps
        ):
            raise ValueError("Inconsistent termination budgets")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "termination_version": TERMINATION_VERSION,
            "base_task_profile_sha256": DEEP_INSERTION_PROFILE.sha256,
            "telemetry_contract_sha256": telemetry_contract_sha256(),
            "observation_contract_sha256": observation_contract_sha256(),
            "physics_timestep_s": PHYSICS_TIMESTEP_S,
            "thresholds": asdict(self),
            "terminal_hold": "preserve_last_applied_full_command",
            "qualification_loss": "terminate_failure",
            "velocity_threshold_loss": "reset_dwell",
            "dwell_counting": "elapsed_physics_intervals",
            "success_precedes_timeout": True,
            "stop_precedence": [
                reason.value for reason in StopReason
            ],
            "monitoring_scope": "sampled_simulation_boundaries",
            "hardware_safety_validated": False,
        }

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()


DEFAULT_TERMINATION_CONFIG = TerminationConfig()


@dataclass(frozen=True)
class TerminationSample:
    """Physical quantities required for termination decisions.

    Runtime samples must originate from the validated telemetry adapter.
    Detached samples also support deterministic state-machine testing.
    """

    physics_step: int
    time_s: float
    depth_m: float
    lateral_error_m: float
    orientation_error_rad: float
    linear_speed_m_s: float
    angular_speed_rad_s: float
    wrist_force_n: float
    unintended_loaded_contact: bool


@dataclass(frozen=True)
class TerminationDecision:
    """Immutable episode decision at one physics boundary."""

    physics_step: int
    phase: EpisodePhase
    terminated: bool
    truncated: bool
    reason: StopReason | None
    qualified_arrival: bool
    velocity_qualified: bool
    arrival_step: int | None
    dwell_elapsed_steps: int
    hold_elapsed_steps: int

    @property
    def finished(self) -> bool:
        return self.terminated or self.truncated

    @property
    def success(self) -> bool:
        return self.reason is StopReason.SUCCESS

    @property
    def hold_required(self) -> bool:
        return self.phase in (
            EpisodePhase.SETTLING,
            EpisodePhase.DWELL,
        )


def sample_from_telemetry(
    telemetry: V2Telemetry,
    config: TerminationConfig = DEFAULT_TERMINATION_CONFIG,
) -> TerminationSample:
    """Construct monitor inputs from current geometry and sampled loads."""

    # Reuse the established observation and telemetry validation.
    build_observation(telemetry)

    current = telemetry.current
    transition = telemetry.transition

    peg = np.asarray(
        current.peg_tip_position_m,
        dtype=np.float64,
    )

    center = np.asarray(
        current.receptacle_position_m,
        dtype=np.float64,
    )

    axis = np.asarray(
        current.insertion_axis_world,
        dtype=np.float64,
    )

    if (
        axis.shape != (3,)
        or not np.all(np.isfinite(axis))
        or not math.isclose(
            float(np.linalg.norm(axis)),
            1.0,
            abs_tol=1e-8,
            rel_tol=0.0,
        )
    ):
        raise ValueError("Invalid insertion axis")

    fixture_rotation = np.asarray(
        current.receptacle_rotation_world,
        dtype=np.float64,
    )

    if not np.allclose(
        fixture_rotation[:, 2],
        axis,
        atol=1e-8,
        rtol=0.0,
    ):
        raise ValueError("Fixture orientation and insertion axis disagree")

    relative = peg - center

    axial = float(np.dot(relative, axis))

    depth = -axial

    lateral = float(
        np.linalg.norm(relative - axial * axis)
    )

    if not math.isclose(
        depth,
        current.insertion_depth_m,
        abs_tol=1e-10,
        rel_tol=0.0,
    ):
        raise ValueError("Insertion depth disagrees with geometry")

    if not math.isclose(
        lateral,
        current.lateral_error_m,
        abs_tol=1e-10,
        rel_tol=0.0,
    ):
        raise ValueError("Lateral error disagrees with geometry")

    orientation = square_peg_orientation_correction(
        current.peg_rotation_world,
        current.receptacle_rotation_world,
    )

    def vector_norm(
        values: tuple[float, ...],
        name: str,
    ) -> float:
        array = np.asarray(values, dtype=np.float64)

        if (
            array.shape != (3,)
            or not np.all(np.isfinite(array))
        ):
            raise ValueError(f"Invalid {name}")

        norm = float(np.linalg.norm(array))

        if not math.isfinite(norm):
            raise ValueError(f"Nonfinite {name} norm")

        return norm

    unintended_contact = False

    for contact in transition.contacts:
        if not math.isfinite(contact.distance_m):
            raise ValueError("Invalid contact distance")

        forces = (
            contact.normal_force_n,
            contact.tangential_force_n,
            contact.force_magnitude_n,
        )

        if not all(
            math.isfinite(value) and value >= 0.0
            for value in forces
        ):
            raise ValueError("Invalid contact force")

        if type(contact.peg_fixture_contact) is not bool:
            raise ValueError("Invalid contact classification")

        expected_magnitude = math.hypot(
            contact.normal_force_n,
            contact.tangential_force_n,
        )

        if not math.isclose(
            contact.force_magnitude_n,
            expected_magnitude,
            abs_tol=1e-9,
            rel_tol=1e-9,
        ):
            raise ValueError("Inconsistent contact force magnitude")

        if (
            not contact.peg_fixture_contact
            and contact.force_magnitude_n
            >= config.loaded_contact_threshold_n
        ):
            unintended_contact = True

    return TerminationSample(
        physics_step=telemetry.physics_step,
        time_s=current.time_s,
        depth_m=depth,
        lateral_error_m=lateral,
        orientation_error_rad=orientation.error_angle_rad,
        linear_speed_m_s=vector_norm(
            current.peg_tip_linear_velocity_world_m_s,
            "peg linear velocity",
        ),
        angular_speed_rad_s=vector_norm(
            current.peg_tip_angular_velocity_world_rad_s,
            "peg angular velocity",
        ),
        wrist_force_n=vector_norm(
            transition.wrist_force_world_n,
            "wrist force",
        ),
        unintended_loaded_contact=unintended_contact,
    )


class V2TerminationMonitor:
    """Sequential, latched episode termination state machine."""

    def __init__(
        self,
        config: TerminationConfig = DEFAULT_TERMINATION_CONFIG,
    ) -> None:
        self.config = config

        self._last: TerminationDecision | None = None

        self._arrival_step: int | None = None

        self._dwell_start_step: int | None = None

    @property
    def latest(self) -> TerminationDecision:
        if self._last is None:
            raise RuntimeError("Termination monitor requires reset sample")

        return self._last

    def _record(
        self,
        step: int,
        phase: EpisodePhase,
        *,
        reason: StopReason | None = None,
        qualified: bool = False,
        velocity_qualified: bool = False,
    ) -> TerminationDecision:
        truncated = reason in (
            StopReason.EPISODE_HORIZON,
            StopReason.HOLD_BUDGET,
        )

        terminated = reason is not None and not truncated

        dwell_steps = (
            0
            if self._dwell_start_step is None
            else max(0, step - self._dwell_start_step)
        )

        hold_steps = (
            0
            if self._arrival_step is None
            else max(0, step - self._arrival_step)
        )

        result = TerminationDecision(
            physics_step=step,
            phase=phase,
            terminated=terminated,
            truncated=truncated,
            reason=reason,
            qualified_arrival=qualified,
            velocity_qualified=velocity_qualified,
            arrival_step=self._arrival_step,
            dwell_elapsed_steps=dwell_steps,
            hold_elapsed_steps=hold_steps,
        )

        self._last = result

        return result

    def invalidate(self) -> TerminationDecision:
        """Latch a fail-closed invalid-state result without stepping."""

        if self._last is not None and self._last.finished:
            return self._last

        step = (
            0 if self._last is None
            else self._last.physics_step
        )

        self._dwell_start_step = None

        return self._record(
            step,
            EpisodePhase.FINISHED,
            reason=StopReason.INVALID_STATE,
        )

    def reset(
        self,
        sample: TerminationSample,
    ) -> TerminationDecision:
        self._last = None
        self._arrival_step = None
        self._dwell_start_step = None

        return self.update(sample)

    def update_telemetry(
        self,
        telemetry: V2Telemetry,
    ) -> TerminationDecision:
        """Fail closed on invalid telemetry rather than accept a label."""

        if self._last is not None and self._last.finished:
            raise RuntimeError("Episode already finished")

        try:
            sample = sample_from_telemetry(
                telemetry,
                self.config,
            )
        except (
            TypeError,
            ValueError,
            RuntimeError,
            OverflowError,
            np.linalg.LinAlgError,
        ):
            return self.invalidate()

        return self.update(sample)

    def _valid_sample(
        self,
        sample: TerminationSample,
    ) -> bool:
        expected_step = (
            0
            if self._last is None
            else self._last.physics_step + 1
        )

        if (
            type(sample.physics_step) is not int
            or sample.physics_step != expected_step
        ):
            return False

        if (
            sample.physics_step < 0
            or sample.physics_step > self.config.maximum_episode_steps
        ):
            return False

        if not math.isclose(
            sample.time_s,
            sample.physics_step * PHYSICS_TIMESTEP_S,
            abs_tol=TIME_TOLERANCE_S,
            rel_tol=0.0,
        ):
            return False

        if not math.isfinite(sample.depth_m):
            return False

        nonnegative = (
            sample.time_s,
            sample.lateral_error_m,
            sample.orientation_error_rad,
            sample.linear_speed_m_s,
            sample.angular_speed_rad_s,
            sample.wrist_force_n,
        )

        if not all(
            math.isfinite(value) and value >= 0.0
            for value in nonnegative
        ):
            return False

        if sample.orientation_error_rad > math.pi:
            return False

        return type(sample.unintended_loaded_contact) is bool

    def update(
        self,
        sample: TerminationSample,
    ) -> TerminationDecision:
        """Consume exactly one consecutive physics boundary."""

        if self._last is not None and self._last.finished:
            raise RuntimeError("Episode already finished")

        if not self._valid_sample(sample):
            return self.invalidate()

        config = self.config
        step = sample.physics_step

        violation: StopReason | None = None

        if sample.depth_m >= config.maximum_depth_m:
            violation = StopReason.EXCESSIVE_DEPTH

        elif sample.wrist_force_n >= config.maximum_wrist_force_n:
            violation = StopReason.FORCE_LIMIT

        elif sample.unintended_loaded_contact:
            violation = StopReason.UNINTENDED_CONTACT

        elif (
            sample.depth_m > 0.0
            and sample.lateral_error_m
            >= config.failure_lateral_error_m
        ):
            violation = StopReason.LATERAL_FAILURE

        if violation is not None:
            self._dwell_start_step = None

            return self._record(
                step,
                EpisodePhase.FINISHED,
                reason=violation,
            )

        geometric = (
            sample.depth_m >= config.target_depth_m
            and sample.lateral_error_m
            <= config.success_lateral_tolerance_m
        )

        qualified = (
            geometric
            and sample.orientation_error_rad
            <= config.orientation_tolerance_rad
        )

        velocity_qualified = (
            sample.linear_speed_m_s
            <= config.maximum_linear_speed_m_s
            and sample.angular_speed_rad_s
            <= config.maximum_angular_speed_rad_s
        )

        if geometric and not qualified:
            self._dwell_start_step = None

            return self._record(
                step,
                EpisodePhase.FINISHED,
                reason=StopReason.ORIENTATION_FAILURE,
            )

        if self._arrival_step is not None and not qualified:
            self._dwell_start_step = None

            return self._record(
                step,
                EpisodePhase.FINISHED,
                reason=StopReason.ARRIVAL_LOST,
            )

        phase = EpisodePhase.APPROACH

        if qualified:
            if self._arrival_step is None:
                self._arrival_step = step

            if velocity_qualified:
                phase = EpisodePhase.DWELL

                if self._dwell_start_step is None:
                    self._dwell_start_step = step

                if (
                    step - self._dwell_start_step
                    >= config.dwell_steps
                ):
                    return self._record(
                        step,
                        EpisodePhase.FINISHED,
                        reason=StopReason.SUCCESS,
                        qualified=True,
                        velocity_qualified=True,
                    )

            else:
                self._dwell_start_step = None
                phase = EpisodePhase.SETTLING

        else:
            self._dwell_start_step = None

        if step >= config.maximum_episode_steps:
            return self._record(
                step,
                EpisodePhase.FINISHED,
                reason=StopReason.EPISODE_HORIZON,
                qualified=qualified,
                velocity_qualified=velocity_qualified,
            )

        if (
            self._arrival_step is not None
            and step - self._arrival_step
            >= config.maximum_hold_steps
        ):
            return self._record(
                step,
                EpisodePhase.FINISHED,
                reason=StopReason.HOLD_BUDGET,
                qualified=qualified,
                velocity_qualified=velocity_qualified,
            )

        return self._record(
            step,
            phase,
            qualified=qualified,
            velocity_qualified=velocity_qualified,
        )
