"""Explicit historical and deep-insertion task profiles.

The historical 10 mm task remains unchanged. New deep-insertion
experiments must explicitly select the 45 mm profile.

Experimental monitoring thresholds are not hardware safety limits.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import StrEnum

from robustlearn.bc_control_runtime import BCControlTiming
from robustlearn.config import (
    PandaInsertionRandomizationConfig,
    PandaInsertionTaskConfig,
)
from robustlearn.dagger_recovery_state import RecoveryLimits


class InsertionTaskVersion(StrEnum):
    """Stable identifiers for distinct insertion objectives."""

    V1_SHALLOW_10MM = "panda_insertion_v1_10mm"
    V2_DEEP_45MM = "panda_insertion_v2_45mm"


@dataclass(frozen=True)
class InsertionTaskProfile:
    """Versioned task objective and experimental execution settings."""

    version: InsertionTaskVersion
    target_depth_m: float
    maximum_depth_m: float
    timing: BCControlTiming

    success_lateral_tolerance_m: float = 0.001
    failure_lateral_error_m: float = 0.0022
    maximum_wrist_force_n: float = 50.0
    loaded_contact_threshold_n: float = 0.01

    def __post_init__(self) -> None:
        if not isinstance(self.version, InsertionTaskVersion):
            raise ValueError("Invalid insertion task version")

        values = {
            "target_depth_m": self.target_depth_m,
            "maximum_depth_m": self.maximum_depth_m,
            "success_lateral_tolerance_m": self.success_lateral_tolerance_m,
            "failure_lateral_error_m": self.failure_lateral_error_m,
            "maximum_wrist_force_n": self.maximum_wrist_force_n,
            "loaded_contact_threshold_n": self.loaded_contact_threshold_n,
        }

        for name, value in values.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        if self.maximum_depth_m <= self.target_depth_m:
            raise ValueError("Maximum depth must exceed target depth")

        if self.failure_lateral_error_m <= self.success_lateral_tolerance_m:
            raise ValueError("Failure tolerance must exceed success tolerance")

        if self.maximum_depth_m >= 0.060:
            raise ValueError("Experimental depth cutoff must remain below 60 mm")

        expected_depth = {
            InsertionTaskVersion.V1_SHALLOW_10MM: 0.010,
            InsertionTaskVersion.V2_DEEP_45MM: 0.045,
        }[self.version]

        if not math.isclose(
            self.target_depth_m,
            expected_depth,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Target depth disagrees with task version")

        self.timing.verify_physics_timestep(0.002)

    def task_config(
        self,
        *,
        randomization: PandaInsertionRandomizationConfig | None = None,
    ) -> PandaInsertionTaskConfig:
        """Build a physics-step monitored environment configuration."""

        return PandaInsertionTaskConfig(
            frame_skip=1,
            max_episode_steps=self.timing.maximum_physics_steps,
            success_lateral_tolerance_m=self.success_lateral_tolerance_m,
            success_insertion_depth_m=self.target_depth_m,
            failure_lateral_error_m=self.failure_lateral_error_m,
            randomization=(
                PandaInsertionRandomizationConfig()
                if randomization is None
                else randomization
            ),
        )

    def recovery_limits(self) -> RecoveryLimits:
        """Build explicitly matched experimental recovery thresholds."""

        return RecoveryLimits(
            maximum_depth_m=self.maximum_depth_m,
            maximum_wrist_force_n=self.maximum_wrist_force_n,
            loaded_contact_threshold_n=self.loaded_contact_threshold_n,
        )

    def to_dict(self) -> dict[str, object]:
        """Return deterministic task and runtime provenance."""

        return {
            "schema_version": 1,
            "task_version": self.version.value,
            "target_depth_m": self.target_depth_m,
            "maximum_depth_m": self.maximum_depth_m,
            "success_lateral_tolerance_m": self.success_lateral_tolerance_m,
            "failure_lateral_error_m": self.failure_lateral_error_m,
            "maximum_wrist_force_n": self.maximum_wrist_force_n,
            "loaded_contact_threshold_n": self.loaded_contact_threshold_n,
            "timing": {
                "name": self.timing.name,
                "physics_interval_ms": self.timing.physics_interval_ms,
                "policy_interval_ms": self.timing.policy_interval_ms,
                "interpolation_ms": self.timing.interpolation_ms,
                "horizon_ms": self.timing.horizon_ms,
            },
            "monitoring_limits_status": "provisional_simulation_only",
        }

    @property
    def sha256(self) -> str:
        """Fingerprint the complete task-profile configuration."""

        payload = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SHALLOW_INSERTION_PROFILE = InsertionTaskProfile(
    version=InsertionTaskVersion.V1_SHALLOW_10MM,
    target_depth_m=0.010,
    maximum_depth_m=0.015,
    timing=BCControlTiming(
        name="T5_interpolated_160ms",
        physics_interval_ms=2,
        policy_interval_ms=160,
        interpolation_ms=100,
        horizon_ms=8160,
    ),
)


DEEP_INSERTION_PROFILE = InsertionTaskProfile(
    version=InsertionTaskVersion.V2_DEEP_45MM,
    target_depth_m=0.045,
    maximum_depth_m=0.050,
    timing=BCControlTiming(
        name="V2_development_interpolated_160ms",
        physics_interval_ms=2,
        policy_interval_ms=160,
        interpolation_ms=100,
        horizon_ms=24000,
    ),
)


PRIMARY_INSERTION_PROFILE = DEEP_INSERTION_PROFILE


def get_task_profile(version: InsertionTaskVersion) -> InsertionTaskProfile:
    """Resolve an explicitly selected task version."""

    if version is InsertionTaskVersion.V1_SHALLOW_10MM:
        return SHALLOW_INSERTION_PROFILE

    if version is InsertionTaskVersion.V2_DEEP_45MM:
        return DEEP_INSERTION_PROFILE

    raise ValueError(f"Unknown insertion task version: {version!r}")
