"""Immutable actuator configuration for V2 execution and expert queries."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

ACTUATOR_CONTEXT_VERSION = "v2_actuator_context_1"

Vector = tuple[float, ...]


def actuator_context_contract() -> dict[str, object]:
    """Describe the actuator-context schema."""

    return {
        "schema_version": 1,
        "actuator_context_version": ACTUATOR_CONTEXT_VERSION,
        "full_actuator_dimension": 8,
        "arm_actuator_dimension": 7,
        "arm_mapping": "ordered_panda_arm_actuator_ids",
        "bounds": "inclusive_full_actuator_command_limits",
        "arm_bounds": "derived_using_ordered_arm_mapping",
        "configuration_fingerprint": "canonical_json_sha256",
        "implicit_clipping": False,
    }


def _digest(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def actuator_context_contract_sha256() -> str:
    return _digest(actuator_context_contract())


def _vector(
    values: ArrayLike,
    dimension: int,
    name: str,
) -> Vector:
    raw = np.asarray(values)

    if raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"Invalid numeric type for {name}")

    array = np.asarray(raw, dtype=np.float64)

    if (
        array.shape != (dimension,)
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(f"Invalid {name}")

    return tuple(float(value) for value in array)


@dataclass(frozen=True)
class V2ActuatorContext:
    """Immutable bounds and ordered arm-actuator mapping."""

    arm_ids: tuple[int, ...]
    lower: Vector
    upper: Vector

    def __post_init__(self) -> None:
        if (
            not isinstance(self.arm_ids, tuple)
            or len(self.arm_ids) != 7
            or len(set(self.arm_ids)) != 7
            or any(
                type(index) is not int
                or index < 0
                or index >= 8
                for index in self.arm_ids
            )
        ):
            raise ValueError("Invalid arm actuator mapping")

        if (
            not isinstance(self.lower, tuple)
            or not isinstance(self.upper, tuple)
        ):
            raise ValueError("Actuator bounds must be immutable tuples")

        lower = _vector(self.lower, 8, "lower actuator bounds")
        upper = _vector(self.upper, 8, "upper actuator bounds")

        if any(
            low > high
            for low, high in zip(lower, upper, strict=True)
        ):
            raise ValueError("Invalid actuator bounds")

        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @classmethod
    def from_arrays(
        cls,
        *,
        arm_ids: tuple[int, ...],
        lower: ArrayLike,
        upper: ArrayLike,
    ) -> "V2ActuatorContext":
        return cls(
            arm_ids=arm_ids,
            lower=_vector(lower, 8, "lower actuator bounds"),
            upper=_vector(upper, 8, "upper actuator bounds"),
        )

    @property
    def arm_lower_rad(self) -> Vector:
        return tuple(self.lower[index] for index in self.arm_ids)

    @property
    def arm_upper_rad(self) -> Vector:
        return tuple(self.upper[index] for index in self.arm_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "contract_sha256": actuator_context_contract_sha256(),
            "arm_ids": self.arm_ids,
            "lower": self.lower,
            "upper": self.upper,
        }

    @property
    def sha256(self) -> str:
        return _digest(self.to_dict())

    def validate_command(self, command: ArrayLike) -> Vector:
        """Reject invalid or out-of-bounds full actuator commands."""

        values = _vector(command, 8, "actuator command")

        for value, lower, upper in zip(
            values,
            self.lower,
            self.upper,
            strict=True,
        ):
            if not lower <= value <= upper:
                raise ValueError("Actuator command outside context bounds")

        return values

    def validate_arm_configuration(
        self,
        *,
        arm_ids: tuple[int, ...],
        arm_lower_rad: ArrayLike,
        arm_upper_rad: ArrayLike,
    ) -> None:
        """Require exact correspondence with the bound arm configuration."""

        if arm_ids != self.arm_ids:
            raise ValueError("Expert actuator mapping mismatch")

        lower = _vector(
            arm_lower_rad,
            7,
            "expert lower actuator bounds",
        )

        upper = _vector(
            arm_upper_rad,
            7,
            "expert upper actuator bounds",
        )

        if (
            lower != self.arm_lower_rad
            or upper != self.arm_upper_rad
        ):
            raise ValueError("Expert actuator bounds mismatch")
