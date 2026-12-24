"""Conservative scenario isolation for V2 demonstration collection.

Offset and seed isolation is a prerequisite, not a substitute for
independent physical reset verification.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from robustlearn.v2_demonstration_contract import require_sha256

TRANSLATION_ATOL_M = 1e-9
ROTATION_ATOL_RAD = 1e-9

WEEK13_SCENARIOS_SHA256 = "9a3ebeef30e3a92b3c620ebcdb8f0c6d82145c09b80d7b7c1eff5ee05052c775"

PRIMARY_SCENARIOS_SHA256 = "87944838ea61f2df96588acbaad8fd307f3aebe5ce35fd832de90fc5f2b9de96"

RESERVED_SCENARIOS_SHA256 = "6452785c3148b442539303d1c74c9519e82d627535227e53fc60ba2c05da70ce"

PROTECTED_POPULATIONS = (
    "week13_heldout",
    "issue140_primary",
    "issue140_reserved",
)


class ScenarioIsolationError(ValueError):
    """Invalid or overlapping collection scenario."""


def _mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ScenarioIsolationError(f"Expected mapping: {name}")

    if not all(isinstance(key, str) for key in value):
        raise ScenarioIsolationError(f"Invalid mapping keys: {name}")

    return dict(value)


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ScenarioIsolationError(f"Invalid number: {name}")

    if not isinstance(value, (int, float)):
        raise ScenarioIsolationError(f"Invalid number: {name}")

    try:
        result = float(value)
    except OverflowError as error:
        raise ScenarioIsolationError(f"Number outside supported range: {name}") from error

    if not math.isfinite(result):
        raise ScenarioIsolationError(f"Nonfinite number: {name}")

    return result


@dataclass(frozen=True, slots=True)
class PhysicalOffsets:
    """Physical receptacle perturbation, expressed in SI units."""

    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self) -> None:
        _number(self.x_m, "x_m")
        _number(self.y_m, "y_m")
        _number(self.yaw_rad, "yaw_rad")

    @classmethod
    def from_mapping(cls, value: object) -> PhysicalOffsets:
        row = _mapping(value, "physical offsets")

        required = (
            "receptacle_x_offset_m",
            "receptacle_y_offset_m",
            "receptacle_yaw_offset_rad",
        )

        if any(key not in row for key in required):
            raise ScenarioIsolationError("Missing physical offset field")

        return cls(
            x_m=_number(row[required[0]], required[0]),
            y_m=_number(row[required[1]], required[1]),
            yaw_rad=_number(row[required[2]], required[2]),
        )

    def overlaps(self, other: PhysicalOffsets) -> bool:
        """Compare physical offsets independently of scenario seed."""

        yaw_difference = math.remainder(
            self.yaw_rad - other.yaw_rad,
            2.0 * math.pi,
        )

        return (
            abs(self.x_m - other.x_m) <= TRANSLATION_ATOL_M
            and abs(self.y_m - other.y_m) <= TRANSLATION_ATOL_M
            and abs(yaw_difference) <= ROTATION_ATOL_RAD
        )


@dataclass(frozen=True, slots=True)
class ScenarioIdentity:
    """Scenario identity used by the isolation gate."""

    scenario_id: str
    environment_seed: int
    offsets: PhysicalOffsets
    population: str

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ScenarioIsolationError("Missing scenario identity")

        if type(self.environment_seed) is not int:
            raise ScenarioIsolationError("Invalid environment seed")

        if self.environment_seed < 0:
            raise ScenarioIsolationError("Negative environment seed")

        if not isinstance(self.offsets, PhysicalOffsets):
            raise ScenarioIsolationError("Invalid physical offsets")

        if not isinstance(self.population, str) or not self.population.strip():
            raise ScenarioIsolationError("Missing population identity")


def read_verified_json(path: Path, expected_sha256: str) -> object:
    """Read exactly the bytes whose checksum was validated."""

    require_sha256(expected_sha256, "protected scenario file")

    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()

    if actual != expected_sha256:
        raise ScenarioIsolationError(f"Protected scenario fingerprint mismatch: {path.name}")

    try:
        parsed: object = json.loads(payload)
    except (ValueError, UnicodeError) as error:
        raise ScenarioIsolationError(f"Invalid protected JSON: {path.name}") from error

    return parsed


def parse_protected_population(
    payload: object,
    population: str,
    *,
    expected_count: int,
) -> tuple[ScenarioIdentity, ...]:
    """Parse historical and prospective scenario representations."""

    if population not in PROTECTED_POPULATIONS:
        raise ScenarioIsolationError("Unknown protected population")

    if not isinstance(payload, list):
        raise ScenarioIsolationError("Scenario population must be a list")

    if len(payload) != expected_count:
        raise ScenarioIsolationError(f"Unexpected protected population count: {population}")

    scenarios: list[ScenarioIdentity] = []
    identities: set[str] = set()

    for item in payload:
        row = _mapping(item, "scenario")
        scenario_id = row.get("scenario_id")

        if not isinstance(scenario_id, str):
            raise ScenarioIsolationError("Invalid protected scenario ID")

        if scenario_id in identities:
            raise ScenarioIsolationError("Duplicate protected scenario identity")

        if population == "week13_heldout":
            initial = _mapping(
                row.get("initial_reference"),
                "initial reference",
            )

            raw_offsets = initial.get("randomization_sample")
            seed = row.get("seed")

        else:
            expected_reserved = population == "issue140_reserved"

            if row.get("reserved_confirmatory") is not expected_reserved:
                raise ScenarioIsolationError("Protected scenario reserve flag mismatch")

            raw_offsets = row.get("physical_offsets")
            seed = row.get("environment_seed")

        if type(seed) is not int:
            raise ScenarioIsolationError("Invalid protected scenario seed")

        scenarios.append(
            ScenarioIdentity(
                scenario_id=scenario_id,
                environment_seed=seed,
                offsets=PhysicalOffsets.from_mapping(raw_offsets),
                population=population,
            )
        )

        identities.add(scenario_id)

    return tuple(scenarios)


@dataclass(frozen=True, slots=True)
class ProtectedScenarioRegistry:
    """Read-only registry used to reject protected scenario overlap."""

    scenarios: tuple[ScenarioIdentity, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.scenarios, tuple) or not self.scenarios:
            raise ScenarioIsolationError("Empty protected registry")

        seen: set[tuple[str, str]] = set()

        for scenario in self.scenarios:
            if scenario.population not in PROTECTED_POPULATIONS:
                raise ScenarioIsolationError("Unexpected protected scenario population")

            key = (scenario.population, scenario.scenario_id)

            if key in seen:
                raise ScenarioIsolationError("Duplicate protected registry identity")

            seen.add(key)

    def collision_reasons(
        self,
        candidate: ScenarioIdentity,
    ) -> tuple[str, ...]:
        """Return aggregate reasons without exposing reserve values."""

        reasons: set[str] = set()

        for protected in self.scenarios:
            if candidate.scenario_id == protected.scenario_id:
                reasons.add("protected_scenario_id")

            if candidate.environment_seed == protected.environment_seed:
                reasons.add("protected_environment_seed")

            if candidate.offsets.overlaps(protected.offsets):
                reasons.add("protected_physical_offsets")

        return tuple(sorted(reasons))

    def require_fresh(self, candidate: ScenarioIdentity) -> None:
        reasons = self.collision_reasons(candidate)

        if reasons:
            raise ScenarioIsolationError("Protected scenario overlap: " + ", ".join(reasons))

    def population_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}

        for scenario in self.scenarios:
            counts[scenario.population] = counts.get(scenario.population, 0) + 1

        return counts


def load_protected_registry(
    week13_scenarios: Path,
    issue140_protocol_root: Path,
) -> ProtectedScenarioRegistry:
    """Load the three pinned, protected evaluation populations."""

    sources = (
        (
            week13_scenarios,
            WEEK13_SCENARIOS_SHA256,
            "week13_heldout",
            1001,
        ),
        (
            issue140_protocol_root / "primary-scenarios.json",
            PRIMARY_SCENARIOS_SHA256,
            "issue140_primary",
            180,
        ),
        (
            issue140_protocol_root / "reserved-confirmatory-scenarios.json",
            RESERVED_SCENARIOS_SHA256,
            "issue140_reserved",
            180,
        ),
    )

    scenarios: list[ScenarioIdentity] = []

    for path, digest, population, count in sources:
        scenarios.extend(
            parse_protected_population(
                read_verified_json(path, digest),
                population,
                expected_count=count,
            )
        )

    return ProtectedScenarioRegistry(tuple(scenarios))


def validate_collection_population(
    candidates: Sequence[ScenarioIdentity],
    registry: ProtectedScenarioRegistry,
) -> None:
    """Reject protected overlap and duplicate collection conditions."""

    if not candidates:
        raise ScenarioIsolationError("Empty collection population")

    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    seen_offsets: list[PhysicalOffsets] = []

    for candidate in candidates:
        if candidate.population in PROTECTED_POPULATIONS:
            raise ScenarioIsolationError("Protected population cannot be used for collection")

        registry.require_fresh(candidate)

        if candidate.scenario_id in seen_ids:
            raise ScenarioIsolationError("Duplicate collection scenario identity")

        if candidate.environment_seed in seen_seeds:
            raise ScenarioIsolationError("Duplicate collection environment seed")

        if any(candidate.offsets.overlaps(previous) for previous in seen_offsets):
            raise ScenarioIsolationError("Duplicate collection physical offsets")

        seen_ids.add(candidate.scenario_id)
        seen_seeds.add(candidate.environment_seed)
        seen_offsets.append(candidate.offsets)
