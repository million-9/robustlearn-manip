"""Physical offset and protected population isolation tests."""

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import pytest

from robustlearn.v2_demonstration_isolation import (
    PhysicalOffsets,
    ProtectedScenarioRegistry,
    ScenarioIdentity,
    ScenarioIsolationError,
    parse_protected_population,
    read_verified_json,
    validate_collection_population,
)


@pytest.fixture
def protected() -> ScenarioIdentity:
    return ScenarioIdentity(
        scenario_id="protected-001",
        environment_seed=100,
        offsets=PhysicalOffsets(0.001, 0.002, 0.03),
        population="issue140_reserved",
    )


@pytest.fixture
def registry(
    protected: ScenarioIdentity,
) -> ProtectedScenarioRegistry:
    return ProtectedScenarioRegistry((protected,))


@pytest.fixture
def fresh() -> ScenarioIdentity:
    return ScenarioIdentity(
        scenario_id="collection-001",
        environment_seed=200,
        offsets=PhysicalOffsets(0.003, 0.004, 0.05),
        population="pilot",
    )


def test_physical_offset_tolerance() -> None:
    original = PhysicalOffsets(0.001, 0.002, 0.03)

    assert original.overlaps(PhysicalOffsets(0.001 + 5e-10, 0.002, 0.03))

    assert not original.overlaps(PhysicalOffsets(0.001 + 2e-9, 0.002, 0.03))


def test_signed_zero_equivalence() -> None:
    assert PhysicalOffsets(0.0, -0.0, 0.0).overlaps(PhysicalOffsets(-0.0, 0.0, -0.0))


def test_periodic_yaw_equivalence() -> None:
    assert PhysicalOffsets(0.0, 0.0, 0.0).overlaps(PhysicalOffsets(0.0, 0.0, 2 * math.pi))


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -float("inf")],
)
def test_nonfinite_offsets_rejected(value: float) -> None:
    with pytest.raises(ScenarioIsolationError):
        PhysicalOffsets(value, 0.0, 0.0)


def test_fresh_scenario(
    registry: ProtectedScenarioRegistry,
    fresh: ScenarioIdentity,
) -> None:
    registry.require_fresh(fresh)

    validate_collection_population((fresh,), registry)


def test_different_seed_same_physical_state_rejected(
    registry: ProtectedScenarioRegistry,
    protected: ScenarioIdentity,
    fresh: ScenarioIdentity,
) -> None:
    candidate = replace(fresh, offsets=protected.offsets)

    with pytest.raises(
        ScenarioIsolationError,
        match="protected_physical_offsets",
    ):
        registry.require_fresh(candidate)


def test_protected_seed_rejected(
    registry: ProtectedScenarioRegistry,
    protected: ScenarioIdentity,
    fresh: ScenarioIdentity,
) -> None:
    candidate = replace(
        fresh,
        environment_seed=protected.environment_seed,
    )

    with pytest.raises(
        ScenarioIsolationError,
        match="protected_environment_seed",
    ):
        registry.require_fresh(candidate)


def test_protected_identity_rejected(
    registry: ProtectedScenarioRegistry,
    protected: ScenarioIdentity,
    fresh: ScenarioIdentity,
) -> None:
    candidate = replace(
        fresh,
        scenario_id=protected.scenario_id,
    )

    with pytest.raises(
        ScenarioIsolationError,
        match="protected_scenario_id",
    ):
        registry.require_fresh(candidate)


def test_collection_physical_duplicate_rejected(
    registry: ProtectedScenarioRegistry,
    fresh: ScenarioIdentity,
) -> None:
    second = replace(
        fresh,
        scenario_id="collection-002",
        environment_seed=201,
    )

    with pytest.raises(
        ScenarioIsolationError,
        match="Duplicate collection physical offsets",
    ):
        validate_collection_population((fresh, second), registry)


def test_collection_seed_duplicate_rejected(
    registry: ProtectedScenarioRegistry,
    fresh: ScenarioIdentity,
) -> None:
    second = replace(
        fresh,
        scenario_id="collection-002",
        offsets=PhysicalOffsets(0.005, 0.006, 0.07),
    )

    with pytest.raises(
        ScenarioIsolationError,
        match="Duplicate collection environment seed",
    ):
        validate_collection_population((fresh, second), registry)


def test_collection_identity_duplicate_rejected(
    registry: ProtectedScenarioRegistry,
    fresh: ScenarioIdentity,
) -> None:
    second = replace(
        fresh,
        environment_seed=201,
        offsets=PhysicalOffsets(0.005, 0.006, 0.07),
    )

    with pytest.raises(
        ScenarioIsolationError,
        match="Duplicate collection scenario identity",
    ):
        validate_collection_population((fresh, second), registry)


def test_empty_collection_rejected(
    registry: ProtectedScenarioRegistry,
) -> None:
    with pytest.raises(ScenarioIsolationError):
        validate_collection_population((), registry)


def test_protected_population_cannot_be_collected(
    registry: ProtectedScenarioRegistry,
    fresh: ScenarioIdentity,
) -> None:
    candidate = replace(
        fresh,
        population="issue140_reserved",
    )

    with pytest.raises(ScenarioIsolationError):
        validate_collection_population((candidate,), registry)


def test_verified_json_rejects_modified_file(tmp_path: Path) -> None:
    path = tmp_path / "scenarios.json"
    original = b"[]"

    path.write_bytes(original)
    digest = hashlib.sha256(original).hexdigest()

    assert read_verified_json(path, digest) == []

    path.write_bytes(b"[1]")

    with pytest.raises(
        ScenarioIsolationError,
        match="fingerprint mismatch",
    ):
        read_verified_json(path, digest)


def _offset_mapping() -> dict[str, float]:
    return {
        "receptacle_x_offset_m": 0.001,
        "receptacle_y_offset_m": 0.002,
        "receptacle_yaw_offset_rad": 0.03,
    }


def test_historical_population_parser() -> None:
    rows = [
        {
            "scenario_id": "historical-001",
            "seed": 42,
            "initial_reference": {
                "randomization_sample": _offset_mapping(),
            },
        },
    ]

    result = parse_protected_population(
        rows,
        "week13_heldout",
        expected_count=1,
    )

    assert result[0].environment_seed == 42
    assert result[0].offsets == PhysicalOffsets(0.001, 0.002, 0.03)


def test_reserved_population_parser() -> None:
    rows = [
        {
            "scenario_id": "reserved-001",
            "environment_seed": 42,
            "reserved_confirmatory": True,
            "physical_offsets": _offset_mapping(),
        },
    ]

    result = parse_protected_population(
        rows,
        "issue140_reserved",
        expected_count=1,
    )

    assert result[0].population == "issue140_reserved"


def test_invalid_reserve_flag_rejected() -> None:
    rows = [
        {
            "scenario_id": "reserved-001",
            "environment_seed": 42,
            "reserved_confirmatory": False,
            "physical_offsets": _offset_mapping(),
        },
    ]

    with pytest.raises(
        ScenarioIsolationError,
        match="reserve flag mismatch",
    ):
        parse_protected_population(
            rows,
            "issue140_reserved",
            expected_count=1,
        )


def test_incomplete_protected_population_rejected() -> None:
    with pytest.raises(
        ScenarioIsolationError,
        match="population count",
    ):
        parse_protected_population(
            [],
            "issue140_primary",
            expected_count=180,
        )


def test_invalid_offset_mapping_rejected() -> None:
    with pytest.raises(ScenarioIsolationError):
        PhysicalOffsets.from_mapping({"receptacle_x_offset_m": 0.001})


def test_duplicate_registry_identity_rejected(
    protected: ScenarioIdentity,
) -> None:
    with pytest.raises(ScenarioIsolationError):
        ProtectedScenarioRegistry((protected, protected))
