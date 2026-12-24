"""Deterministic V2 collection protocol regression tests."""

import random
from dataclasses import replace

import pytest

from robustlearn.v2_demonstration_isolation import (
    PhysicalOffsets,
    ProtectedScenarioRegistry,
    ScenarioIdentity,
    ScenarioIsolationError,
    validate_collection_population,
)
from robustlearn.v2_demonstration_protocol import (
    COLLECTION_DOMAINS,
    INITIAL_CONDITIONS,
    RECOVERY_DOMAIN,
    CollectionPlan,
    CollectionStage,
    distribution_membership,
    generate_collection_plan,
    sample_condition,
    stage_budget,
)


@pytest.fixture
def registry() -> ProtectedScenarioRegistry:
    return ProtectedScenarioRegistry(
        (
            ScenarioIdentity(
                scenario_id="protected-001",
                environment_seed=100,
                offsets=PhysicalOffsets(0.01, 0.01, 0.5),
                population="issue140_reserved",
            ),
        )
    )


@pytest.fixture
def pilot(
    registry: ProtectedScenarioRegistry,
) -> CollectionPlan:
    return generate_collection_plan(
        CollectionStage.PILOT,
        registry,
        development_exclusions=(),
    )


@pytest.mark.parametrize("condition", INITIAL_CONDITIONS)
def test_distribution_membership(condition: str) -> None:
    rng = random.Random(42)

    for _ in range(100):
        offsets = sample_condition(condition, rng)

        assert distribution_membership(condition, offsets)


def test_invalid_condition_rejected() -> None:
    with pytest.raises(ScenarioIsolationError):
        sample_condition("unsupported", random.Random(42))


def test_pilot_fixed_budget(pilot: CollectionPlan) -> None:
    assert len(pilot.scenarios) == 24

    assert pilot.domain_counts() == stage_budget(CollectionStage.PILOT)

    assert pilot.domain_counts()[RECOVERY_DOMAIN] == 6


def test_pilot_recovery_covers_all_conditions(
    pilot: CollectionPlan,
) -> None:
    assert pilot.recovery_condition_counts() == {condition: 1 for condition in INITIAL_CONDITIONS}


def test_pilot_deterministic(
    registry: ProtectedScenarioRegistry,
    pilot: CollectionPlan,
) -> None:
    repeated = generate_collection_plan(
        CollectionStage.PILOT,
        registry,
        development_exclusions=(),
    )

    assert repeated == pilot
    assert repeated.sha256() == pilot.sha256()


def test_nominal_state_excluded(pilot: CollectionPlan) -> None:
    nominal = PhysicalOffsets(0.0, 0.0, 0.0)

    assert not any(scenario.identity.offsets.overlaps(nominal) for scenario in pilot.scenarios)


def test_known_development_state_excluded(
    registry: ProtectedScenarioRegistry,
    pilot: CollectionPlan,
) -> None:
    excluded = pilot.scenarios[0].identity.offsets

    changed = generate_collection_plan(
        CollectionStage.PILOT,
        registry,
        development_exclusions=(excluded,),
    )

    assert len(changed.scenarios) == 24

    assert not any(scenario.identity.offsets.overlaps(excluded) for scenario in changed.scenarios)

    assert dict(changed.rejection_counts)["known_development_overlap"] >= 1


def test_protected_state_rejected_during_planning(
    registry: ProtectedScenarioRegistry,
    pilot: CollectionPlan,
) -> None:
    first = pilot.scenarios[0].identity

    protected = replace(
        first,
        scenario_id="protected-002",
        population="issue140_primary",
    )

    extended = ProtectedScenarioRegistry((*registry.scenarios, protected))

    changed = generate_collection_plan(
        CollectionStage.PILOT,
        extended,
        development_exclusions=(),
    )

    assert dict(changed.rejection_counts)["protected_scenario_overlap"] >= 1

    assert len(changed.scenarios) == 24


def test_production_requires_pilot(
    registry: ProtectedScenarioRegistry,
) -> None:
    with pytest.raises(
        ScenarioIsolationError,
        match="complete pilot plan",
    ):
        generate_collection_plan(
            CollectionStage.PRODUCTION,
            registry,
            development_exclusions=(),
        )


def test_production_is_disjoint_from_pilot(
    registry: ProtectedScenarioRegistry,
    pilot: CollectionPlan,
) -> None:
    production = generate_collection_plan(
        CollectionStage.PRODUCTION,
        registry,
        development_exclusions=(),
        prior_pilot=pilot,
    )

    assert len(production.scenarios) == 350

    assert production.domain_counts() == {domain: 50 for domain in COLLECTION_DOMAINS}

    assert production.prior_pilot_sha256 == pilot.sha256()

    assert set(production.recovery_condition_counts().values()) <= {8, 9}

    validate_collection_population(
        tuple(
            scenario.identity
            for scenario in (
                *pilot.scenarios,
                *production.scenarios,
            )
        ),
        registry,
    )


def test_plan_does_not_authorize_execution(
    pilot: CollectionPlan,
) -> None:
    assert pilot.to_dict()["physical_execution_authorized"] is False


def test_incomplete_plan_rejected(pilot: CollectionPlan) -> None:
    with pytest.raises(
        ScenarioIsolationError,
        match="budget mismatch",
    ):
        replace(pilot, scenarios=pilot.scenarios[:-1])


def test_scenario_domain_mismatch_rejected(
    pilot: CollectionPlan,
) -> None:
    with pytest.raises(
        ScenarioIsolationError,
        match="domain mismatch",
    ):
        replace(
            pilot.scenarios[0],
            domain="rotation",
        )


def test_proposal_accounting(pilot: CollectionPlan) -> None:
    assert pilot.proposal_count == (
        len(pilot.scenarios) + sum(count for _, count in pilot.rejection_counts)
    )


def test_historical_development_exclusions(
    pilot: CollectionPlan,
) -> None:
    assert len(pilot.development_exclusions) == 16

    for scenario in pilot.scenarios:
        assert not any(
            scenario.identity.offsets.overlaps(excluded)
            for excluded in pilot.development_exclusions
        )
