"""Deterministic, prospective V2 demonstration scenario planning.

Planning does not construct an environment or execute physics.
A generated plan is not authorization for production collection.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

from robustlearn.v2_demonstration_contract import (
    canonical_sha256,
    demonstration_contract_sha256,
)
from robustlearn.v2_demonstration_isolation import (
    PRIMARY_SCENARIOS_SHA256,
    RESERVED_SCENARIOS_SHA256,
    WEEK13_SCENARIOS_SHA256,
    PhysicalOffsets,
    ProtectedScenarioRegistry,
    ScenarioIdentity,
    ScenarioIsolationError,
    validate_collection_population,
)

PROTOCOL_VERSION = "v2_demonstration_collection_protocol_1"

RESET_DESIGN_RADIUS_M = 0.0021

# Exact non-nominal development configurations from Issue #140.
# The nominal configuration is excluded separately.
HISTORICAL_DEVELOPMENT_EXCLUSIONS = (
    PhysicalOffsets(0.0009, -0.0006, 0.0),
    PhysicalOffsets(0.00045, -0.00025, 0.0),
    PhysicalOffsets(-0.0013, 0.0011, 0.0),
    PhysicalOffsets(0.0, 0.0, math.radians(5.5)),
    PhysicalOffsets(0.0, 0.0, math.radians(-8.5)),
    PhysicalOffsets(0.00075, -0.00045, math.radians(6.5)),
    PhysicalOffsets(-0.00085, 0.00055, math.radians(-6.5)),
    PhysicalOffsets(0.0014, 0.0008, math.radians(9.0)),
    PhysicalOffsets(-0.0014, -0.0008, math.radians(-9.0)),
    PhysicalOffsets(0.0009, -0.0006, math.radians(7.0)),
    PhysicalOffsets(0.0009, -0.0006, math.radians(-7.0)),
    PhysicalOffsets(0.0, 0.0, math.radians(-10.0)),
    PhysicalOffsets(0.0, 0.0, math.radians(-7.0)),
    PhysicalOffsets(0.0, 0.0, math.radians(7.0)),
    PhysicalOffsets(0.0, 0.0, math.radians(10.0)),
)


INITIAL_CONDITIONS = (
    "near_nominal_translation",
    "moderate_translation",
    "challenging_translation",
    "rotation",
    "moderate_combined",
    "challenging_combined",
)

RECOVERY_DOMAIN = "unloaded_approach"
COLLECTION_DOMAINS = (*INITIAL_CONDITIONS, RECOVERY_DOMAIN)

PILOT_INITIAL_ATTEMPTS = 3
PILOT_RECOVERY_ATTEMPTS = 6

PRODUCTION_ATTEMPTS_PER_DOMAIN = 50
PRODUCTION_MINIMUM_ACCEPTED_PER_DOMAIN = 40
PRODUCTION_MINIMUM_RECOVERY_PER_CONDITION = 5

PILOT_MASTER_SEED = 141202601
PRODUCTION_MASTER_SEED = 141202602

PILOT_ENVIRONMENT_SEED_BASE = 14110000
PRODUCTION_ENVIRONMENT_SEED_BASE = 14120000

MAXIMUM_PROPOSALS = 10000

SOURCE_PROTOCOL_SHA256 = "bfa1b06f8b80eb51bef95df83d8b59e1e87e51b2530936d786f40caa15c15c04"


class CollectionStage(StrEnum):
    PILOT = "pilot"
    PRODUCTION = "production"


def _signed_uniform(
    rng: random.Random,
    low: float,
    high: float,
) -> float:
    return rng.uniform(low, high) * rng.choice((-1.0, 1.0))


def _radial_offset(
    rng: random.Random,
    low: float,
    high: float,
) -> tuple[float, float]:
    radius = rng.uniform(low, high)
    angle = rng.uniform(-math.pi, math.pi)

    return radius * math.cos(angle), radius * math.sin(angle)


def sample_condition(
    condition: str,
    rng: random.Random,
) -> PhysicalOffsets:
    """Preserve the prospective #140 sampling distributions."""

    if condition == "near_nominal_translation":
        return PhysicalOffsets(
            rng.uniform(-0.00025, 0.00025),
            rng.uniform(-0.00025, 0.00025),
            0.0,
        )

    if condition == "moderate_translation":
        return PhysicalOffsets(
            rng.uniform(-0.001, 0.001),
            rng.uniform(-0.001, 0.001),
            0.0,
        )

    if condition == "challenging_translation":
        x, y = _radial_offset(rng, 0.0015, 0.002)
        return PhysicalOffsets(x, y, 0.0)

    if condition == "rotation":
        return PhysicalOffsets(
            0.0,
            0.0,
            math.radians(_signed_uniform(rng, 2.0, 10.0)),
        )

    if condition == "moderate_combined":
        return PhysicalOffsets(
            rng.uniform(-0.00075, 0.00075),
            rng.uniform(-0.00075, 0.00075),
            math.radians(_signed_uniform(rng, 1.0, 5.0)),
        )

    if condition == "challenging_combined":
        x, y = _radial_offset(rng, 0.00075, 0.0015)

        return PhysicalOffsets(
            x,
            y,
            math.radians(_signed_uniform(rng, 5.0, 10.0)),
        )

    raise ScenarioIsolationError(f"Unsupported initial condition: {condition}")


def distribution_membership(
    condition: str,
    offsets: PhysicalOffsets,
) -> bool:
    """Check that a physical offset belongs to its declared stratum."""

    x = abs(offsets.x_m)
    y = abs(offsets.y_m)
    yaw = abs(offsets.yaw_rad)
    radius = math.hypot(x, y)

    if condition == "near_nominal_translation":
        return x <= 0.00025 and y <= 0.00025 and yaw == 0.0

    if condition == "moderate_translation":
        return x <= 0.001 and y <= 0.001 and yaw == 0.0

    if condition == "challenging_translation":
        return 0.0015 - 1e-12 <= radius <= 0.002 + 1e-12 and yaw == 0.0

    if condition == "rotation":
        return x == 0.0 and y == 0.0 and math.radians(2.0) <= yaw <= math.radians(10.0)

    if condition == "moderate_combined":
        return x <= 0.00075 and y <= 0.00075 and math.radians(1.0) <= yaw <= math.radians(5.0)

    if condition == "challenging_combined":
        return 0.00075 - 1e-12 <= radius <= 0.0015 + 1e-12 and math.radians(
            5.0
        ) <= yaw <= math.radians(10.0)

    return False


def stage_budget(stage: CollectionStage) -> dict[str, int]:
    if stage is CollectionStage.PILOT:
        return {
            **{condition: PILOT_INITIAL_ATTEMPTS for condition in INITIAL_CONDITIONS},
            RECOVERY_DOMAIN: PILOT_RECOVERY_ATTEMPTS,
        }

    if stage is CollectionStage.PRODUCTION:
        return {domain: PRODUCTION_ATTEMPTS_PER_DOMAIN for domain in COLLECTION_DOMAINS}

    raise ScenarioIsolationError("Unsupported collection stage")


@dataclass(frozen=True, slots=True)
class CollectionScenario:
    identity: ScenarioIdentity
    stage: CollectionStage
    domain: str
    condition: str

    def __post_init__(self) -> None:
        if not isinstance(self.stage, CollectionStage):
            raise ScenarioIsolationError("Invalid collection stage")

        if self.identity.population != self.stage.value:
            raise ScenarioIsolationError("Scenario stage mismatch")

        if self.domain not in COLLECTION_DOMAINS:
            raise ScenarioIsolationError("Unsupported collection domain")

        if self.condition not in INITIAL_CONDITIONS:
            raise ScenarioIsolationError("Unsupported initial condition")

        offsets = self.identity.offsets

        if math.hypot(offsets.x_m, offsets.y_m) >= RESET_DESIGN_RADIUS_M:
            raise ScenarioIsolationError("Outside reset design radius")

        if self.domain != RECOVERY_DOMAIN and self.domain != self.condition:
            raise ScenarioIsolationError("Initial collection domain mismatch")

        if not distribution_membership(
            self.condition,
            self.identity.offsets,
        ):
            raise ScenarioIsolationError("Offset outside declared distribution")

    @property
    def requires_controlled_handoff(self) -> bool:
        return self.domain == RECOVERY_DOMAIN


@dataclass(frozen=True, slots=True)
class CollectionPlan:
    stage: CollectionStage
    scenarios: tuple[CollectionScenario, ...]
    proposal_count: int
    rejection_counts: tuple[tuple[str, int], ...]
    development_exclusions: tuple[PhysicalOffsets, ...]
    prior_pilot_sha256: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, CollectionStage):
            raise ScenarioIsolationError("Invalid plan stage")

        if any(scenario.stage is not self.stage for scenario in self.scenarios):
            raise ScenarioIsolationError("Mixed collection stages")

        if self.domain_counts() != stage_budget(self.stage):
            raise ScenarioIsolationError("Collection budget mismatch")

        if self.stage is CollectionStage.PRODUCTION and not self.prior_pilot_sha256:
            raise ScenarioIsolationError("Missing pilot provenance")

        if self.stage is CollectionStage.PILOT and self.prior_pilot_sha256 is not None:
            raise ScenarioIsolationError("Unexpected pilot provenance")

        if self.proposal_count < len(self.scenarios):
            raise ScenarioIsolationError("Invalid proposal accounting")

        if sum(count for _, count in self.rejection_counts) != (
            self.proposal_count - len(self.scenarios)
        ):
            raise ScenarioIsolationError("Proposal rejection count mismatch")

    def domain_counts(self) -> dict[str, int]:
        return dict(Counter(scenario.domain for scenario in self.scenarios))

    def recovery_condition_counts(self) -> dict[str, int]:
        return dict(
            Counter(
                scenario.condition
                for scenario in self.scenarios
                if scenario.requires_controlled_handoff
            )
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "demonstration_contract_sha256": (demonstration_contract_sha256()),
            "source_protocol_sha256": SOURCE_PROTOCOL_SHA256,
            "protected_sources": {
                "week13_heldout": WEEK13_SCENARIOS_SHA256,
                "issue140_primary": PRIMARY_SCENARIOS_SHA256,
                "issue140_reserved": RESERVED_SCENARIOS_SHA256,
            },
            "stage": self.stage.value,
            "master_seed": (
                PILOT_MASTER_SEED if self.stage is CollectionStage.PILOT else PRODUCTION_MASTER_SEED
            ),
            "budget": stage_budget(self.stage),
            "proposal_count": self.proposal_count,
            "rejection_counts": dict(self.rejection_counts),
            "development_exclusions": [asdict(offset) for offset in self.development_exclusions],
            "prior_pilot_sha256": self.prior_pilot_sha256,
            "scenarios": [asdict(scenario) for scenario in self.scenarios],
            "physical_execution_authorized": False,
        }

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def generate_collection_plan(
    stage: CollectionStage,
    registry: ProtectedScenarioRegistry,
    *,
    development_exclusions: Sequence[PhysicalOffsets],
    prior_pilot: CollectionPlan | None = None,
) -> CollectionPlan:
    """Generate a deterministic fixed-attempt scenario manifest."""

    budget = stage_budget(stage)

    if stage is CollectionStage.PRODUCTION:
        if prior_pilot is None or prior_pilot.stage is not CollectionStage.PILOT:
            raise ScenarioIsolationError("Production plan requires a complete pilot plan")

    elif prior_pilot is not None:
        raise ScenarioIsolationError("Pilot cannot have a prior pilot plan")

    exclusions = (
        PhysicalOffsets(0.0, 0.0, 0.0),
        *HISTORICAL_DEVELOPMENT_EXCLUSIONS,
        *development_exclusions,
    )

    prior = (
        tuple(scenario.identity for scenario in prior_pilot.scenarios)
        if prior_pilot is not None
        else ()
    )

    master_seed = PILOT_MASTER_SEED if stage is CollectionStage.PILOT else PRODUCTION_MASTER_SEED

    environment_seed_base = (
        PILOT_ENVIRONMENT_SEED_BASE
        if stage is CollectionStage.PILOT
        else PRODUCTION_ENVIRONMENT_SEED_BASE
    )

    rng = random.Random(master_seed)

    selected: list[CollectionScenario] = []
    used_offsets = [identity.offsets for identity in prior]
    used_seeds = {identity.environment_seed for identity in prior}
    used_ids = {identity.scenario_id for identity in prior}

    rejections: Counter[str] = Counter()
    proposals = 0

    for domain, count in budget.items():
        for index in range(count):
            condition = (
                INITIAL_CONDITIONS[index % len(INITIAL_CONDITIONS)]
                if domain == RECOVERY_DOMAIN
                else domain
            )

            scenario_id = f"v2-{stage.value}-{domain}-{index:03d}"

            while True:
                if proposals >= MAXIMUM_PROPOSALS:
                    raise ScenarioIsolationError("Maximum scenario proposal budget exceeded")

                seed = environment_seed_base + proposals
                proposals += 1

                offsets = sample_condition(condition, rng)

                candidate = ScenarioIdentity(
                    scenario_id=scenario_id,
                    environment_seed=seed,
                    offsets=offsets,
                    population=stage.value,
                )

                if registry.collision_reasons(candidate):
                    rejections["protected_scenario_overlap"] += 1
                    continue

                if any(offsets.overlaps(item) for item in exclusions):
                    rejections["known_development_overlap"] += 1
                    continue

                if any(offsets.overlaps(item) for item in used_offsets):
                    rejections["collection_offset_overlap"] += 1
                    continue

                if seed in used_seeds or scenario_id in used_ids:
                    rejections["collection_identity_overlap"] += 1
                    continue

                selected.append(
                    CollectionScenario(
                        identity=candidate,
                        stage=stage,
                        domain=domain,
                        condition=condition,
                    )
                )

                used_offsets.append(offsets)
                used_seeds.add(seed)
                used_ids.add(scenario_id)

                break

    validate_collection_population(
        (
            *prior,
            *(scenario.identity for scenario in selected),
        ),
        registry,
    )

    return CollectionPlan(
        stage=stage,
        scenarios=tuple(selected),
        proposal_count=proposals,
        rejection_counts=tuple(sorted(rejections.items())),
        development_exclusions=exclusions,
        prior_pilot_sha256=(prior_pilot.sha256() if prior_pilot is not None else None),
    )
