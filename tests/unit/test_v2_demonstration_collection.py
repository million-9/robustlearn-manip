"""Collection orchestration and fail-closed reset tests."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from robustlearn.prospective_recovery import HandoffRegime
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Outcome,
    PersistenceFailure,
)
from robustlearn.v2_demonstration_collection import (
    CollectionEvidenceSink,
    ExpectedCollectionReset,
    run_collection_episode,
    runtime_scenario,
)
from robustlearn.v2_demonstration_isolation import (
    PhysicalOffsets,
    ScenarioIdentity,
)
from robustlearn.v2_demonstration_protocol import (
    CollectionScenario,
    CollectionStage,
)
from robustlearn.v2_demonstration_reset import (
    PhysicalResetFingerprint,
)


@pytest.fixture
def initial_collection() -> CollectionScenario:
    return CollectionScenario(
        identity=ScenarioIdentity(
            scenario_id="pilot-001",
            environment_seed=14110000,
            offsets=PhysicalOffsets(0.0001, 0.0001, 0.0),
            population="pilot",
        ),
        stage=CollectionStage.PILOT,
        domain="near_nominal_translation",
        condition="near_nominal_translation",
    )


@pytest.fixture
def expected_reset() -> ExpectedCollectionReset:
    return ExpectedCollectionReset(
        fingerprints=PhysicalResetFingerprint(
            integration_state_sha256="a" * 64,
            physical_configuration_sha256="b" * 64,
            observation_sha256="c" * 64,
            robot_configuration_sha256="d" * 64,
            actuator_context_sha256="e" * 64,
        ),
        boundary_sha256="f" * 64,
        simulator_sha256="a" * 64,
    )


def test_initial_runtime_scenario(
    initial_collection: CollectionScenario,
) -> None:
    scenario = runtime_scenario(initial_collection)

    assert scenario.cohort is Cohort.INITIAL
    assert scenario.handoff_regime is None
    assert scenario.reserved_confirmatory is False


def test_controlled_runtime_scenario(
    initial_collection: CollectionScenario,
) -> None:
    controlled = replace(
        initial_collection,
        domain="unloaded_approach",
    )

    scenario = runtime_scenario(controlled)

    assert scenario.cohort is Cohort.CONTROLLED
    assert scenario.handoff_regime is HandoffRegime.UNLOADED_APPROACH
    assert scenario.reserved_confirmatory is False


def test_expected_reset_digest_validation(
    expected_reset: ExpectedCollectionReset,
) -> None:
    with pytest.raises(ValueError):
        replace(
            expected_reset,
            boundary_sha256="invalid",
        )


def test_no_physics_when_evidence_start_fails(
    monkeypatch: pytest.MonkeyPatch,
    initial_collection: CollectionScenario,
    expected_reset: ExpectedCollectionReset,
) -> None:
    sink = Mock(spec=CollectionEvidenceSink)
    sink.start.side_effect = OSError("disk unavailable")

    factory = Mock()

    monkeypatch.setattr(
        "robustlearn.v2_demonstration_collection.make_environment",
        factory,
    )

    with pytest.raises(PersistenceFailure):
        run_collection_episode(
            initial_collection,
            expected_reset=expected_reset,
            sink=sink,
        )

    factory.assert_not_called()


def test_reset_mismatch_stops_before_policy_execution(
    monkeypatch: pytest.MonkeyPatch,
    initial_collection: CollectionScenario,
    expected_reset: ExpectedCollectionReset,
) -> None:
    namespace = "robustlearn.v2_demonstration_collection"

    sink = Mock(spec=CollectionEvidenceSink)
    env = Mock()
    env.simulation.data.time = 0.0

    runtime = Mock()
    runtime.can_query_policy = True
    runtime.actuator_context.sha256 = "e" * 64
    runtime.decision.reason = None
    runtime.decision.terminated = False
    runtime.decision.truncated = False

    expert_loop = Mock()

    monkeypatch.setattr(
        f"{namespace}.make_environment",
        lambda _: env,
    )

    monkeypatch.setattr(
        f"{namespace}.V2ExecutionRuntime",
        lambda _: runtime,
    )

    monkeypatch.setattr(
        f"{namespace}.integration_state",
        lambda _: (0.0,),
    )

    monkeypatch.setattr(
        f"{namespace}.fingerprint_reset_boundary",
        lambda *_: expected_reset.fingerprints,
    )

    monkeypatch.setattr(
        f"{namespace}.boundary_fingerprint",
        lambda _: "0" * 64,
    )

    monkeypatch.setattr(
        f"{namespace}.simulator_fingerprint",
        lambda _: expected_reset.simulator_sha256,
    )

    monkeypatch.setattr(
        f"{namespace}.measure_boundary",
        lambda _: None,
    )

    monkeypatch.setattr(
        f"{namespace}.collect_with_screened_expert",
        expert_loop,
    )

    report = run_collection_episode(
        initial_collection,
        expected_reset=expected_reset,
        sink=sink,
    )

    assert report.record.outcome is Outcome.INTEGRITY_FAILURE
    assert report.reset_verified is False
    assert report.candidates == ()

    runtime.execute_action.assert_not_called()
    runtime.execute_terminal_hold.assert_not_called()

    expert_loop.assert_not_called()

    sink.reset.assert_called_once()
    sink.finalize.assert_called_once()

    env.close.assert_called_once()
