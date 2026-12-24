"""Decision-boundary capture and correspondence regression tests."""

from unittest.mock import Mock

import numpy as np
import pytest

from robustlearn.v2_action import (
    V2ActionMode,
    action_contract_sha256,
)
from robustlearn.v2_demonstration_capture import (
    DemonstrationCaptureError,
    capture_expert_candidate,
    verify_candidate_execution,
)
from robustlearn.v2_demonstration_contract import (
    V2DemonstrationCandidate,
)
from robustlearn.v2_execution import (
    ExecutionBoundary,
    ExecutionResult,
)
from robustlearn.v2_expert import (
    EXPERT_LABEL_VERSION,
    V2ExpertLabel,
    expert_label_contract_sha256,
)
from robustlearn.v2_observation import (
    OBSERVATION_VERSION,
    V2Observation,
    observation_contract_sha256,
)


@pytest.fixture
def boundary() -> Mock:
    observation = Mock(spec=V2Observation)

    observation.version = OBSERVATION_VERSION
    observation.contract_sha256 = observation_contract_sha256()
    observation.physics_step = 80
    observation.time_s = 0.16
    observation.as_array.return_value = np.full(
        33,
        0.25,
        dtype=np.float32,
    )

    result = Mock(spec=ExecutionBoundary)
    result.observation = observation

    result.telemetry = Mock()
    result.telemetry.physics_step = 80

    result.decision = Mock()
    result.decision.physics_step = 80
    result.decision.finished = False
    result.decision.hold_required = False

    result.actuator_context = Mock()
    result.actuator_context.sha256 = "b" * 64

    return result


@pytest.fixture
def label(boundary: Mock) -> Mock:
    result = Mock(spec=V2ExpertLabel)

    result.version = EXPERT_LABEL_VERSION
    result.contract_sha256 = expert_label_contract_sha256()

    result.observation = boundary.observation
    result.actuator_context_sha256 = "b" * 64

    result.accepted_for_training = False
    result.screening_eligible = True
    result.has_candidate = True

    result.action_mode = V2ActionMode.RESIDUAL
    result.action_sha256 = action_contract_sha256(V2ActionMode.RESIDUAL)

    result.policy_interval_ms = 160
    result.absolute_target_rad = (0.5,) * 7
    result.represented_action_rad = (0.25,) * 7
    result.expert_phase = "insert"
    result.reason = "screened_structural_candidate"
    result.screening_reasons = ()

    return result


@pytest.fixture
def candidate(
    monkeypatch: pytest.MonkeyPatch,
    boundary: Mock,
    label: Mock,
) -> V2DemonstrationCandidate:
    monkeypatch.setattr(
        "robustlearn.v2_demonstration_capture.boundary_fingerprint",
        lambda _: "a" * 64,
    )

    return capture_expert_candidate(
        episode_id="pilot-001",
        interval_index=0,
        boundary=boundary,
        label=label,
    )


def test_capture_valid_candidate(
    candidate: V2DemonstrationCandidate,
) -> None:
    assert candidate.decision_physics_step == 80
    assert candidate.observation == (0.25,) * 33
    assert candidate.residual_action_rad == (0.25,) * 7
    assert candidate.requested_absolute_target_rad == (0.5,) * 7


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("has_candidate", False),
        ("screening_eligible", False),
        ("accepted_for_training", True),
        ("absolute_target_rad", None),
        ("represented_action_rad", None),
        ("expert_phase", None),
        ("action_mode", V2ActionMode.ABSOLUTE),
        ("action_sha256", "invalid"),
        ("version", "invalid"),
        ("contract_sha256", "invalid"),
        ("actuator_context_sha256", "invalid"),
        ("policy_interval_ms", 100),
        ("reason", "abstention"),
        ("represented_action_rad", (0.1,) * 7),
    ],
)
def test_invalid_expert_label_rejected(
    boundary: Mock,
    label: Mock,
    field: str,
    value: object,
) -> None:
    setattr(label, field, value)

    with pytest.raises(DemonstrationCaptureError):
        capture_expert_candidate(
            episode_id="pilot-001",
            interval_index=0,
            boundary=boundary,
            label=label,
        )


def test_observation_identity_mismatch(
    boundary: Mock,
    label: Mock,
) -> None:
    label.observation = Mock(spec=V2Observation)

    with pytest.raises(
        DemonstrationCaptureError,
        match="observation identity mismatch",
    ):
        capture_expert_candidate(
            episode_id="pilot-001",
            interval_index=0,
            boundary=boundary,
            label=label,
        )


def test_hold_boundary_not_labeled(
    boundary: Mock,
    label: Mock,
) -> None:
    boundary.decision.hold_required = True

    with pytest.raises(DemonstrationCaptureError):
        capture_expert_candidate(
            episode_id="pilot-001",
            interval_index=0,
            boundary=boundary,
            label=label,
        )


@pytest.fixture
def execution_result(
    candidate: V2DemonstrationCandidate,
) -> Mock:
    boundary = Mock()

    boundary.telemetry.physics_step = 81
    boundary.observation.physics_step = 81
    boundary.decision.physics_step = 81
    boundary.decision.finished = False
    boundary.decision.hold_required = True

    boundary.actuator_context.sha256 = candidate.actuator_context_sha256

    boundary.telemetry.transition.actuator_controls = (0.1,) * 8

    transition = Mock()
    transition.command = (0.1,) * 8
    transition.boundary = boundary

    result = Mock(spec=ExecutionResult)

    result.error = None
    result.start_step = 80
    result.requested_action_mode = V2ActionMode.RESIDUAL
    result.requested_action_rad = candidate.residual_action_rad
    result.requested_absolute_target_rad = candidate.requested_absolute_target_rad

    result.physics_accounting_complete = True
    result.accounting_uncertain_attempts = 0
    result.uncaptured_physics_steps = 0
    result.uncaptured_attempts = 0
    result.planned_steps = 80
    result.captured_steps = 1
    result.observed_completed_physics_steps = 1
    result.schedule_completed = False

    result.transitions = (transition,)
    result.decision = boundary.decision

    return result


def test_qualified_arrival_interrupt_permitted(
    candidate: V2DemonstrationCandidate,
    execution_result: Mock,
) -> None:
    verify_candidate_execution(candidate, execution_result)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("error", "execution failed"),
        ("start_step", 79),
        ("requested_action_mode", V2ActionMode.ABSOLUTE),
        ("requested_action_rad", (0.3,) * 7),
        ("requested_absolute_target_rad", (0.6,) * 7),
        ("physics_accounting_complete", False),
        ("accounting_uncertain_attempts", 1),
        ("uncaptured_physics_steps", 1),
        ("uncaptured_attempts", 1),
        ("planned_steps", 81),
        ("captured_steps", 0),
        ("observed_completed_physics_steps", 2),
    ],
)
def test_invalid_execution_rejected(
    candidate: V2DemonstrationCandidate,
    execution_result: Mock,
    field: str,
    value: object,
) -> None:
    setattr(execution_result, field, value)

    with pytest.raises(DemonstrationCaptureError):
        verify_candidate_execution(
            candidate,
            execution_result,
        )


def test_unexplained_early_stop_rejected(
    candidate: V2DemonstrationCandidate,
    execution_result: Mock,
) -> None:
    execution_result.decision.hold_required = False

    with pytest.raises(
        DemonstrationCaptureError,
        match="Unexplained incomplete",
    ):
        verify_candidate_execution(candidate, execution_result)


def test_discontinuous_boundary_rejected(
    candidate: V2DemonstrationCandidate,
    execution_result: Mock,
) -> None:
    execution_result.transitions[0].boundary.telemetry.physics_step = 82

    with pytest.raises(
        DemonstrationCaptureError,
        match="Noncontiguous",
    ):
        verify_candidate_execution(candidate, execution_result)


def test_changed_actuator_context_rejected(
    candidate: V2DemonstrationCandidate,
    execution_result: Mock,
) -> None:
    execution_result.transitions[0].boundary.actuator_context.sha256 = "c" * 64

    with pytest.raises(
        DemonstrationCaptureError,
        match="actuator context changed",
    ):
        verify_candidate_execution(candidate, execution_result)


def test_applied_command_mismatch_rejected(
    candidate: V2DemonstrationCandidate,
    execution_result: Mock,
) -> None:
    execution_result.transitions[0].command = (0.2,) * 8

    with pytest.raises(
        DemonstrationCaptureError,
        match="actuator command correspondence",
    ):
        verify_candidate_execution(candidate, execution_result)
