"""Regression tests for frozen prospective execution identities."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest

from robustlearn.prospective_recovery_protocol import (
    array_digest,
    expand_scenario,
    file_digest,
    verify_file,
)
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Outcome,
    run_episode,
)


def manifest_row(
    cohort: str = "A",
) -> dict[str, Any]:
    return {
        "scenario_id": "protocol-regression",
        "cohort": cohort,
        "condition": "synthetic",
        "environment_seed": 140000,
        "reserved_confirmatory": False,
        "physical_offsets": {
            "receptacle_x_offset_m": 0.0001,
            "receptacle_y_offset_m": -0.0002,
            "receptacle_yaw_offset_rad": 0.01,
        },
        "handoff_regime": (None if cohort == "A" else "loaded_shallow"),
        "checkpoint_training_seeds": ([42, 43, 44] if cohort == "C" else []),
        "action_mode": "absolute",
    }


@pytest.mark.parametrize("cohort", ["A", "B"])
def test_single_execution_identity(cohort: str) -> None:
    result = expand_scenario(manifest_row(cohort))

    assert len(result) == 1
    assert result[0].cohort is Cohort(cohort)
    assert result[0].checkpoint_training_seed is None


def test_matched_historical_executions() -> None:
    result = expand_scenario(manifest_row("C"))

    assert len(result) == 3

    assert {item.checkpoint_training_seed for item in result} == {42, 43, 44}

    assert len({item.execution_id for item in result}) == 3

    assert len({item.environment_seed for item in result}) == 1

    assert len({(item.x_m, item.y_m, item.yaw_rad) for item in result}) == 1


def test_reserved_manifest_row_rejected() -> None:
    row = manifest_row()
    row["reserved_confirmatory"] = True

    with pytest.raises(ValueError, match="Reserved"):
        expand_scenario(row)


def test_wrong_action_mode_rejected() -> None:
    row = manifest_row()
    row["action_mode"] = "residual"

    with pytest.raises(ValueError, match="action mode"):
        expand_scenario(row)


def test_missing_historical_seed_rejected() -> None:
    row = manifest_row("C")
    row["checkpoint_training_seeds"] = [42, 43]

    with pytest.raises(ValueError, match="checkpoint set"):
        expand_scenario(row)


def test_unexpected_checkpoint_rejected() -> None:
    row = manifest_row("A")
    row["checkpoint_training_seeds"] = [42]

    with pytest.raises(ValueError, match="checkpoint assignment"):
        expand_scenario(row)


def test_file_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("original")

    expected = file_digest(path)

    verify_file(path, expected)

    path.write_text("modified")

    with pytest.raises(ValueError, match="Fingerprint mismatch"):
        verify_file(path, expected)


def test_array_fingerprint_dtype() -> None:
    values = np.asarray([1.0, 2.0, 3.0])

    assert array_digest(values, dtype="<f4") == array_digest(
        values.astype(np.float32),
        dtype="<f4",
    )

    assert array_digest(values, dtype="<f4") != array_digest(
        values,
        dtype="<f8",
    )


def test_nonfinite_array_rejected() -> None:
    with pytest.raises(ValueError, match="Nonfinite"):
        array_digest([1.0, float("nan")])


def test_reset_verification_precedes_execution() -> None:
    scenario = expand_scenario(manifest_row())[0]

    validator = Mock(side_effect=ValueError("reset identity mismatch"))

    env = Mock()
    runtime = Mock()

    runtime.decision.reason = None
    runtime.decision.terminated = False
    runtime.decision.truncated = False
    runtime.latest = Mock()
    runtime.latest.telemetry.physics_step = 0
    runtime.latest.observation.physics_step = 1

    with (
        patch(
            "robustlearn.prospective_recovery_runner.make_environment",
            return_value=env,
        ),
        patch(
            "robustlearn.prospective_recovery_runner.V2ExecutionRuntime",
            return_value=runtime,
        ),
        patch(
            "robustlearn.prospective_recovery_runner.simulator_fingerprint",
            return_value="simulator",
        ),
        patch(
            "robustlearn.prospective_recovery_runner.boundary_fingerprint",
            return_value="boundary",
        ),
    ):
        record = run_episode(
            scenario,
            reset_validator=validator,
        )

    validator.assert_called_once()

    runtime.execute_action.assert_not_called()
    runtime.execute_terminal_hold.assert_not_called()
    env.close.assert_called_once()

    assert record.outcome is Outcome.EXECUTION_ERROR
    assert record.reason is not None
    assert "reset identity mismatch" in record.reason
