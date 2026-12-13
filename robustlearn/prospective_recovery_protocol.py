"""Frozen study identities and pre-execution reset verification."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from robustlearn.envs.panda_insertion import PandaInsertionEnv
from robustlearn.prospective_recovery import HandoffRegime
from robustlearn.prospective_recovery_runner import (
    Cohort,
    Scenario,
    integration_state,
)
from robustlearn.v2_execution import ExecutionBoundary

EXPECTED_PROTOCOL_SHA256 = "bfa1b06f8b80eb51bef95df83d8b59e1e87e51b2530936d786f40caa15c15c04"

EXPECTED_SUPPLEMENT_SHA256 = "79b3511a3cb5f28c4e0d9368d89ed5ae5a0dbd809e290b76ce2002513652e753"

EXPECTED_RESET_RECORDS_SHA256 = "072f3f11219c470f527257d98ff2e3dc519f4bfee4f5bf72fa110dffa7bfc086"

OFFSET_FIELDS = (
    "receptacle_x_offset_m",
    "receptacle_y_offset_m",
    "receptacle_yaw_offset_rad",
)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def verify_file(path: Path, expected: str) -> None:
    if file_digest(path) != expected:
        raise ValueError(f"Fingerprint mismatch: {path}")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def array_digest(
    values: ArrayLike,
    *,
    dtype: str = "<f8",
) -> str:
    array = np.ascontiguousarray(values, dtype=dtype)

    if not np.all(np.isfinite(array)):
        raise ValueError("Nonfinite fingerprint input")

    return hashlib.sha256(array.tobytes()).hexdigest()


def expand_scenario(row: dict[str, Any]) -> tuple[Scenario, ...]:
    """Expand one physical condition into planned execution identities."""

    if row["reserved_confirmatory"] is not False:
        raise ValueError("Reserved scenario forbidden")

    if row["action_mode"] != "absolute":
        raise ValueError("Unexpected action mode")

    cohort = Cohort(row["cohort"])

    offsets = row["physical_offsets"]

    regime = None if row["handoff_regime"] is None else HandoffRegime(row["handoff_regime"])

    checkpoint_seeds = row["checkpoint_training_seeds"]

    seeds: tuple[int | None, ...]

    if cohort is Cohort.HISTORICAL:
        if checkpoint_seeds != [42, 43, 44]:
            raise ValueError("Unexpected historical checkpoint set")

        seeds = (42, 43, 44)
    else:
        if checkpoint_seeds:
            raise ValueError("Unexpected checkpoint assignment")

        seeds = (None,)

    return tuple(
        Scenario(
            scenario_id=row["scenario_id"],
            cohort=cohort,
            condition=row["condition"],
            environment_seed=row["environment_seed"],
            x_m=float(offsets[OFFSET_FIELDS[0]]),
            y_m=float(offsets[OFFSET_FIELDS[1]]),
            yaw_rad=float(offsets[OFFSET_FIELDS[2]]),
            handoff_regime=regime,
            checkpoint_training_seed=seed,
        )
        for seed in seeds
    )


@dataclass(frozen=True)
class ResetReference:
    scenario_id: str
    integration_state_sha256: str
    physical_configuration_sha256: str
    observation_sha256: str
    robot_configuration_sha256: str
    actuator_context_sha256: str

    @classmethod
    def from_record(
        cls,
        row: dict[str, Any],
    ) -> ResetReference:
        reset = row["reset"]

        if (
            row["repeat_reset_exact"] is not True
            or reset["physics_step"] != 0
            or reset["can_query_policy"] is not True
            or reset["terminated"]
            or reset["truncated"]
            or reset["hold_required"]
        ):
            raise ValueError("Invalid frozen reset reference")

        return cls(
            scenario_id=row["scenario_id"],
            integration_state_sha256=reset["integration_state_sha256"],
            physical_configuration_sha256=reset["physical_configuration_sha256"],
            observation_sha256=reset["observation_sha256"],
            robot_configuration_sha256=reset["robot_configuration_sha256"],
            actuator_context_sha256=reset["actuator_context_sha256"],
        )

    def verify(
        self,
        scenario: Scenario,
        env: PandaInsertionEnv,
        boundary: ExecutionBoundary,
    ) -> None:
        """Reject a reset mismatch before any policy action executes."""

        if scenario.scenario_id != self.scenario_id:
            raise ValueError("Reset scenario identity mismatch")

        telemetry = boundary.telemetry
        current = telemetry.current

        if (
            telemetry.physics_step != 0
            or boundary.observation.physics_step != 0
            or boundary.decision.physics_step != 0
            or float(env.simulation.data.time) != 0.0
            or boundary.decision.finished
            or boundary.decision.hold_required
        ):
            raise ValueError("Expected active zero-step reset")

        observation = boundary.observation.as_array()

        if observation.shape != (33,) or observation.dtype != np.float32:
            raise ValueError("Reset observation shape or dtype mismatch")

        integration = integration_state(env)

        robot_configuration = np.concatenate(
            (
                np.asarray(current.joint_positions_rad),
                np.asarray(current.joint_velocities_rad_s),
                np.asarray(telemetry.transition.actuator_controls),
            )
        )

        physical_configuration = np.concatenate(
            (
                integration,
                np.asarray(current.receptacle_position_m),
                np.asarray(current.receptacle_rotation_world).ravel(),
                robot_configuration,
            )
        )

        comparisons = {
            "integration_state": (
                array_digest(integration),
                self.integration_state_sha256,
            ),
            "physical_configuration": (
                array_digest(physical_configuration),
                self.physical_configuration_sha256,
            ),
            "observation": (
                array_digest(observation, dtype="<f4"),
                self.observation_sha256,
            ),
            "robot_configuration": (
                array_digest(robot_configuration),
                self.robot_configuration_sha256,
            ),
            "actuator_context": (
                boundary.actuator_context.sha256,
                self.actuator_context_sha256,
            ),
        }

        for name, (actual, expected) in comparisons.items():
            if actual != expected:
                raise ValueError(f"Frozen reset fingerprint mismatch: {name}")


@dataclass(frozen=True)
class FrozenStudy:
    protocol_sha256: str
    supplement_sha256: str
    executions: tuple[Scenario, ...]
    reset_references: dict[str, ResetReference]
    checkpoints: dict[int, tuple[Path, str]]
    dataset_sha256: str

    def for_cohort(
        self,
        cohort: Cohort,
    ) -> tuple[Scenario, ...]:
        return tuple(scenario for scenario in self.executions if scenario.cohort is cohort)

    def verify_reset(
        self,
        scenario: Scenario,
        env: PandaInsertionEnv,
        boundary: ExecutionBoundary,
    ) -> None:
        if scenario not in self.executions:
            raise ValueError("Execution absent from frozen study")

        self.reset_references[scenario.scenario_id].verify(
            scenario,
            env,
            boundary,
        )


def load_frozen_study(
    protocol_root: Path,
    supplement_root: Path,
    reset_root: Path,
    *,
    repository_root: Path,
) -> FrozenStudy:
    """Verify immutable artifacts before expanding the study population."""

    protocol_path = protocol_root / "protocol.json"

    supplement_path = supplement_root / "protocol-supplement.json"

    reset_records_path = reset_root / "reset-records.json"

    verify_file(protocol_path, EXPECTED_PROTOCOL_SHA256)
    verify_file(supplement_path, EXPECTED_SUPPLEMENT_SHA256)
    verify_file(
        reset_records_path,
        EXPECTED_RESET_RECORDS_SHA256,
    )

    protocol = read_json(protocol_path)
    supplement = read_json(supplement_path)

    if (
        protocol["issue"] != 140
        or supplement["issue"] != 140
        or supplement["parent_protocol_sha256"] != EXPECTED_PROTOCOL_SHA256
    ):
        raise ValueError("Frozen protocol correspondence mismatch")

    for name, expected in supplement["source_sha256"].items():
        verify_file(repository_root / name, expected)

    verify_file(
        repository_root / "docs/week14_v2_contracts.json",
        protocol["contracts_file_sha256"],
    )

    scenarios_path = protocol_root / "primary-scenarios.json"

    verify_file(
        scenarios_path,
        protocol["scenario_manifests"]["primary_sha256"],
    )

    verify_file(
        protocol_root / "reserved-confirmatory-scenarios.json",
        protocol["scenario_manifests"]["reserved_confirmatory_sha256"],
    )

    rows = read_json(scenarios_path)

    if len(rows) != 180:
        raise ValueError("Unexpected physical scenario count")

    identities = {row["scenario_id"] for row in rows}

    if len(identities) != 180:
        raise ValueError("Duplicate physical scenario identity")

    executions = tuple(scenario for row in rows for scenario in expand_scenario(row))

    if len(executions) != 220:
        raise ValueError("Unexpected planned execution count")

    if len({item.execution_id for item in executions}) != 220:
        raise ValueError("Duplicate planned execution identity")

    counts = Counter(item.cohort for item in executions)

    if counts != {
        Cohort.INITIAL: 60,
        Cohort.CONTROLLED: 100,
        Cohort.HISTORICAL: 60,
    }:
        raise ValueError("Unexpected cohort counts")

    reset_rows = read_json(reset_records_path)

    if len(reset_rows) != 180:
        raise ValueError("Unexpected reset reference count")

    references = {row["scenario_id"]: ResetReference.from_record(row) for row in reset_rows}

    if set(references) != identities:
        raise ValueError("Reset reference identities disagree")

    manifest_by_id = {row["scenario_id"]: row for row in rows}

    for reset_row in reset_rows:
        original = manifest_by_id[reset_row["scenario_id"]]

        expected_offsets = [original["physical_offsets"][name] for name in OFFSET_FIELDS]

        if (
            reset_row["requested_offsets"] != expected_offsets
            or reset_row["environment_seed"] != original["environment_seed"]
            or reset_row["cohort"] != original["cohort"]
            or reset_row["condition"] != original["condition"]
        ):
            raise ValueError("Reset reference metadata mismatch")

    registry = protocol["historical_checkpoint_registry"]

    checkpoints: dict[int, tuple[Path, str]] = {}

    for item in registry["checkpoints"]:
        path = Path(item["checkpoint_path"])

        verify_file(path, item["sha256"])

        checkpoints[item["training_seed"]] = (
            path,
            item["sha256"],
        )

    if set(checkpoints) != {42, 43, 44}:
        raise ValueError("Historical checkpoint identities disagree")

    return FrozenStudy(
        protocol_sha256=EXPECTED_PROTOCOL_SHA256,
        supplement_sha256=EXPECTED_SUPPLEMENT_SHA256,
        executions=executions,
        reset_references=references,
        checkpoints=checkpoints,
        dataset_sha256=registry["historical_dataset_reference"],
    )
