"""Descriptive physical metrics for prospective recovery validation."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from robustlearn.prospective_recovery import load_amplification
from robustlearn.prospective_recovery_runner import Outcome


def finite_number(value: Any) -> float:
    if type(value) not in (int, float):
        raise ValueError("Invalid physical measurement type")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError("Nonfinite physical measurement")

    return result


def nonnegative_number(value: Any) -> float:
    result = finite_number(value)

    if result < 0:
        raise ValueError("Negative physical magnitude")

    return result


def nonnegative_integer(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Invalid physical step count")

    return value


@dataclass(frozen=True)
class Distribution:
    count: int
    missing: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    median: float | None


def describe(
    values: Sequence[float | None],
) -> Distribution:
    observed = [finite_number(value) for value in values if value is not None]

    if not observed:
        return Distribution(
            count=0,
            missing=len(values),
            minimum=None,
            maximum=None,
            mean=None,
            median=None,
        )

    return Distribution(
        count=len(observed),
        missing=len(values) - len(observed),
        minimum=min(observed),
        maximum=max(observed),
        mean=math.fsum(observed) / len(observed),
        median=median(observed),
    )


@dataclass(frozen=True)
class PhysicalMetrics:
    execution_id: str
    scenario_id: str
    cohort: str
    condition: str
    handoff_regime: str | None
    checkpoint_training_seed: int | None
    outcome: str
    reason: str
    termination_reason: str | None
    screening_eligible: bool | None
    screening_reasons: tuple[str, ...]
    has_handoff: bool
    recovery_observed: bool
    recovery_trace_complete: bool
    generation_steps: int
    recovery_steps: int
    handoff_step: int | None
    remaining_episode_steps: int | None
    handoff_depth_m: float | None
    handoff_lateral_error_m: float | None
    handoff_orientation_error_rad: float | None
    handoff_linear_speed_m_s: float | None
    handoff_angular_speed_rad_s: float | None
    handoff_tracking_error_rad: float | None
    handoff_wrist_force_n: float | None
    handoff_peg_normal_load_n: float | None
    handoff_loaded_peg_contact: bool | None
    generation_peak_wrist_force_n: float | None
    generation_peak_peg_normal_load_n: float | None
    recovery_peak_wrist_force_n: float | None
    recovery_peak_peg_normal_load_n: float | None
    recovery_peak_unintended_normal_load_n: float | None
    recovery_peak_tracking_error_rad: float | None
    recovery_peak_linear_speed_m_s: float | None
    recovery_peak_angular_speed_rad_s: float | None
    recovery_minimum_depth_m: float | None
    recovery_maximum_depth_m: float | None
    wrist_force_increase_n: float | None
    wrist_force_amplification_ratio: float | None
    peg_normal_load_increase_n: float | None
    peg_normal_load_amplification_ratio: float | None
    final_depth_m: float | None
    final_lateral_error_m: float | None
    final_orientation_error_rad: float | None
    final_wrist_force_n: float | None
    final_peg_normal_load_n: float | None


def optional_number(
    row: dict[str, Any] | None,
    field: str,
    *,
    signed: bool = False,
) -> float | None:
    if row is None:
        return None

    value = row[field]

    if value is None:
        return None

    if signed:
        return finite_number(value)

    return nonnegative_number(value)


def extract_physical_metrics(
    execution_id: str,
    payload: dict[str, Any],
) -> PhysicalMetrics:
    """Extract observed evidence without inventing unexecuted recovery."""

    scenario = payload["scenario"]

    outcome = Outcome(payload["outcome"])

    handoff_record = payload["handoff"]

    handoff = None if handoff_record is None else handoff_record["measurement"]

    generation = payload["generation_accounting"]
    recovery = payload["recovery_accounting"]

    generation_steps = nonnegative_integer(generation["captured_steps"])

    recovery_steps = 0 if recovery is None else nonnegative_integer(recovery["captured_steps"])

    if recovery_steps and handoff is None:
        raise ValueError("Recovery physics without handoff")

    recovery_observed = recovery_steps > 0

    if payload["screening_eligible"] is False and recovery_observed:
        raise ValueError("Excluded recovery advanced physics")

    handoff_step = None if handoff is None else nonnegative_integer(handoff["physics_step"])

    remaining = (
        None
        if handoff_record is None
        else nonnegative_integer(handoff_record["remaining_episode_steps"])
    )

    if handoff_step is not None:
        if handoff_step != generation_steps:
            raise ValueError("Handoff and generation step mismatch")

        if remaining != 12000 - handoff_step:
            raise ValueError("Handoff horizon mismatch")

        if recovery_steps > remaining:
            raise ValueError("Recovery exceeded remaining horizon")

    recovery_complete = (
        recovery_observed
        and recovery is not None
        and payload["pending_interval_start_step"] is None
        and not recovery["errors"]
        and not recovery["integrity_violations"]
        and recovery["uncaptured_physics_steps"] == 0
        and recovery["uncaptured_attempts"] == 0
        and recovery["accounting_uncertain_attempts"] == 0
        and recovery["attempted_steps"]
        == recovery["observed_completed_steps"]
        == recovery["captured_steps"]
        and outcome
        not in {
            Outcome.INTERRUPTED,
            Outcome.EXECUTION_ERROR,
            Outcome.INTEGRITY_FAILURE,
        }
    )

    generation_peaks = payload["generation_peaks"]

    # A handoff-only peak is not an observed recovery peak.
    recovery_peaks = payload["recovery_peaks"] if recovery_observed else None

    final = payload["final_measurement"]

    wrist_handoff = optional_number(
        handoff,
        "wrist_force_n",
    )

    normal_handoff = optional_number(
        handoff,
        "peg_normal_load_n",
    )

    wrist_peak = optional_number(
        recovery_peaks,
        "peak_wrist_force_n",
    )

    normal_peak = optional_number(
        recovery_peaks,
        "peak_peg_normal_load_n",
    )

    wrist_increase = None
    wrist_ratio = None

    normal_increase = None
    normal_ratio = None

    if recovery_observed:
        if (
            wrist_handoff is None
            or normal_handoff is None
            or wrist_peak is None
            or normal_peak is None
        ):
            raise ValueError("Missing recovery load evidence")

        if wrist_peak < wrist_handoff:
            raise ValueError("Wrist peak excludes handoff")

        if normal_peak < normal_handoff:
            raise ValueError("Normal load peak excludes handoff")

        assert recovery_peaks is not None

        if recovery_peaks["samples"] != recovery_steps + 1:
            raise ValueError("Recovery peak sample count mismatch")

        wrist = load_amplification(
            wrist_handoff,
            wrist_peak,
        )

        normal = load_amplification(
            normal_handoff,
            normal_peak,
        )

        if wrist is None or normal is None:
            raise ValueError("Missing recovery amplification evidence")

        wrist_increase = wrist.absolute_increase_n
        wrist_ratio = wrist.ratio

        normal_increase = normal.absolute_increase_n
        normal_ratio = normal.ratio

    return PhysicalMetrics(
        execution_id=execution_id,
        scenario_id=scenario["scenario_id"],
        cohort=scenario["cohort"],
        condition=scenario["condition"],
        handoff_regime=scenario["handoff_regime"],
        checkpoint_training_seed=scenario["checkpoint_training_seed"],
        outcome=outcome.value,
        reason=payload["reason"],
        termination_reason=payload["termination_reason"],
        screening_eligible=payload["screening_eligible"],
        screening_reasons=tuple(payload["screening_reasons"]),
        has_handoff=handoff is not None,
        recovery_observed=recovery_observed,
        recovery_trace_complete=recovery_complete,
        generation_steps=generation_steps,
        recovery_steps=recovery_steps,
        handoff_step=handoff_step,
        remaining_episode_steps=remaining,
        handoff_depth_m=optional_number(handoff, "depth_m", signed=True),
        handoff_lateral_error_m=optional_number(handoff, "lateral_error_m"),
        handoff_orientation_error_rad=optional_number(handoff, "orientation_error_rad"),
        handoff_linear_speed_m_s=optional_number(handoff, "linear_speed_m_s"),
        handoff_angular_speed_rad_s=optional_number(handoff, "angular_speed_rad_s"),
        handoff_tracking_error_rad=optional_number(handoff, "tracking_error_rad"),
        handoff_wrist_force_n=wrist_handoff,
        handoff_peg_normal_load_n=normal_handoff,
        handoff_loaded_peg_contact=(None if handoff is None else handoff["loaded_peg_contact"]),
        generation_peak_wrist_force_n=optional_number(generation_peaks, "peak_wrist_force_n"),
        generation_peak_peg_normal_load_n=optional_number(
            generation_peaks, "peak_peg_normal_load_n"
        ),
        recovery_peak_wrist_force_n=wrist_peak,
        recovery_peak_peg_normal_load_n=normal_peak,
        recovery_peak_unintended_normal_load_n=optional_number(
            recovery_peaks, "peak_unintended_normal_load_n"
        ),
        recovery_peak_tracking_error_rad=optional_number(recovery_peaks, "peak_tracking_error_rad"),
        recovery_peak_linear_speed_m_s=optional_number(recovery_peaks, "peak_linear_speed_m_s"),
        recovery_peak_angular_speed_rad_s=optional_number(
            recovery_peaks, "peak_angular_speed_rad_s"
        ),
        recovery_minimum_depth_m=optional_number(recovery_peaks, "minimum_depth_m", signed=True),
        recovery_maximum_depth_m=optional_number(recovery_peaks, "maximum_depth_m", signed=True),
        wrist_force_increase_n=wrist_increase,
        wrist_force_amplification_ratio=wrist_ratio,
        peg_normal_load_increase_n=normal_increase,
        peg_normal_load_amplification_ratio=normal_ratio,
        final_depth_m=optional_number(final, "depth_m", signed=True),
        final_lateral_error_m=optional_number(final, "lateral_error_m"),
        final_orientation_error_rad=optional_number(final, "orientation_error_rad"),
        final_wrist_force_n=optional_number(final, "wrist_force_n"),
        final_peg_normal_load_n=optional_number(final, "peg_normal_load_n"),
    )


DISTRIBUTION_FIELDS = (
    "handoff_depth_m",
    "handoff_lateral_error_m",
    "handoff_orientation_error_rad",
    "handoff_linear_speed_m_s",
    "handoff_angular_speed_rad_s",
    "handoff_tracking_error_rad",
    "handoff_wrist_force_n",
    "handoff_peg_normal_load_n",
    "remaining_episode_steps",
    "generation_peak_wrist_force_n",
    "generation_peak_peg_normal_load_n",
    "recovery_peak_wrist_force_n",
    "recovery_peak_peg_normal_load_n",
    "recovery_peak_unintended_normal_load_n",
    "recovery_peak_tracking_error_rad",
    "recovery_peak_linear_speed_m_s",
    "recovery_peak_angular_speed_rad_s",
    "recovery_minimum_depth_m",
    "recovery_maximum_depth_m",
    "wrist_force_increase_n",
    "wrist_force_amplification_ratio",
    "peg_normal_load_increase_n",
    "peg_normal_load_amplification_ratio",
    "final_depth_m",
    "final_lateral_error_m",
    "final_orientation_error_rad",
    "final_wrist_force_n",
    "final_peg_normal_load_n",
)


@dataclass(frozen=True)
class PhysicalGroupSummary:
    finalized_executions: int
    handoffs: int
    loaded_handoffs: int
    unloaded_handoffs: int
    observed_recoveries: int
    complete_recovery_traces: int
    incomplete_recovery_traces: int
    outcomes: dict[str, int]
    termination_reasons: dict[str, int]
    screening_reasons: dict[str, int]
    distributions: dict[str, Distribution]


def summarize_physical_group(
    rows: Sequence[PhysicalMetrics],
) -> PhysicalGroupSummary:
    identities = [row.execution_id for row in rows]

    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate physical metric identity")

    return PhysicalGroupSummary(
        finalized_executions=len(rows),
        handoffs=sum(row.has_handoff for row in rows),
        loaded_handoffs=sum(row.handoff_loaded_peg_contact is True for row in rows),
        unloaded_handoffs=sum(row.handoff_loaded_peg_contact is False for row in rows),
        observed_recoveries=sum(row.recovery_observed for row in rows),
        complete_recovery_traces=sum(row.recovery_trace_complete for row in rows),
        incomplete_recovery_traces=sum(
            row.recovery_observed and not row.recovery_trace_complete for row in rows
        ),
        outcomes=dict(sorted(Counter(row.outcome for row in rows).items())),
        termination_reasons=dict(
            sorted(
                Counter(
                    row.termination_reason for row in rows if row.termination_reason is not None
                ).items()
            )
        ),
        screening_reasons=dict(
            sorted(Counter(reason for row in rows for reason in row.screening_reasons).items())
        ),
        distributions={
            field: describe([getattr(row, field) for row in rows]) for field in DISTRIBUTION_FIELDS
        },
    )


def summarize_physical_groups(
    rows: Sequence[PhysicalMetrics],
) -> dict[str, PhysicalGroupSummary]:
    """Report separate cohorts, regimes and outcome-conditioned evidence."""

    groups: dict[str, list[PhysicalMetrics]] = {
        "overall_descriptive_only": list(rows),
    }

    for row in rows:
        cohort = f"cohort/{row.cohort}"

        keys = [
            cohort,
            f"{cohort}/condition/{row.condition}",
            f"{cohort}/outcome/{row.outcome}",
        ]

        if row.handoff_regime is not None:
            regime = f"{cohort}/regime/{row.handoff_regime}"

            keys.extend(
                [
                    regime,
                    f"{regime}/outcome/{row.outcome}",
                ]
            )

        if row.checkpoint_training_seed is not None:
            keys.append(f"{cohort}/checkpoint/{row.checkpoint_training_seed}")

        for key in keys:
            groups.setdefault(key, []).append(row)

    return {key: summarize_physical_group(values) for key, values in sorted(groups.items())}
