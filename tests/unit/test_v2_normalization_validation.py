"""Adversarial and positive normalization artifact regression tests."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robustlearn.v2_bc_dataset import (
    SampleIdentity,
    V2SplitSamples,
    _fit_training_samples,
)
from robustlearn.v2_normalization_validation import (
    NormalizationValidationError,
    _expected_metadata,
    _verify_record,
    load_verified_normalization,
)


def make_population() -> V2SplitSamples:
    observations = np.stack(
        [
            np.zeros(33, dtype=np.float32),
            np.ones(33, dtype=np.float32),
            np.full(33, 2.0, dtype=np.float32),
        ]
    )

    actions = np.stack(
        [
            np.zeros(7, dtype=np.float64),
            np.full(7, 0.01, dtype=np.float64),
            np.full(7, 0.02, dtype=np.float64),
        ]
    )

    return V2SplitSamples(
        split="train",
        dataset_sha256="a" * 64,
        split_sha256="b" * 64,
        episode_ids=("fixture-episode",),
        identities=tuple(
            SampleIdentity(
                scenario_id="fixture-episode",
                candidate_index=index,
                candidate_sha256=f"{index + 1:064x}",
                expert_phase="align",
                interval_index=index,
                decision_physics_step=index * 80,
            )
            for index in range(3)
        ),
        observations=observations,
        residual_actions_rad=actions,
    )


def make_record(samples: V2SplitSamples) -> dict[str, Any]:
    payload = _expected_metadata(samples)

    payload["parameters"] = asdict(_fit_training_samples(samples))

    result: dict[str, Any] = json.loads(json.dumps(payload))

    return result


def test_valid_normalization_record() -> None:
    samples = make_population()

    verified = _verify_record(
        make_record(samples),
        samples,
    )

    assert verified == _fit_training_samples(samples)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset_version", "v0.1"),
        ("dataset_sha256", "c" * 64),
        ("split_sha256", "c" * 64),
        ("demonstration_contract_sha256", "c" * 64),
        ("fit_split", "validation"),
        ("fit_split", "test"),
        ("training_episode_count", 2),
        ("training_sample_count", 4),
        ("training_episode_identity_sha256", "c" * 64),
        ("training_sample_identity_sha256", "c" * 64),
        ("observation_dimension", 32),
        ("action_dimension", 6),
        ("observation_dtype", "float64"),
        ("physical_action_dtype", "float32"),
        ("action_mode", "absolute"),
        ("standard_deviation_ddof", 1),
        ("standard_deviation_ddof", False),
        ("validation_samples_used", 1),
        ("test_samples_used", 1),
        ("implicit_clipping", True),
        ("dataset_accepted", True),
        ("normalization_fitted", False),
        ("zero_variance_policy", "epsilon"),
    ],
)
def test_corrupt_metadata_rejected(
    field: str,
    value: object,
) -> None:
    samples = make_population()
    payload = make_record(samples)
    payload[field] = value

    with pytest.raises(
        NormalizationValidationError,
        match="metadata mismatch",
    ):
        _verify_record(payload, samples)


@pytest.mark.parametrize(
    "field",
    [
        "observation_mean",
        "observation_std",
        "action_mean_rad",
        "action_std_rad",
    ],
)
def test_rehashed_false_statistics_rejected(
    field: str,
) -> None:
    samples = make_population()
    payload = make_record(samples)

    payload["parameters"][field][0] += 0.001

    with pytest.raises(
        NormalizationValidationError,
        match="Training statistics mismatch",
    ):
        _verify_record(payload, samples)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), -float("inf"), "0.1", True],
)
def test_invalid_parameter_rejected(value: object) -> None:
    samples = make_population()
    payload = make_record(samples)

    payload["parameters"]["observation_mean"][0] = value

    with pytest.raises(
        NormalizationValidationError,
        match="Invalid finite float parameter",
    ):
        _verify_record(payload, samples)


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_invalid_scale_rejected(scale: float) -> None:
    samples = make_population()
    payload = make_record(samples)

    payload["parameters"]["action_std_rad"][0] = scale

    with pytest.raises(ValueError, match="normalization scale"):
        _verify_record(payload, samples)


def test_wrong_parameter_dimension() -> None:
    samples = make_population()
    payload = make_record(samples)

    payload["parameters"]["observation_mean"].pop()

    with pytest.raises(
        NormalizationValidationError,
        match="parameter dimension",
    ):
        _verify_record(payload, samples)


def test_unexpected_record_field() -> None:
    samples = make_population()
    payload = make_record(samples)
    payload["unknown"] = True

    with pytest.raises(
        NormalizationValidationError,
        match="artifact fields",
    ):
        _verify_record(payload, samples)


def test_missing_parameter_field() -> None:
    samples = make_population()
    payload = make_record(samples)

    del payload["parameters"]["observation_std"]

    with pytest.raises(
        NormalizationValidationError,
        match="parameter fields",
    ):
        _verify_record(payload, samples)


def test_external_anchor_rejected(tmp_path: Path) -> None:
    path = tmp_path / "normalization.json"
    path.write_text("{}")

    with pytest.raises(
        NormalizationValidationError,
        match="External normalization fingerprint mismatch",
    ):
        load_verified_normalization(
            tmp_path,
            path,
            expected_dataset_sha256="a" * 64,
            expected_split_sha256="b" * 64,
            expected_normalization_sha256="c" * 64,
        )


def test_symbolic_link_rejected(tmp_path: Path) -> None:
    path = tmp_path / "normalization.json"
    path.write_text("{}")

    link = tmp_path / "linked-normalization.json"
    link.symlink_to(path)

    with pytest.raises(
        NormalizationValidationError,
        match="artifact path",
    ):
        load_verified_normalization(
            tmp_path,
            link,
            expected_dataset_sha256="a" * 64,
            expected_split_sha256="b" * 64,
            expected_normalization_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
