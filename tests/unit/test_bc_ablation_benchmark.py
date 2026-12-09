"""Verify strict canonical JSON comparison for BC experiments."""

from dataclasses import asdict

import pytest

from robustlearn.bc_ablation import BCAblationConfig
from robustlearn.bc_ablation_benchmark import canonicalize


def test_tuple_and_list_serialization_equivalence():
    original = {
        "variant": {
            "observation_std_floor": [0.001] * 23,
        },
    }

    repeated = {
        "variant": {
            "observation_std_floor": (0.001,) * 23,
        },
    }

    assert original != repeated
    assert canonicalize(original) == canonicalize(repeated)


def test_displacement_configuration_serialization():
    config = BCAblationConfig(
        name="displacement",
        max_target_displacement_rad=(0.001,) * 7,
    )

    result = canonicalize(asdict(config))

    assert result["max_target_displacement_rad"] == [0.001] * 7


def test_numeric_differences_remain_detectable():
    original = {"trajectory": [0.1, 0.2, 0.3]}
    changed = {"trajectory": [0.1, 0.2, 0.30000001]}

    assert canonicalize(original) != canonicalize(changed)


def test_configuration_differences_remain_detectable():
    original = {"variant": {"observation_clip": 5.0}}
    changed = {"variant": {"observation_clip": 10.0}}

    assert canonicalize(original) != canonicalize(changed)


def test_missing_fields_remain_detectable():
    original = {"variant": {"clip": None}}
    changed = {"variant": {}}

    assert canonicalize(original) != canonicalize(changed)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_values_rejected(value):
    with pytest.raises(ValueError):
        canonicalize({"value": value})
