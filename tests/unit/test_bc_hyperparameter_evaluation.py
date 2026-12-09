"""Test hyperparameter grouping and reference preservation."""

import pytest

from robustlearn.bc_hyperparameter_evaluation import group_record


@pytest.mark.parametrize("setting", ["H0", "H1", "H2", "H3"])
def test_group_identity(setting):
    original = {
        "representation": "P6_residual_position_only",
        "training_seed": 42,
        "success": True,
    }

    result = group_record(original, setting)

    assert result["representation"] == (
        f"P6_residual_position_only__{setting}"
    )

    assert result["base_representation"] == (
        "P6_residual_position_only"
    )

    assert result["hyperparameter_setting"] == setting
    assert result["training_seed"] == 42
    assert result["success"] is True


def test_original_record_unchanged():
    original = {
        "representation": "P4_residual",
        "training_seed": 43,
    }

    snapshot = original.copy()

    group_record(original, "H0")

    assert original == snapshot


def test_invalid_setting_rejected():
    with pytest.raises(ValueError, match="setting"):
        group_record({"representation": "P6"}, "H9")
