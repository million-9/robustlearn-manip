"""Verify the controlled hyperparameter search design."""

from dataclasses import asdict

import pytest

from robustlearn.bc_hyperparameter_search import (
    SELECTED_REPRESENTATIONS,
    build_search_matrix,
    select_reference_runs,
)
from robustlearn.bc_multiseed import build_experiment_matrix


def test_search_matrix_size():
    matrix = build_search_matrix()

    assert len(matrix) == 18
    assert len({spec.run_id for spec in matrix}) == 18


def test_only_selected_representations_used():
    matrix = build_search_matrix()

    assert {
        spec.representation.name for spec in matrix
    } == set(SELECTED_REPRESENTATIONS)


@pytest.mark.parametrize(
    "representation",
    SELECTED_REPRESENTATIONS,
)
def test_complete_seed_and_setting_matrix(representation):
    matrix = build_search_matrix()

    rows = [
        spec for spec in matrix
        if spec.representation.name == representation
    ]

    assert len(rows) == 9

    expected = {
        (seed, rate, batch)
        for seed in (42, 43, 44)
        for rate, batch in (
            (1e-4, 256),
            (1e-3, 256),
            (3e-4, 128),
        )
    }

    actual = {
        (
            spec.training.seed,
            spec.training.learning_rate,
            spec.training.batch_size,
        )
        for spec in rows
    }

    assert actual == expected


def test_only_one_hyperparameter_changes():
    references = {
        (spec.representation.name, spec.training.seed): spec
        for spec in build_experiment_matrix()
    }

    for spec in build_search_matrix():
        reference = references[
            (spec.representation.name, spec.training.seed)
        ]

        assert spec.representation == reference.representation

        original = asdict(reference.training)
        current = asdict(spec.training)

        differences = {
            key for key in original
            if original[key] != current[key]
        }

        assert differences in (
            {"learning_rate"},
            {"batch_size"},
        )


def test_incomplete_training_rejected():
    with pytest.raises(ValueError, match="Incomplete representation"):
        select_reference_runs(
            {"completed_run_count": 20},
            {},
        )


def test_incomplete_development_rejected():
    with pytest.raises(ValueError, match="Incomplete development"):
        select_reference_runs(
            {"completed_run_count": 21},
            {"completed_evaluations": 263},
        )


def test_test_split_selection_rejected():
    with pytest.raises(ValueError, match="held-out test"):
        select_reference_runs(
            {
                "completed_run_count": 21,
                "test_split_used_for_selection": True,
            },
            {"completed_evaluations": 264},
        )


def test_held_out_development_rejected():
    with pytest.raises(ValueError, match="held-out data"):
        select_reference_runs(
            {
                "completed_run_count": 21,
                "test_split_used_for_selection": False,
            },
            {
                "completed_evaluations": 264,
                "held_out_test_used": True,
            },
        )
