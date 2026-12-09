"""Validate the multi-seed experiment design and aggregation."""

from dataclasses import asdict

import pytest

from robustlearn.bc_multiseed import (
    aggregate_training_results,
    build_experiment_matrix,
    save_json,
    sha256_file,
)


def test_complete_experiment_matrix():
    matrix = build_experiment_matrix()

    assert len(matrix) == 21
    assert len({spec.run_id for spec in matrix}) == 21

    representations = {
        spec.representation.name
        for spec in matrix
    }

    assert len(representations) == 7

    for representation in representations:
        seeds = {
            spec.training.seed
            for spec in matrix
            if spec.representation.name == representation
        }

        assert seeds == {42, 43, 44}


def test_controlled_training_hyperparameters():
    matrix = build_experiment_matrix()

    reference = asdict(matrix[0].training)
    reference.pop("seed")

    for spec in matrix:
        config = asdict(spec.training)
        config.pop("seed")

        assert config == reference
        assert config["max_epochs"] == 50
        assert config["learning_rate"] == 3e-4
        assert config["batch_size"] == 256


@pytest.mark.parametrize(
    "seeds",
    [
        (),
        (42,),
        (42, 43),
        (42, 42, 43),
        (-1, 42, 43),
        (True, 42, 43),
    ],
)
def test_invalid_training_seeds(seeds):
    with pytest.raises(ValueError):
        build_experiment_matrix(seeds)


def test_invalid_epoch_budget():
    with pytest.raises(ValueError):
        build_experiment_matrix(max_epochs=0)


def make_record(spec, mae, rmse):
    return {
        "experiment": asdict(spec),
        "validation_metrics": {
            "mae_rad": mae,
            "rmse_rad": rmse,
            "max_absolute_error_rad": 0.01,
        },
        "best_validation_loss": 0.1,
        "best_epoch": 10,
    }


def test_aggregate_across_training_seeds():
    matrix = build_experiment_matrix()

    rows = [
        make_record(spec, error, error * 2)
        for spec, error in zip(
            matrix[:3],
            [0.001, 0.002, 0.003],
            strict=True,
        )
    ]

    aggregates = aggregate_training_results(rows)

    assert len(aggregates) == 1

    result = aggregates[0]

    assert result["run_count"] == 3
    assert result["training_seeds"] == [42, 43, 44]

    assert result["mean_validation_mae_rad"] == pytest.approx(
        0.002
    )

    assert result["std_validation_mae_rad"] == pytest.approx(
        0.001
    )

    assert result["mean_validation_rmse_rad"] == pytest.approx(
        0.004
    )


def test_aggregation_rejects_duplicate_seed():
    spec = build_experiment_matrix()[0]
    row = make_record(spec, 0.001, 0.002)

    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_training_results([row, row])


def test_representation_groups_remain_separate():
    matrix = build_experiment_matrix()

    rows = [
        make_record(matrix[0], 0.002, 0.004),
        make_record(matrix[3], 0.001, 0.002),
    ]

    aggregates = aggregate_training_results(rows)

    assert len(aggregates) == 2

    assert (
        aggregates[0]["representation"]
        == "P1_robust_normalization"
    )

    assert aggregates[0]["std_validation_mae_rad"] is None


def test_strict_json_and_fingerprint(tmp_path):
    destination = tmp_path / "summary.json"

    save_json(destination, {"value": 1.0})
    first = sha256_file(destination)

    save_json(destination, {"value": 1.0})
    assert sha256_file(destination) == first

    with pytest.raises(ValueError):
        save_json(destination, {"value": float("nan")})

    assert sha256_file(destination) == first
