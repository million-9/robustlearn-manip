"""Tests for held-out benchmark storage, identity and reporting."""

import gzip
import json

import pytest

from robustlearn.bc_robustness_benchmark import (
    canonical_bytes,
    evaluation_identity,
    payload_digest,
    randomization_from_scenario,
    read_trace,
    wilson_interval,
    write_trace,
)


def test_compressed_trace_round_trip(tmp_path):
    path = tmp_path / "episode.json.gz"

    payload = {
        "identity": {"seed": 127100},
        "rollout": {
            "physics_trace": [
                {"time_s": 0.002, "force_n": 0.1},
                {"time_s": 0.004, "force_n": 0.2},
            ],
            "success": True,
        },
    }

    write_trace(path, payload)

    assert read_trace(path) == payload
    assert path.is_file()


def test_existing_trace_cannot_be_overwritten(tmp_path):
    path = tmp_path / "episode.json.gz"

    write_trace(path, {"value": 1})

    with pytest.raises(FileExistsError):
        write_trace(path, {"value": 2})

    assert read_trace(path) == {"value": 1}


def test_truncated_trace_is_rejected(tmp_path):
    path = tmp_path / "episode.json.gz"

    write_trace(path, {"value": 1})

    path.write_bytes(path.read_bytes()[:12])

    with pytest.raises((EOFError, OSError)):
        read_trace(path)


def test_content_fingerprint_detects_changes(tmp_path):
    path = tmp_path / "episode.json.gz"

    write_trace(path, {"value": 1})

    envelope = json.loads(
        gzip.decompress(path.read_bytes())
    )

    envelope["payload"]["value"] = 2

    path.write_bytes(
        gzip.compress(canonical_bytes(envelope))
    )

    with pytest.raises(ValueError, match="fingerprint"):
        read_trace(path)


def test_canonical_hash_ignores_dictionary_order():
    assert payload_digest({"a": 1, "b": 2}) == (
        payload_digest({"b": 2, "a": 1})
    )


def test_nonfinite_payload_is_rejected():
    with pytest.raises(ValueError):
        canonical_bytes({"value": float("nan")})


def test_storage_is_deterministic(tmp_path):
    first = tmp_path / "first.json.gz"
    second = tmp_path / "second.json.gz"

    write_trace(first, {"value": 1})
    write_trace(second, {"value": 1})

    assert first.read_bytes() == second.read_bytes()


def test_wilson_interval_perfect_success():
    low, high = wilson_interval(200, 200)

    assert low == pytest.approx(0.9811547, abs=1e-6)
    assert high == pytest.approx(1.0)


def test_wilson_interval_zero_success():
    low, high = wilson_interval(0, 200)

    assert low == pytest.approx(0.0)
    assert high == pytest.approx(0.0188453, abs=1e-6)


@pytest.mark.parametrize(
    "successes,episodes",
    [(0, 0), (-1, 200), (201, 200)],
)
def test_invalid_interval_counts(successes, episodes):
    with pytest.raises(ValueError):
        wilson_interval(successes, episodes)


def test_evaluation_identity():
    candidate = {
        "candidate_id": "P6_H0_seed_42",
        "representation": "P6_H0",
        "training_seed": 42,
        "checkpoint_sha256": "a" * 64,
    }

    scenario = {
        "scenario_id": "xy_025__seed-127100",
        "condition": "xy_025",
        "seed": 127100,
    }

    identity = evaluation_identity(candidate, scenario)

    assert identity["evaluation_id"] == (
        "P6_H0_seed_42__xy_025__seed-127100"
    )

    assert identity["training_seed"] == 42
    assert identity["evaluation_seed"] == 127100


def test_randomization_configuration_round_trip():
    original = {
        "enabled": True,
        "receptacle_x_offset_m": {
            "low": -0.002,
            "high": 0.002,
        },
        "receptacle_y_offset_m": {
            "low": -0.002,
            "high": 0.002,
        },
        "receptacle_yaw_offset_rad": {
            "low": 0.0,
            "high": 0.0,
        },
    }

    restored = randomization_from_scenario({
        "randomization": original,
    })

    assert restored.to_dict() == original
