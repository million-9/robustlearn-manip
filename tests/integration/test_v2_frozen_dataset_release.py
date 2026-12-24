"""Standalone verification of the committed V2.0 dataset."""

import json
from pathlib import Path

from tools.verify_v2_dataset_release import (
    EXPECTED_RELEASE_SHA256,
    verify_release,
)


def test_frozen_v2_release_standalone() -> None:
    root = Path(__file__).resolve().parents[2] / "datasets" / "v2.0"

    report = verify_release(root)

    assert report["release_sha256"] == EXPECTED_RELEASE_SHA256
    assert report["dataset_accepted"] is True
    assert report["release_integrity_passed"] is True
    assert report["episode_count"] == 350
    assert report["admitted_candidate_count"] == 22569
    assert report["verified_files"] == 369
    assert report["verified_original_content_files"] == 356

    assert report["external_raw_simulation_files_required"] is False
    assert report["model_training_authorized"] is False

    assert report["acceptance_scope"] == "supported_simulation_domains_only"


def test_historical_and_v2_release_coexistence() -> None:
    root = Path(__file__).resolve().parents[2] / "datasets"

    historical = json.loads((root / "v0.1" / "dataset_manifest.json").read_text(encoding="utf-8"))

    current = json.loads((root / "v2.0" / "dataset_manifest.json").read_text(encoding="utf-8"))

    assert historical["dataset_version"] == "v0.1"

    assert historical["dataset_sha256"] == (
        "eb28d409db76e18c6a8e6f6f0ccb49429f0271d4bf8a6f16881637ae0dd5db3f"
    )

    assert current["dataset_version"] == "v2.0"
    assert current["release_sha256"] == EXPECTED_RELEASE_SHA256
    assert current["observation_dimension"] == 33
    assert current["action_dimension"] == 7
    assert current["normalization_fit_split"] == "train"

    assert current["source_candidate_acceptance_flags_modified"] is False
    assert current["learner_generalization_established"] is False
    assert current["hardware_validation_established"] is False
