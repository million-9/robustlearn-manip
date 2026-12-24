"""Verify or deterministically reproduce the frozen V2.0 release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robustlearn.v2_dataset_freeze import (
    EVIDENCE_FILES,
    build_frozen_release,
    snapshot_release,
    validate_frozen_release,
)

EXPECTED_RELEASE_SHA256 = "0f7b82aa886b7b57b85d09a6526ce782db3759d5a4242226035fd2950a095c26"

EXPECTED_DATASET_SHA256 = "ec1d909f057f5e2630c6acc054b2dbc6a6f3089700133c116b4194db8a9ed346"

EXPECTED_SPLIT_SHA256 = "4abb7186a699758f5b8024d75bb04e797f12e1419f2ad37d477af0d6194c9467"

EXPECTED_NORMALIZATION_SHA256 = "bedf575e95a1bf8135ef5b40d298a43e22a936a4ed4166e06d0710c8a7aeec03"

EXPECTED_PLAN_SHA256 = "f5168c9cbc532223c0254154514b706446e0759e64c0b5a9351374799cdc85f8"


def verify_release(root: Path) -> dict[str, object]:
    """Verify the canonical V2.0 release against trusted anchors."""

    return validate_frozen_release(
        root,
        expected_release_sha256=EXPECTED_RELEASE_SHA256,
        expected_dataset_sha256=EXPECTED_DATASET_SHA256,
        expected_split_sha256=EXPECTED_SPLIT_SHA256,
        expected_normalization_sha256=EXPECTED_NORMALIZATION_SHA256,
        expected_plan_sha256=EXPECTED_PLAN_SHA256,
    )


def reproduce_release(
    root: Path,
    output: Path,
) -> dict[str, object]:
    """Rebuild the final package without external simulation evidence."""

    if output.exists() or output.is_symlink():
        raise ValueError("Reproduction destination already exists")

    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Cannot reproduce inside the immutable dataset")

    verify_release(root)

    original = snapshot_release(root)

    evidence = {name: root / "evidence" / name for name in EVIDENCE_FILES}

    digest = build_frozen_release(
        root / "content",
        root / "normalization.json",
        evidence,
        output,
        expected_dataset_sha256=EXPECTED_DATASET_SHA256,
        expected_split_sha256=EXPECTED_SPLIT_SHA256,
        expected_normalization_sha256=EXPECTED_NORMALIZATION_SHA256,
        expected_plan_sha256=EXPECTED_PLAN_SHA256,
    )

    if digest != EXPECTED_RELEASE_SHA256:
        raise ValueError("Reproduced release fingerprint differs")

    report = verify_release(output)

    if snapshot_release(output) != original:
        raise ValueError("Reproduced release files differ")

    if snapshot_release(root) != original:
        raise ValueError("Original release modified")

    report["byte_identical_reproduced_files"] = len(original)
    report["release_reproduction_passed"] = True
    report["new_simulation_episodes"] = 0

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/v2.0"),
    )

    parser.add_argument(
        "--reproduce-output",
        type=Path,
        default=None,
        help="Create a separately verified byte-identical release.",
    )

    args = parser.parse_args()

    if args.reproduce_output is None:
        report = verify_release(args.dataset_root)
    else:
        report = reproduce_release(
            args.dataset_root,
            args.reproduce_output,
        )

    print(json.dumps(report, indent=2, sort_keys=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
