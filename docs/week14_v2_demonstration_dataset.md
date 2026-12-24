# Week 14 — Frozen V2.0 demonstration dataset

## Scope

Issue #141 establishes a separately versioned demonstration dataset
for the finalized V2 45 mm insertion task.

The release is locally accepted for the declared simulation collection
domains. It does not establish learned-policy generalization,
hardware safety, or loaded-contact recovery capability.

Final model training and DAgger aggregation are outside Issue #141.

## Collection summary

| Metric | Value |
|---|---:|
| Official production attempts | 350 |
| Strict expert successes | 350 |
| Independently reverified episodes | 350 |
| Demonstration candidates | 22,569 |
| Unique physical reset configurations | 350 |
| Independently reconciled physics steps | 1,894,648 |
| Collection wall time | 17 min 3.91 s |
| Parallel collection workers | 6 |
| Automatic collection retries | Disabled |
| Automatic collection resume | Disabled |

The 350/350 success result describes the scripted expert under the
authorized, bounded production population. It is not a measured
success rate for a learned policy.

The original 24 pilot episodes were used for qualification and are
excluded from the released production dataset.

## Predeclared collection coverage

| Domain | Official successes | Minimum required |
|---|---:|---:|
| Near-nominal translation | 50 | 40 |
| Moderate translation | 50 | 40 |
| Challenging translation | 50 | 40 |
| Rotation | 50 | 40 |
| Moderate combined | 50 | 40 |
| Challenging combined | 50 | 40 |
| Unloaded approach recovery | 50 | 40 |

The unloaded-recovery population contains the following underlying
perturbation conditions.

| Condition | Successes | Minimum required |
|---|---:|---:|
| Near-nominal translation | 9 | 5 |
| Moderate translation | 9 | 5 |
| Challenging translation | 8 | 5 |
| Rotation | 8 | 5 |
| Moderate combined | 8 | 5 |
| Challenging combined | 8 | 5 |

Exact historical nominal configurations remain excluded to preserve
the previously protected evaluation populations. Fresh near-nominal
configurations are represented.

Loaded-contact recovery is not included in the supported training scope.

## Data representation

- Dataset version: v2.0
- Export schema: v2_dataset_export_1
- Source candidate schema: v2_demonstration_schema_1
- Release schema: v2_dataset_release_1
- Observation contract: v2_o33_2
- Observation dimension: 33
- Canonical observation dtype: float32
- Action dimension: seven arm joints
- Physical action dtype: float64
- Action representation: measured-position residual joint target
- Physics time step: 0.002 seconds
- Policy interval: 80 physics steps, or 0.16 seconds

Residual actions reference measured joint positions, not the
previous commanded target. Requested physical targets, actual
execution evidence and candidate identities have distinct semantics.

No observation reordering, action clipping, temporal resampling,
terminal-hold labels or generator-command labels are introduced
during export.

## Physical diagnostics

Independent scientific verification reported:

- Final insertion depth: approximately 45.367–45.373 mm.
- Reconstructed final dwell: 80 physics steps in every episode.
- Final orientation error: approximately 2.37–5.82 microradians.
- Peak recorded wrist force: approximately 0.5882 N.
- No observed loaded peg contact.
- No observed unintended loaded-contact samples.

These observations apply only to the investigated simulation
population and are not hardware safety guarantees.

## Episode-level splitting

| Split | Episodes | Expert decision samples |
|---|---:|---:|
| Train | 245 | 15,779 |
| Validation | 53 | 3,425 |
| Test | 52 | 3,365 |
| Total | 350 | 22,569 |

The deterministic assignment was declared before dataset fitting.

Whole episodes are assigned using a salted SHA-256 scenario ordering
with stratification by domain and unloaded-recovery condition.

The original physical isolation contract uses translation tolerances
of 1e-9 m and wrapped rotation tolerance of 1e-9 rad.

The release passed checks for cross-split scenario identity,
environment seed, candidate identity and physical configuration
overlap. Isolation from 1,361 protected evaluation scenario
identities and all 24 pilot scenarios was also checked.

Physically similar but distinct configurations remain present
across splits. The split supports held-out within-distribution
evaluation, not a claim of out-of-distribution generalization.

## Expert phase distribution

| Expert phase | Samples | Fraction |
|---|---:|---:|
| Orient | 985 | 4.36% |
| Align | 534 | 2.37% |
| Insert | 21,050 | 93.27% |

The population is insertion-dominated. Temporally adjacent
observations and actions within each episode are correlated.

The 22,569 samples must not be treated as 22,569 independent
physical experiments.

## Normalization

Normalization uses per-dimension z-score statistics calculated
in float64 with population standard deviation (ddof=0).

Parameters were computed exclusively from:

- 245 training episodes.
- 15,779 training samples.
- Zero validation samples used for fitting.
- Zero test samples used for fitting.

Zero-variance and nonfinite parameters are rejected. No implicit
clipping or silent variance flooring is permitted.

Independent compensated-summation statistics agree with the
fitted normalization parameters.

Maximum verified numerical roundtrip errors:

- Observation: approximately 1.39e-17.
- Physical residual action: approximately 3.47e-18 rad.

Exact inverse-normalization equality is not generally guaranteed
by floating-point arithmetic. The required absolute roundtrip
tolerance remains 1e-12.

All 744,777 canonical observation values and 157,983 physical
action values were independently reconciled bit-for-bit against
their original source values.

Normalization does not modify the stored canonical dataset.

## Release layout

    datasets/v2.0/
        dataset_manifest.json
        integrity-manifest.json
        normalization.json
        admission.json
        evidence/
        content/
            dataset_manifest.json
            integrity-manifest.json
            demonstration_contract.json
            provenance.json
            statistics.json
            splits.json
            episodes/

The outer manifest is the final dataset acceptance record.

The nested content directory preserves all 356 original release
candidate files byte-for-byte, including their original
pre-admission acceptance flags.

The outer admission record explicitly identifies accepted candidates
and their assigned split. A source candidate's structural validity
must not be confused with release-level admission.

The complete release contains 369 regular files.

The frozen release is immutable by version and fingerprint. Files
are not necessarily operating-system write-protected.

## Trusted release fingerprints

| Artifact | SHA-256 |
|---|---|
| Final release | 0f7b82aa886b7b57b85d09a6526ce782db3759d5a4242226035fd2950a095c26 |
| Original content dataset | ec1d909f057f5e2630c6acc054b2dbc6a6f3089700133c116b4194db8a9ed346 |
| Frozen split | 4abb7186a699758f5b8024d75bb04e797f12e1419f2ad37d477af0d6194c9467 |
| Training normalization | bedf575e95a1bf8135ef5b40d298a43e22a936a4ed4166e06d0710c8a7aeec03 |
| Demonstration contract | 4f16d7fb967d4ee5217b6c0b957964655dba7ed47ff229978c616ad108e75226 |
| Production plan | f5168c9cbc532223c0254154514b706446e0759e64c0b5a9351374799cdc85f8 |
| Production authorization | 3f5eb7d96785f7aa8c052425665797467cf141856f362b24e94f79812a17bbfb |

The trusted verification command pins the final release, original
content, split, normalization and plan fingerprints separately
from the dataset's own manifests.

## Standalone verification

From the repository root, using the project Python environment:

    .venv/bin/python -m tools.verify_v2_dataset_release \
        --dataset-root datasets/v2.0

The verifier checks the complete release inventory, release
manifest, source dataset contract, candidate admission registry,
episode-level assignment and independently recalculated
training normalization statistics.

Raw external simulation captures are not required for this
verification.

## Reproduce the final release package

Use a new, nonexistent output directory outside the dataset.

    OUTPUT="$(mktemp -d)/reproduced-v2.0"

    .venv/bin/python -m tools.verify_v2_dataset_release \
        --dataset-root datasets/v2.0 \
        --reproduce-output "$OUTPUT"

The reproduction command reconstructs the outer release from its
packaged content, evidence and normalization artifact, and checks
the trusted release fingerprint and all file fingerprints.

This is deterministic release packaging, not a new physics run.

## Re-export from the original production evidence

The original official collection, frozen split and restricted export
approval are retained in the experimental evidence archive.

Given access to those artifacts, set the following absolute paths:

- COLLECTION_ROOT: official production collection directory.
- FROZEN_SPLIT: reviewed frozen-split JSON file.
- EXPORT_APPROVAL: reviewed export-approval JSON file.
- OUTPUT: a new, nonexistent output directory.

Run:

    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1

    .venv/bin/python -m robustlearn.v2_demonstration_dataset \
        --collection "$COLLECTION_ROOT" \
        --frozen-split "$FROZEN_SPLIT" \
        --split-sha256 \
        4abb7186a699758f5b8024d75bb04e797f12e1419f2ad37d477af0d6194c9467 \
        --approval "$EXPORT_APPROVAL" \
        --output "$OUTPUT" \
        --workers 6

The expected original dataset fingerprint is:

    ec1d909f057f5e2630c6acc054b2dbc6a6f3089700133c116b4194db8a9ed346

The original 356 exported files were independently reproduced
byte-for-byte in the preparation of this release.

The full raw production evidence, including candidate queries,
physical execution intervals, reset records, journal and integrity
manifests, remains in the external experimental archive.

This archive is required for complete original collection evidence
reconstruction. The released dataset does not embed every raw
simulation step.

Do not rerun the official production executor on the frozen
production population. The original population has been consumed.

## Historical compatibility

The historical dataset remains separately versioned at datasets/v0.1.

Its trusted dataset fingerprint is:

    eb28d409db76e18c6a8e6f6f0ccb49429f0271d4bf8a6f16881637ae0dd5db3f

The original 94 episodes and 3,727 recorded frames retain their
existing historical schema and BC data interface.

V1 and V2 observations, task objectives and action semantics
must not be silently mixed.

## Limitations and downstream controls

1. Whole episodes must remain assigned to their frozen split.
2. Validation and test samples must not influence fitting.
3. Phase-specific performance must be reported.
4. Learned-policy closed-loop evaluation must be conducted separately.
5. Loaded-contact recovery must not be inferred from this dataset.
6. Hardware safety requires separate validation.
7. Within-distribution evaluation must not be reported as OOD performance.
8. Final model training requires the subsequent authorized work scope.

The successful expert collection and release validation establish
an auditable simulation demonstration dataset, not the performance
of a learned controller.

## Acceptance and CI state

The released dataset has passed local restricted scientific and
integrity qualification.

The outer release manifest records that GitHub CI was pending at
release preparation. Its frozen bytes must not be rewritten merely
to update the later PR or CI status.

Repository acceptance, documentation review, full regression
and GitHub CI are separate issue-completion gates.
