# Insertion Task V2 — Deep Insertion

## Objective

The primary future RobustLearn-Manip manipulation objective is
45 mm insertion using the existing square peg and receptacle.

The previous 10 mm task remains a historical reference.

## Mechanical configuration

- Peg width: 16 mm.
- Receptacle opening: 19 mm.
- Nominal centered clearance: 1.5 mm per side.
- Peg length: 60 mm.
- Nominal receptacle depth: 60 mm.
- V2 target insertion depth: 45 mm.
- Nominal engagement: approximately 75 percent of peg length.

No mechanical model changes are introduced by this migration.

## Task versions

| Parameter | V1 shallow | V2 deep |
|---|---:|---:|
| Required depth | 10 mm | 45 mm |
| Lateral success tolerance | 1 mm | 1 mm |
| Geometric failure threshold | 2.2 mm | 2.2 mm |
| Experimental depth cutoff | 15 mm | 50 mm |
| Physics interval | 2 ms | 2 ms |
| Policy interval | 160 ms | 160 ms |
| Interpolation duration | 100 ms | 100 ms |
| Development horizon | 8.16 s | 24 s |

The V1 experimental depth cutoff was not part of the frozen
Week 13 execution protocol. It must not be applied retrospectively
to historical benchmark results.

## Preliminary feasibility evidence

Issue 133 Batch 4A evaluated five target depths across four
deterministic development conditions.

Three conditions reached all tested depths, including 50 mm.
The combined translation and yaw condition aborted at
approximately 13.225 mm when attempting deeper insertion.

These results justify investigating 45 mm insertion but do not
establish randomized robustness or recovery feasibility.

## Implementation contract

New deep-insertion experiments explicitly select
DEEP_INSERTION_PROFILE from robustlearn.task_profiles.

Task profile fingerprints distinguish task and runtime settings.
Episode randomization, expert configuration, source revision,
checkpoint identity and dataset identity require separate
execution provenance.

Existing default environment behavior is unchanged.

The independent maximum-depth, force and collision checks
must be enforced by subsequent execution runtimes.

The geometric task evaluator alone does not enforce these
monitoring thresholds.

The 24-second development horizon and 50 mm depth cutoff
are provisional simulation experiment settings.

## Dataset and learning migration

The frozen dataset v0.1 and Week 13 checkpoints remain unchanged.

A new dataset must contain demonstrations for the V2 objective.
It must have explicit task provenance and separate integrity
verification.

Shallow-task and deep-task examples must not be silently mixed.

A new behavior-cloning baseline is required before making
controlled V2 behavior-cloning versus DAgger comparisons.

Orientation-aware recovery may require additional observations
beyond the previously selected position-only representation.

## Remaining acceptance requirements

- Validate orientation-aware expert behavior.
- Validate retreat and realignment.
- Measure contact-rich recovery feasibility.
- Enforce independent experimental monitoring.
- Verify 45 mm insertion under fresh randomized conditions.
- Establish a measured execution-horizon budget.
- Collect and freeze a new expert demonstration dataset.
- Train and evaluate a new multi-seed BC baseline.
- Execute iterative DAgger using the same task objective.

No hardware safety, comprehensive robustness or deployment
readiness claim is made by introducing this task profile.
