# Week 14 — Verification performance and resumability

Issue: #145

Source experiment: #140 prospective recovery validation.

## 1. Objective

Accelerate independent structural and physical evidence verification
without weakening integrity requirements, modifying recorded outcomes,
advancing simulation physics or changing scientific readiness gates.

The optimization addresses repeated verification of large finalized
robot-learning experimental populations.

## 2. Implemented architecture

The existing sequential verifier remains available and is the default.

Three verification paths are supported:

- Legacy sequential verification.
- Process-level parallel independent verification.
- Persistent, fingerprint-bound resumable verification.

Parallel execution preserves the original planned report ordering,
regardless of worker completion order.

Persistent checkpoints are published only for successful independent
verification reports. Missing or stale checkpoints require fresh
verification. Forced reconstruction invalidates previous checkpoints
before fresh work.

Corrupt checkpoints and unexpected worker or fingerprint errors cannot
produce a successful readiness authorization.

Production readiness uses the same population-integrity requirements
and scientific acceptance gates in every verification mode.

## 3. Fingerprint and checkpoint guarantees

Checkpoint bindings include:

- Execution identity.
- Complete execution file inventory and contents.
- Frozen journal plan.
- Protocol and supplement identifiers.
- Production Python source.
- Project configuration and dependency lockfile.
- Robot-description models and associated assets.
- Optional repository assets.
- Python runtime identity and installed package versions.

Checkpoint envelopes include schema versions and canonical payload
checksums.

Evidence and verifier context are rechecked during verification.
Checkpoint publication is atomic at the file-replacement level.

These mechanisms detect ordinary corruption, stale results and many
forms of accidental evidence or source modification.

They are not cryptographic authentication against a malicious writer,
an immutable filesystem snapshot or a guarantee of crash durability
under arbitrary storage failures.

## 4. Full-population benchmark

The original primary population contains 220 executions and
1,179,654 recorded physics boundaries across cohorts A, B and C.

| Configuration | Seconds | Speedup | Peak aggregate RSS MiB |
|---|---:|---:|---:|
| Legacy sequential | 507.328 | 1.00x | 253.6 |
| Parallel, six workers | 93.548 | 5.42x | 1764.9 |
| Cold checkpoints | 136.439 | 3.72x | 1764.2 |
| Warm checkpoints, run 1 | 49.951 | 10.16x | 271.0 |
| Warm checkpoints, run 2 | 49.640 | 10.22x | 271.1 |

All 1,100 report comparisons were exactly equivalent to the
reference reports.

The mean warm-cache speedup was approximately 10.19x.

These measurements precede the final readiness integration and
expanded robot-model fingerprint coverage.

## 5. Repeated worker scaling

A deterministic cohort- and outcome-stratified subset of 40
executions was evaluated using three repetitions per worker count.

| Workers | Median seconds | Speedup | Efficiency | Peak RSS MiB |
|---|---:|---:|---:|---:|
| 1 | 95.764 | 1.00x | 100.0% | 268.2 |
| 2 | 50.167 | 1.91x | 95.4% | 765.8 |
| 4 | 27.964 | 3.42x | 85.6% | 1263.8 |
| 6 | 20.657 | 4.64x | 77.3% | 1760.1 |
| 8 | 17.219 | 5.56x | 69.5% | 2255.5 |

All 600 report comparisons passed exactly.

Eight workers were selected for the evaluated workstation using
the predefined performance and resource criteria.

The portable library default remains one worker.

## 6. Final production readiness validation

The final implementation was evaluated through the production
assess_primary_journal entry point.

| Configuration | Seconds | Approximate speedup |
|---|---:|---:|
| Recovered legacy reference | 496.300 | 1.00x |
| Parallel, eight workers | 71.283 | 6.96x |
| Cold resumable | 119.690 | 4.15x |
| Warm resumable | 50.938 | 9.74x |
| Restored resumable | 50.496 | 9.83x |

Four fresh optimized assessments matched the historical readiness
and integrity assessment exactly.

The initial legacy run completed physical reconstruction, but its
acceptance script subsequently failed because it expected the
incorrect regime name "unloaded" instead of "unloaded_approach".

The legacy execution log was recovered and checked against all 220
reference execution identities, outcomes and boundary counts.
The recorded-population diagnostic matched the historical integrity
and readiness artifacts exactly.

The failed run did not persist its complete returned assessment or
every reconstructed report field. Its recovered final progress
timestamp is not a complete readiness wall-time measurement.

Consequently, final production speedups against this recovered
reference are approximate. They are separate from the exact
full-population report-equivalence benchmark in Section 4.

No scientific gate was changed to repair the acceptance script.

## 7. Failure-injection validation

Validation included:

- Physical measurement corruption.
- Missing required interval evidence.
- Unexpected interval evidence.
- Missing final execution records.
- Modified scenario plans.
- Corrupted persistent checkpoints.
- Changed verifier source and robot assets.
- Controlled verification interruption.
- Failed forced reconstruction.
- Context changes before checkpoint publication.

The final production acceptance invalidated all 220 stale
checkpoints and successfully reused all 220 refreshed checkpoints.

A deliberately corrupted checkpoint was rejected by the formal
readiness entry point. Restoring the original checkpoint bytes
restored the equivalent scientific assessment.

Original experimental evidence and earlier checkpoint artifacts
were preserved.

## 8. Scientific readiness decision

The original six initial-state strata remain supported.

Controlled unloaded approach recovery remains supported.

Loaded shallow and intermediate recovery remain insufficiently
validated. Loaded deep and very-deep recovery remain unsupported
for collection authorization.

Restricted collection remains a candidate.

Unrestricted collection remains unsupported.

Actual V2 learner-visited validation remains pending.

This optimization does not establish improved robotic task success,
expanded recovery competence or real-hardware deployment safety.

## 9. Operational usage

Use a complete finalized primary ExecutionJournal and its matching
Scenario population.

The existing API remains backward compatible:

    integrity, readiness = assess_primary_journal(
        journal,
        scenarios,
    )

Explicit parallel verification:

    integrity, readiness = assess_primary_journal(
        journal,
        scenarios,
        verification_mode="parallel",
        workers=8,
        parallel_progress=print_verification_progress,
    )

Persistent resumable verification:

    store = VerificationCheckpointStore(checkpoint_directory)

    integrity, readiness = assess_primary_journal(
        journal,
        scenarios,
        verification_mode="resumable",
        workers=8,
        repository_root=repository_root,
        checkpoint_store=store,
        resume_progress=print_resume_progress,
    )

Relevant imports:

    from robustlearn.prospective_recovery_gates import (
        assess_primary_journal,
    )
    from robustlearn.prospective_recovery_checkpoint import (
        VerificationCheckpointStore,
    )
    from robustlearn.prospective_recovery_parallel import (
        print_verification_progress,
    )
    from robustlearn.prospective_recovery_resume import (
        print_resume_progress,
    )

Before starting Python for multiprocessing, configure:

    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1

Use an importable Python entry-point script with an
if __name__ == "__main__" guard for spawned workers.

Keep checkpoints outside the repository and evidence journal.

Keep the repository, journal, checkpoint directory and runtime
quiescent during verification. Do not run competing checkpoint
writers.

Use force_reconstruction=True in resumable mode to bypass
checkpoint reuse and perform fresh independent verification.

Unexpected verification errors must be treated as blocked
authorization, not ignored or converted into collection support.

## 10. Limitations

Performance measurements apply to the evaluated Linux workstation.

The operating-system page cache and thermal conditions were not
strictly controlled.

Aggregate RSS may double-count shared memory and is not a hard
memory bound.

Installed dependency versions are fingerprinted, but the complete
contents of third-party installed binaries are not authenticated.

The filesystem and runtime are trusted and must remain quiescent.

Controlled interruption recovery was tested; arbitrary power-loss
durability was not established.

Checkpoint reuse still requires reading and hashing evidence.
The approximately 13.29 GiB primary journal therefore imposes
a substantial warm-verification cost.

The conservative source fingerprint may invalidate checkpoints
after changes unrelated to physical verification.

## 11. Reproducibility and evidence retention

Machine-readable acceptance evidence is stored alongside this
document in week14_verification_performance_evidence.json.

The original journals, profiling outputs, benchmark scripts,
per-run reports, manifests and checkpoint directories are retained
in the external experiment artifact directory for issue #145.

The compact repository acceptance record includes source artifact
paths and SHA-256 digests.

The integration acceptance tests validate the recorded benchmark
and readiness invariants without requiring the external journal.

They complement, rather than replace, the verifier implementation
tests and the original large-scale experimental validation.

No new simulation physics was executed and no reserved
confirmatory scenarios were consumed by issue #145.
