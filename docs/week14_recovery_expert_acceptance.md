# Week 14 — Recovery expert and policy-visited state labelling

## Scope

GitHub issue: #133.

Base commit:

`8e4d14d7e1e3cc8e5a42667e8fd767e5fa8aad67`

The objective is to establish a physically meaningful expert-label
contract before collecting DAgger training data.

During development, the primary insertion objective was changed
from 10 mm to 45 mm. The historical 10 mm task, dataset v0.1,
selected BC checkpoints and Week 13 benchmark remain frozen.

This issue establishes a versioned deeper task and a provisional
recovery expert. It does not complete DAgger training or establish
hardware readiness.

## 1. Task profiles

| Parameter | Historical V1 | Development V2 |
|---|---:|---:|
| Target insertion depth | 10 mm | 45 mm |
| Experimental maximum depth | 15 mm | 50 mm |
| Physics interval | 2 ms | 2 ms |
| Policy interval | 160 ms | 160 ms |
| Command interpolation | 100 ms | 100 ms |
| Episode horizon | 8.16 s | 24 s |

The V1 maximum-depth limit is a newly defined profile parameter.
It was not enforced retrospectively in the Week 13 benchmark.

V2 retains the existing peg and fixture geometry.

Geometric success requires the configured insertion depth and
lateral tolerance. Experimental orientation-qualified success
additionally requires a square-peg orientation error of at most
0.5 degrees.

The existing environment termination logic remains geometric.
Orientation qualification is evaluated separately in the recovery
experiments. An orientation-aware V2 termination contract remains
necessary before training and benchmarking the new policy.

The 50 mm maximum depth and 50 N wrist-force limit are provisional
simulation monitoring parameters, not hardware safety limits.

## 2. Implementation

| Module | Responsibility |
|---|---|
| `task_profiles.py` | Versioned insertion-task configuration |
| `dagger_recovery_state.py` | Read-only physical state and contact capture |
| `dagger_labels.py` | Candidate labels and explicit abstentions |
| `dagger_recovery_expert.py` | Orientation-aware alignment, insertion and retreat |
| `dagger_recovery_screen.py` | Provisional recovery eligibility screening |

The historical scripted expert is preserved.

The recovery expert uses fixture-relative square-peg orientation,
Cartesian corrections and damped least-squares inverse kinematics.
Joint increments, tracking errors and actuator limits constrain
the proposed targets.

The recovery phase is recomputed from the supplied state.
The expert does not require persistent phase initialization or
hidden phase history between queries.

A candidate label is a structurally valid proposed action.
It does not imply that executing the action guarantees recovery.

## 3. Action and observation semantics

The physical action consists of seven absolute arm joint-position
targets in radians.

Residual action encoding uses the measured joint positions in
the canonical learner observation:

`residual = absolute_target - observed_joint_position`

Decoding reconstructs the absolute target using the same
observation reference.

The controller computes bounded corrections relative to the
previous commanded actuator targets. That command reference is
distinct from the learner's residual-encoding reference.

The existing gripper command is preserved by the actuator
mapping and interpolation runtime.

Expert labels and executed learner actions must be stored
separately. An abstention must not be encoded as a zero-valued
expert action.

The 23-dimensional historical observation contains joint
positions, joint velocities, relative position and wrist wrench.

The selected historical P6 representation uses only ten
features: seven joint positions and three relative-position
components.

## 4. Telemetry and noninterference contract

Recovery-state capture reads the available live simulator
telemetry at a paused decision boundary.

The query does not step physics, reset the simulator, assign
controls or call forward dynamics on live simulation data.

The simulation clock, available sensor measurements, derived
geometry, contact solver information and previous commands
are preserved according to the existing telemetry convention.

These quantities must not be described as a fully synchronized
instantaneous physical state.

Scratch forward recomputation is diagnostic only and is not
substituted silently for the historical observation convention.

Across eight classical contact handoffs and twelve learner
contact handoffs, two live/scratch contact-count disagreements
were observed. The maximum observed wrist-force component
discrepancy was approximately 1.362 N.

A versioned synchronized observation contract requires separate
implementation and validation.

## 5. Insertion feasibility and controller refinement

Initial depth feasibility experiments covered 10, 20, 30, 40
and 50 mm across four development configurations.

Sixteen of twenty trials succeeded. Combined translation and
yaw perturbations caused the original classical expert to fail
at the deeper targets.

A subsequent orientation-isolation study demonstrated failures
for both positive and negative fixture yaw.

The first orientation-aware recovery controller corrected
orientation but repeatedly switched between insertion and
retreat.

All 372 recorded retreat decisions in that comparison were
attributable to the strict lateral-alignment condition.

The controller was refined to distinguish alignment tolerances
from larger retreat thresholds and to apply bounded lateral
correction during insertion.

### Matched 45 mm comparison

| Controller | Geometric success | Orientation-qualified success |
|---|---:|---:|
| Classical expert | 2/6 | 0/6 |
| Initial recovery expert | 0/6 | 0/6 |
| Refined recovery expert | 6/6 | 6/6 |

For the refined expert:

- Completion times ranged from 10.062 to 11.022 seconds.
- Maximum sampled insertion depth was approximately 45.007 mm.
- Peak wrist force was approximately 0.588 N.
- No loaded peg-fixture contact was recorded.
- No unintended normal contact load was recorded.
- Retreat decisions decreased from 372 to zero.

Initial states, task profiles and selected classical-controller
metrics were reproduced across the before/after comparison.

These six development cases establish task feasibility, not
population-level robustness.

## 6. Classical contact-state recovery

Eight contact-rich handoffs were generated by executing the
classical controller until a loaded peg-fixture contact was
observed at a decision boundary.

Requested contact-load thresholds were 0.5 N and 3.0 N.
Actual handoff loads ranged from approximately 0.995 to 4.227 N.

All eight handoffs achieved strict contact-recovery success:
retreat, contact unloading, clearance, orientation correction,
realignment and orientation-qualified 45 mm insertion.

All eight completed within the 24-second episode horizon.

These handoffs are deliberately constructed development cases.

## 7. Genuine learner-visited state audit

The three frozen Week 13 P6-H0 checkpoints were evaluated on
eight development scenarios each under the V2 task objective.

These are out-of-distribution diagnostic rollouts of policies
trained for V1, not a trained V2 BC baseline.

Frozen held-out benchmark scenarios were excluded.

| Metric | Result |
|---|---:|
| Learner rollouts | 24 |
| Geometric successes | 15 |
| Orientation-qualified successes | 0 |
| Geometric failures | 3 |
| Timeouts | 3 |
| Excessive-depth terminations | 3 |
| Nonterminal expert queries | 2555 |
| Original candidate labels | 2555 |
| Loaded-contact queries | 1026 |
| Query nonmutation checks | 2576 |

Terminal queries were recorded separately from nonterminal
candidate counts.

Expert actions were proposed without replacing the executed
learner actions.

The maximum physics-step peg normal load was approximately
30.883 N. The maximum wrist-force magnitude was approximately
30.631 N.

No unintended normal contact load was recorded in this audit.
This does not establish collision-free operation outside the
sampled trajectories.

## 8. Learner-state physical recovery

Twelve deliberately challenging states were selected from eight
source episodes across the three frozen checkpoints.

The original learner prefixes were replayed before transferring
control to the recovery expert. All twelve handoff states were
verified against the recorded source trajectories.

| Outcome | Cases |
|---|---:|
| Orientation-qualified recovery | 3 |
| Geometric terminal failure | 5 |
| Wrist-force limit | 2 |
| Geometric success without orientation qualification | 2 |

Three cases recovered within the conditional recovery budget.
Only two also satisfied the original total episode budget.

| Selected category | Conditional recovery |
|---|---:|
| High peg contact load | 1/3 |
| Moderate peg contact load | 2/3 |
| Deep misaligned insertion | 0/3 |
| Large lateral error | 0/3 |

Maximum successfully recovered initial peg normal load:
23.360 N.

Maximum successfully recovered initial insertion depth:
0.282 mm.

Two deeply inserted cases experienced increasing contact loads
during withdrawal. The maximum post-handoff wrist force was
50.227 N, and the maximum peg normal load was 47.041 N.

The force monitor terminated the affected episodes after
detecting the configured threshold crossing. It does not
guarantee that a discrete physics step cannot exceed the limit.

These failures are retained in the evidence.

## 9. Failure mechanisms

Three failure mechanisms were observed.

First, near the geometric lateral-failure boundary, axial
withdrawal did not prevent lateral motion from crossing the
2.2 mm termination threshold.

Second, near the target depth, two cases continued moving
inward briefly after receiving an outward correction and
triggered geometric success before orientation recovery.

Third, deeply inserted misaligned pegs experienced increasing
contact loads during withdrawal.

The first two mechanisms involve the interaction between
physical tracking dynamics and geometric termination.

The third demonstrates that a purely axial retreat is not
sufficient for arbitrary deeply jammed contact states.

## 10. Provisional recovery screening

The screened expert abstains from unsupported loaded-contact
states according to the following provisional bounds:

- Maximum loaded insertion depth: 15 mm.
- Maximum loaded lateral error: 1.5 mm.
- Maximum summed peg normal load: 25 N.
- Loaded-contact threshold: 0.01 N.

Independent invalid-state, terminal-state and experimental
monitoring checks remain applicable.

These loaded-contact bounds do not reduce the unloaded V2
insertion target from 45 mm to 15 mm.

The retrospective replay of 2555 learner-state candidates
produced:

| Metric | Count |
|---|---:|
| Original candidates | 2555 |
| Retained candidates | 1795 |
| Unsupported candidates | 760 |
| Original loaded-contact candidates | 1026 |
| Retained loaded-contact candidates | 266 |

Retained candidate coverage was approximately 70.25 percent.
Loaded-contact candidate coverage was approximately 25.93 percent.

Exclusion reason counts:

- Unsupported loaded depth: 642.
- Unsupported loaded lateral error: 163.
- Unsupported peg normal load: 9.

Reasons can overlap.

All eleven demonstrated successful handoffs were retained,
and all nine previously failed handoffs were excluded.

These thresholds were derived using the same development
evidence. The result is retrospective screening consistency,
not an independent estimate of recovery success or failure
prediction accuracy.

A retained candidate is not guaranteed to recover physically.

Production data collection must use the screened interface
rather than bypassing eligibility through the raw expert.

## 11. Observation aliasing

Five reset states with fixture yaw values of -10, -7, 0,
+7 and +10 degrees were compared.

All ten pairwise comparisons produced identical historical
canonical observations and identical P6 inputs.

Eight pairs required different expert actions.

The opposite-yaw pair at -7 and +7 degrees required actions
differing by 0.060 rad in at least one joint component despite
identical learner inputs.

Therefore, the historical observation is insufficient for
deterministically reproducing the current orientation-aware
expert across these states.

Changing only the network capacity or collecting more labels
cannot resolve an exact contradictory-input problem.

A new V2 observation contract must expose sufficient
orientation and relevant command/contact context. Its
deployability and remaining observation aliasing require
separate assessment.

The current audit labels are diagnostic evidence, not an
approved training dataset.

## 12. Validation

Full Python regression suite before test-typing corrections:

- 1502 passed.
- 3 skipped.
- 4 warnings.
- No functional failures.

The five new test modules contain 122 passing tests.

Strict mypy passes for the complete production package
(70 source files) and for the ten new source/test files.

The actual Python CI mypy scope is `mypy robustlearn`.

An expanded historical test-inclusive mypy audit found
1580 diagnostics on the base commit and 1607 diagnostics
before correcting the new test typing.

All 24 diagnostics attributable to the new test files were
corrected. The historical comparison also contained four
additional and one removed existing-file diagnostics.

The baseline environments were not perfectly equivalent.
Consequently, the comparison is not an exact proof of
historical diagnostic equality.

Historical test-typing debt remains outside this issue.
The CI type-checking configuration has not been weakened.

Production source fingerprints were unchanged by the
test-typing corrections.

The preceding results describe intermediate development validation. Final pre-commit validation was subsequently completed; see the historical validation reconciliation below.

## 13. Acceptance assessment

| Requirement | Assessment |
|---|---|
| Finite and dimensionally valid candidate labels | Demonstrated by tests |
| Explicit absolute/residual semantics | Implemented and tested |
| Controlled query side effects | Demonstrated on sampled states |
| Terminal and unsupported-state distinction | Implemented and tested |
| Invalid and monitored-limit abstentions | Implemented within the state contract |
| Contact and recovery feasibility | Demonstrated for selected states |
| Recovery failure preservation | Retained |
| Frozen historical benchmark protection | Tracked files unchanged |
| Unit and integration regression tests | Passed before typing-only corrections |
| New strict source/test typing | Passed |

The physical recovery envelope is provisional and has not
been independently validated.

The historical dataset and checkpoint fingerprints remain
the required provenance references. Final evidence generation
does not modify the historical artifacts.

Invalid state capture can fail explicitly before an expert
label is constructed. Collection runtimes must handle these
errors without fabricating training labels.

## 14. Required follow-up before V2 DAgger

The following dependencies must be addressed before producing
a V2 DAgger training dataset:

1. Version the learner observation contract and resolve
   demonstrated orientation aliasing.
2. Establish explicit telemetry sampling semantics.
3. Establish orientation-aware task termination.
4. Integrate screened expert queries and fail-closed handling
   for unsupported or invalid states.
5. Validate screening prospectively on fresh development
   trajectories.
6. Collect a separate versioned V2 demonstration dataset.
7. Train and evaluate an initial V2 BC policy.
8. Collect and aggregate DAgger data from V2 learner trajectories.

Historical V1 diagnostic rollouts must not be presented as a
V2 BC benchmark or genuine V2 DAgger training rounds.

The 45 mm objective introduces additional work relative to
the original Week 14 schedule. Subsequent issue scope and
dependencies require revision.

## 15. Non-goals and limitations

This issue does not establish:

- Recovery from arbitrary learner states.
- Independently validated screening accuracy.
- A complete robot safety system.
- Synchronized sensing under all contact conditions.
- Sustained insertion success or post-success dwell stability.
- Hardware readiness or sim-to-real transfer.
- A trained V2 BC policy.
- Completed DAgger iterations.

## 16. Evidence provenance

The companion machine-readable evidence manifest records
source fingerprints and external experimental artifact
fingerprints.

Full rollout traces, experiment runtimes and checkpoints are
retained outside the Git repository.

Artifact fingerprints provide integrity references, not
public availability or standalone reproduction guarantees.

The historical Week 13 benchmark and task definitions have
not been retrospectively rewritten.

## Repository-contained physical integration regressions

The screened recovery expert was executed in the actual MuJoCo
environment using the versioned 45 mm task, 160 ms decision
interval and 100 ms actuator interpolation.

The following scenarios deliberately reuse validated development
configurations for regression detection.

| Scenario | Depth (mm) | Lateral (mm) | Orientation (deg) | Time (s) | Peak wrist force (N) |
|---|---:|---:|---:|---:|---:|
| Nominal | 45.001172 | 0.023446 | 0.000590 | 10.062 | 0.579153 |
| Combined positive yaw | 45.006872 | 0.023109 | 0.000513 | 11.018 | 0.585210 |
| Combined negative yaw | 45.007092 | 0.023102 | 0.000513 | 11.018 | 0.585255 |

All three scenarios completed successfully.

Across the integration matrix:

- 16,049 physics steps were executed.
- 201 decision-boundary expert queries passed nonmutation checks.
- No sampled loaded peg contact was observed.
- No sampled unintended normal contact load was observed.
- Gripper actuator commands remained unchanged.
- Absolute and residual action semantics were checked.
- Terminal expert queries returned action-free abstentions.
- Strict mypy validation passed for the integration test.
- All 122 recovery unit regressions passed.

Reproduce from the repository root:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest \
    tests/integration/test_week14_recovery_acceptance.py -v
```

These results establish deterministic integration feasibility.
They do not establish arbitrary learner-state recoverability,
settled insertion, hardware precision or independent safety.
## Historical validation reconciliation — issue #139

The original issue #133 acceptance manifest was generated before
the final physical integration tests and documentation updates
were fully reconciled with its validation metadata.

Issue #133 was subsequently merged through PR #138.

The retained final pre-commit validation logs establish:

| Validation | Final historical result |
|---|---|
| Ruff | Passed |
| Full pytest | 1505 passed |
| Skipped tests | 3 |
| Warnings | 4 |
| Recovery unit regressions | 122 passed |
| Added physical integration regressions | 3 passed |
| Production mypy | 70 source files passed |
| Issue-specific strict mypy | 11 source and test files passed |

The earlier result of 1502 passing tests is retained as an
intermediate development result.

The issue #133 evidence manifest previously contained a stale
acceptance-document SHA256 fingerprint and incorrectly reported
final validation as pending.

Issue #139 corrects that metadata using the retained historical
validation logs. It does not rerun or reinterpret the original
recovery experiments, alter their thresholds, or attribute the
historical results to the newer V2 learning contract.

The corrected manifest records the previous document and manifest
fingerprints together with the historical validation-log
fingerprints.

Historical V1 datasets, checkpoints, benchmark semantics and
production implementation remain unchanged.
