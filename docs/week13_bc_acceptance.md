# Week 13 — Behavior Cloning Benchmark and Acceptance Report

## 1. Executive summary

Week 13 established a reproducible behavior-cloning benchmark for
the RobustLearn-Manip simulated insertion task.

The original Week 12 behavior-cloning policy failed closed-loop
execution despite achieving low offline validation error.

Subsequent observation diagnostics, controller ablations,
representation changes and multi-seed training produced a substantially
more effective policy configuration:

**P6_residual_position_only__H0**

The selected configuration achieved:

- 3/3 nominal successes across three training checkpoints.
- 600/600 successes on unseen +/-0.25 mm translation scenarios.
- 2,402/3,003 successes across the primary evaluation matrix.
- 2,665/3,003 successes under supplementary extended-horizon analysis.
- Zero excessive-force, unsafe-action or sensor-failure terminations
  across the selected policy evaluations.

However, larger translations produced substantial performance
degradation. Extended execution also exposed excessive insertion-depth
behavior, persistent lateral misalignment and increased wrist forces.

**Acceptance verdict:** the Week 13 credible benchmark gate is met.
The clean-condition performance target is met descriptively, and
the additional frozen small-offset generalization gate is passed.

Deployment readiness, comprehensive robustness and hardware safety
are not established.

## 2. Scope and implementation history

| Issue | Contribution |
|---|---|
| #123 | Reproducible historical BC rollout benchmark |
| #124 | Observation distribution-shift diagnostics |
| #125 | Normalization and controller timing ablations |
| #126 | Representation search, multi-seed training and policy freeze |
| #127 | Held-out robustness, trajectory analysis and acceptance report |

Supporting reports and evidence:

- [Observation shift evidence](bc_observation_shift_evidence.json)
- [Normalization and controller ablations](bc_normalization_controller_ablations.md)
- [Multi-seed training report](bc_multiseed_training.md)
- [Multi-seed experimental evidence](bc_multiseed_evidence.json)
- [Frozen selected policy](bc_selected_policy.json)
- [Frozen evaluation protocol](bc_robustness_protocol.json)
- [Frozen scenario manifest](bc_robustness_scenarios.json)
- [Consolidated Week 13 evidence](bc_week13_evidence.json)
- [Scientific figure manifest](figures/week13/manifest.json)

No DAgger training or implementation was introduced in Week 13.

## 3. Dataset and policy configuration

The frozen v0.1 demonstration dataset contains 94 episodes and
3,727 recorded frames.

| Split | Episodes | Frames |
|---|---:|---:|
| Training | 65 | 2,573 |
| Validation | 15 | 593 |
| Test | 14 | 561 |

Dataset fingerprint:

    eb28d409db76e18c6a8e6f6f0ccb49429f0271d4bf8a6f16881637ae0dd5db3f

Normalization statistics were fitted using training data only.
The offline test split was not used for model selection.

The historical policy used 23 observation features and seven
absolute joint-target outputs.

The selected P6 configuration uses:

- Seven joint-position features.
- Three relative task-position features.
- Training-fitted observation normalization with scale floors.
- Seven residual joint-target outputs.
- Three hidden layers of 256 units.
- Huber training loss.
- AdamW optimization.
- Learning rate 0.0003.
- Batch size 256.
- Training seeds 42, 43 and 44.

All three selected checkpoints were frozen before the held-out
physical scenario outcomes were observed.

No checkpoint was subsequently replaced, retrained or excluded.

## 4. Development experiments

Week 13 compared seven observation/action representations across
three training seeds, followed by additional hyperparameter search.

| Representation | Observation features | Action representation |
|---|---:|---|
| P0 original | 23 | Absolute |
| P1 robust normalization | 23 | Absolute |
| P2 no wrench | 17 | Absolute |
| P3 position only | 10 | Absolute |
| P4 residual | 23 | Residual |
| P5 residual without wrench | 17 | Residual |
| P6 residual position only | 10 | Residual |

The initial representation matrix contained 21 training runs.
The additional hyperparameter search contained 18 new runs.

A total of 39 training runs and 480 unique development rollout
executions supported policy selection.

The development rollouts reused a small number of physical
scenarios. They are model-selection evidence, not independent
held-out generalization estimates.

### 4.1 Offline accuracy versus closed-loop performance

Selected initial representation-matrix results:

| Representation | Mean validation MAE (rad) | Shifted raw success |
|---|---:|---:|
| P0 | 0.000769905 | 0/15 |
| P1 | 0.000445350 | 0/15 |
| P2 | 0.000459225 | 0/15 |
| P3 | 0.000510122 | 0/15 |
| P4 | 0.000103157 | 12/15 |
| P5 | 0.000102909 | 8/15 |
| P6 | 0.000152539 | 15/15 |

P5 achieved lower offline physical prediction error than P6,
but P6 achieved stronger closed-loop task completion.

The tuned P4-H2 configuration achieved an even lower mean
validation MAE of approximately 0.000091591 rad, while achieving
only 10/15 shifted raw development successes.

Therefore, offline prediction accuracy alone was insufficient
for selecting the most reliable closed-loop configuration.

Normalized validation losses from different action
representations are not directly comparable because their
normalization and target definitions differ.

![Normalized validation loss versus closed-loop success](figures/week13/04_normalized_loss_vs_success.svg)

![Physical action prediction error versus closed-loop success](figures/week13/05_physical_mae_vs_success.svg)

The figures include 39 training runs matched to five raw shifted
development evaluations per run, for 195 matched evaluations.

### 4.2 Historical observation distribution shift

The historical baseline exhibited severe normalized observation
excursions before and during closed-loop execution.

Earlier diagnostics measured maximum absolute normalized feature
values of approximately 184.8 at initialization and 1,190.2 after
the first executed action.

The historical rollout also produced a rejected Joint 6 target
of approximately -7.325 rad.

These findings motivated normalization and representation
experiments. They did not establish a unique causal explanation
for the original failure.

## 5. Frozen held-out evaluation methodology

### 5.1 Physical model and feasibility

The simulated insertion task uses a square peg with a 16 mm
cross-section and a square receptacle opening of 19 mm.

The ideal centered and aligned clearance is 1.5 mm per side.

A preliminary audit covered 39 physical scenarios:

- One nominal reset.
- Thirty-two translation boundary scenarios.
- Six yaw perturbation scenarios.

Every audited reset was deterministic and had zero initial
collision contacts. No passive initialization termination
occurred during the 160 ms hold.

The complete frozen matrix subsequently contained 1,001 distinct
physical scenarios, each with a verified valid initial state and
exact repeated reset.

Reset validity does not establish insertion reachability.

### 5.2 Scenario distributions

| Condition | Distribution | Scenario count |
|---|---|---:|
| Clean | Nominal | 1 |
| XY-025 | Independent uniform X/Y offsets +/-0.25 mm | 200 |
| XY-050 | Independent uniform X/Y offsets +/-0.50 mm | 200 |
| XY-100 | Independent uniform X/Y offsets +/-1.00 mm | 200 |
| XY-200 | Independent uniform X/Y offsets +/-2.00 mm | 200 |
| YAW-10 | Uniform receptacle yaw +/-10 degrees | 200 |

Translation conditions used zero yaw perturbation.
The yaw condition used zero translation perturbation.

The sampled scenario identities were frozen before learned-policy
evaluation. Development evaluation seeds were excluded.

Each scenario was evaluated with the historical checkpoint and
all three selected P6 checkpoints.

The primary matrix therefore contained 4,004 evaluations:

- 3,003 selected-policy evaluations.
- 1,001 historical-policy evaluations.

The 600 evaluations in each randomized P6 condition represent
200 shared physical scenarios across three trained checkpoints,
not 600 independent physical scenarios.

### 5.3 Runtime configuration

| Parameter | Value |
|---|---|
| Physics timestep | 2 ms |
| Physics frequency | 500 Hz |
| Policy update period | 160 ms |
| Policy frequency | 6.25 Hz |
| Command interpolation duration | 100 ms |
| Primary episode horizon | 8.16 s |
| Maximum primary physics steps | 4,080 |
| Maximum primary policy updates | 51 |
| Force termination threshold | 50 N |
| Required insertion depth | 10 mm |
| Successful lateral error tolerance | 1 mm |
| Geometric failure threshold | 2.2 mm |

The runtime uses the frozen raw policy configuration without
additional representation interventions or target-displacement
corrections.

Success requires insertion depth of at least 10 mm and lateral
error of at most 1 mm.

Geometric failure requires positive insertion depth and lateral
error of at least 2.2 mm.

The force termination threshold is a sampled termination
criterion, not a guaranteed physical force cap.

The task evaluator does not independently constrain maximum
insertion depth.

### 5.4 Seeds and reproducibility

Training seeds: 42, 43 and 44.

Evaluation seed ranges:

| Condition | Seeds |
|---|---|
| Clean | 127000 |
| XY-025 | 127100-127299 |
| XY-050 | 127400-127599 |
| XY-100 | 127700-127899 |
| XY-200 | 128000-128199 |
| YAW-10 | 128300-128499 |

The exact sampled values and reset observations are recorded in
the frozen scenario manifest.

All 4,004 primary traces were persisted in losslessly compressed
JSON artifacts and independently fingerprinted.

The benchmark runner supports recovery from completed,
fingerprint-verified episode artifacts under an unchanged
execution manifest.

## 6. Primary benchmark results

### 6.1 Robustness by condition

| Condition | P6 successes | P6 rate | Historical successes | All three P6 checkpoints succeed |
|---|---:|---:|---:|---:|
| Clean | 3/3 | 100% | 0/1 | 1/1 |
| XY-025 | 600/600 | 100% | 0/200 | 200/200 |
| XY-050 | 554/600 | 92.33% | 0/200 | 154/200 |
| XY-100 | 387/600 | 64.50% | 0/200 | 80/200 |
| XY-200 | 287/600 | 47.83% | 0/200 | 52/200 |
| YAW-10 | 571/600 | 95.17% | 0/200 | 171/200 |
| Total | 2,402/3,003 | 79.99% | 0/1,001 | 658/1,001 |

The pooled result describes the chosen experimental matrix.
It is not a deployment-distribution success estimate.

![Primary translation and yaw robustness](figures/week13/01_primary_robustness.svg)

### 6.2 Training seed sensitivity

| Condition | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Clean | 100% | 100% | 100% |
| XY-025 | 100% | 100% | 100% |
| XY-050 | 100% | 77% | 100% |
| XY-100 | 53% | 63% | 77.5% |
| XY-200 | 30.5% | 49% | 64% |
| YAW-10 | 85.5% | 100% | 100% |
| Overall | 73.83% | 77.82% | 88.31% |

The three independently trained checkpoints exhibit substantial
differences under larger positional perturbations.

Seed 44 achieved the strongest pooled primary success rate,
but no post-hoc checkpoint selection was performed.

Individual-checkpoint Wilson intervals are included for
randomized conditions. They describe scenario sampling for
fixed checkpoints, not uncertainty over the population of
possible trained policies.

No independent-binomial pooled confidence interval is claimed.

### 6.3 Primary failure outcomes

| Outcome | P6 | Historical BC |
|---|---:|---:|
| Success | 2,402 | 0 |
| Timeout | 510 | 0 |
| Geometric failure | 91 | 0 |
| Excessive force | 0 | 1,001 |
| Unsafe action | 0 | 0 |
| Sensor failure | 0 | 0 |

Timeouts account for 510/601, or 84.86%, of unsuccessful P6
evaluations.

The largest measured sampled wrist force was approximately
23.527 N for P6 and 601.140 N for the historical checkpoint.

The historical checkpoint was evaluated using the same frozen
runtime as P6. Its failure behavior should not be confused with
the original Week 12 runtime, which terminated after an unsafe
joint-target prediction.

The comparison measures the combined effect of the improved
representation and training configuration, not the isolated
causal effect of any single architectural change.

## 7. Exploratory horizon sensitivity

The primary horizon was retained at 8.16 seconds.

After observing the primary timeout count, a separate exploratory
study extended all 510 P6 timeout episodes to a maximum of
24 seconds.

Every extended trajectory exactly reproduced the recorded
primary physics and policy prefix, excluding horizon termination
metadata where applicable.

The original success and geometric-failure outcomes were retained.

| Horizon | Successes | Success rate | Recovered timeouts |
|---|---:|---:|---:|
| 8.16 s | 2,402/3,003 | 79.99% | 0 |
| 12.80 s | 2,554/3,003 | 85.05% | 152 |
| 16.32 s | 2,577/3,003 | 85.81% | 175 |
| 24.00 s | 2,665/3,003 | 88.74% | 263 |

![Horizon sensitivity](figures/week13/02_horizon_sensitivity.svg)

### 7.1 Extended results by condition

| Condition | Primary success | Extended success |
|---|---:|---:|
| Clean | 3/3 | 3/3 |
| XY-025 | 600/600 | 600/600 |
| XY-050 | 554/600 | 600/600 |
| XY-100 | 387/600 | 494/600 |
| XY-200 | 287/600 | 368/600 |
| YAW-10 | 571/600 | 600/600 |

Among the 510 extended episodes:

- 263 eventually succeeded.
- 52 terminated with geometric failure.
- 195 remained timed out.

No additional excessive-force, unsafe-action or sensor-failure
terminations occurred.

![Failure outcome distribution](figures/week13/03_failure_outcomes.svg)

The extended results establish that execution time contributed to
the primary failure rate.

They also establish that additional time alone is insufficient:
338 evaluations remained unsuccessful at the extended horizon.

The extension is post-hoc exploratory evidence and does not
replace the primary frozen benchmark.

## 8. Trajectory and failure diagnostics

The trajectory analysis covered all 3,003 primary P6 evaluations
and all 510 extended evaluations.

No additional simulation runs were required.

Measured quantities included insertion depth, lateral error,
final-window motion, normalized policy observations and wrist
force magnitude.

### 8.1 Original timeout patterns

| Final-second diagnostic pattern | Count | Recovered | Geometric failure | Persistent timeout |
|---|---:|---:|---:|---:|
| Positive axial progress | 433 | 238 | 2 | 193 |
| Stagnation proxy | 46 | 25 | 19 | 2 |
| Other unresolved | 31 | 0 | 31 | 0 |

Positive axial progress did not necessarily indicate progress
toward satisfying the complete success criterion.

The original diagnostic window was one second.

Stagnation and oscillation criteria were heuristic,
post-hoc diagnostic definitions rather than validated
physical failure mechanisms.

No timeout was assigned the oscillation-proxy category
under the selected diagnostic thresholds. This does not
exclude oscillation in individual joints or earlier periods.

### 8.2 Persistent timeout diagnostics

| Metric | Original timeout group | Persistent extended timeout group |
|---|---:|---:|
| Episode count | 510 | 195 |
| Median final insertion depth | 7.856 mm | 56.126 mm |
| Median final lateral error | 1.152 mm | 1.534 mm |
| Median final axial velocity | 2.756 mm/s | -0.118 mm/s |
| Median peak absolute normalized input | 4.300 | 12.551 |
| Median peak wrist force | 0.605 N | 15.416 N |
| Worst sampled wrist force | 17.434 N | 47.891 N |

The persistent group is an outcome-selected subset.
The group medians are descriptive and should not be interpreted
as a causal paired comparison.

![Representative recorded trajectories](figures/week13/06_representative_trajectories.svg)

![Normalized policy feature evolution](figures/week13/07_normalized_feature_evolution.svg)

Representative examples were selected deterministically using
median final insertion depth within their corresponding groups.

### 8.3 Compounding-error interpretation

The observations are consistent with closed-loop distribution
shift and inadequate recovery from unfamiliar states.

Persistent failures exhibit larger normalized observation
excursions, sustained alignment errors and elevated forces.

However, the benchmark does not include expert actions for
each visited learned-policy state.

Consequently, the measured task-space errors are not direct
expert-relative imitation errors.

A causal compounding-error mechanism is not established by
these trajectory observations alone.

This distinction motivates subsequent DAgger experiments,
where expert labels can be collected at policy-visited states.

### 8.4 Failure classification limits

Safety-related termination, geometric failure and timeout are
recorded simulator outcomes.

Stagnation and oscillation are diagnostic proxies.

Wrist force magnitude alone cannot identify individual collision
pairs, contact locations or contact-specific forces.

Contact-related physical causes are not independently verified
across the benchmark population. A subsequent single-episode
collision case study is documented in Section 15.

## 9. Excessive-depth and task-monitoring findings

The supplementary audit identified a significant limitation
in the current task evaluator.

The policy can reach the required insertion depth while its
lateral error remains above the success tolerance but below
the geometric failure threshold.

Since no independent maximum-depth condition exists, execution
can continue far beyond the required insertion depth.

### 9.1 Persistent timeout depth exceedance

| Observed depth threshold | Episodes exceeding threshold |
|---|---:|
| 10 mm | 171/195 |
| 15 mm | 161/195 |
| 20 mm | 150/195 |
| 30 mm | 150/195 |
| 50 mm | 150/195 |
| 60 mm | 0/195 |

Among persistent timeouts that reached the target depth,
the median remaining execution duration was approximately
17.368 seconds.

The median peak sampled force before reaching the target
was approximately 0.605 N, compared with 17.226 N after first
reaching it. These are descriptive group medians.

Joint 2 position was the dominant normalized feature in
all 195 persistent timeout trajectories.

This identifies a diagnostic priority, not a proven causal
mechanism.

### 9.2 Excessive depth in successful episodes

| Depth threshold | Primary successes | Delayed successes |
|---|---:|---:|
| Above 15 mm | 7/2,402 | 62/263 |
| Above 20 mm | 1/2,402 | 51/263 |
| Above 30 mm | 0/2,402 | 29/263 |
| Above 50 mm | 0/2,402 | 18/263 |

The maximum observed depth across the audited trajectories
was approximately 58.212 mm.

![Excessive-depth exceedance curves](figures/week13/08_excessive_depth.svg)

These episodes are valid successes under the frozen
mathematical task definition.

They do not necessarily represent desirable deployment behavior.

The audit establishes the need to distinguish task completion,
execution quality and independent safety compliance.

No physically safe maximum insertion depth was established.
The audit thresholds are exploratory diagnostics and must not
be interpreted as validated operating limits.

The primary benchmark criteria remain unchanged.

## 10. Reproduction workflow

### 10.1 Environment

The recorded execution environment included:

- Python 3.12.
- MuJoCo 3.12.0.
- Gymnasium 1.3.0.
- NumPy 2.5.2.
- PyTorch 2.15.0 CPU.
- uv-managed locked dependencies.
- Single-threaded numerical execution.
- MLflow tracking for model-development experiments.

The exact execution environment and source fingerprints
are retained in the external execution manifests.

Run commands from the repository root.

    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    export MPLBACKEND=Agg

    ROOT="$HOME/robustlearn-artifacts"
    PREVIOUS="$ROOT/experiments/week13/issue126"
    EXP="$ROOT/experiments/week13/issue127"
    CKPT="$ROOT/checkpoints/week13/reconstructed-baseline/best.pt"

### 10.2 Development experiments

The complete training and development reproduction commands
are documented in:

- bc_multiseed_training.md
- bc_normalization_controller_ablations.md
- bc_benchmark.md

The frozen selected-policy document provides the exact
checkpoint identities and SHA-256 fingerprints.

### 10.3 Primary benchmark

The following command is the recorded primary evaluation
invocation, excluding shell logging redirection.

    uv run --locked python -u \
        -m robustlearn.bc_robustness_benchmark \
        --protocol-root "$EXP/frozen-protocol" \
        --previous-root "$PREVIOUS" \
        --historical-checkpoint "$CKPT" \
        --dataset-root datasets/v0.1 \
        --output-dir "$EXP/held-out-benchmark"

For an independent new execution, use a fresh output directory.

Existing execution directories can be resumed only if their
execution manifests remain identical.

A later Git commit changes source provenance even when
simulation behavior is unchanged. Therefore, a new checkout
should not be assumed compatible with an existing run directory.

The exact frozen protocol and scenario JSON files are
preserved in Git and can be copied into a fresh protocol
directory as protocol.json and scenarios.json respectively.

Regenerating protocol provenance at a different Git revision
may change its fingerprint. Reproduction should use the
preserved frozen inputs rather than silently replacing them.

### 10.4 Supplementary horizon study

Recorded invocation:

    uv run --locked python -u \
        -m robustlearn.bc_horizon_sensitivity \
        --primary-root "$EXP/held-out-benchmark" \
        --protocol-root "$EXP/frozen-protocol" \
        --previous-root "$PREVIOUS" \
        --dataset-root datasets/v0.1 \
        --output-dir "$EXP/horizon-sensitivity"

This analysis requires the original verified primary
summary and traces.

### 10.5 Trajectory diagnostics

Recorded invocation:

    uv run --locked python -u \
        -m robustlearn.bc_trajectory_analysis \
        --primary-root "$EXP/held-out-benchmark" \
        --recovery-root "$EXP/horizon-sensitivity" \
        --protocol-root "$EXP/frozen-protocol" \
        --output-dir "$EXP/trajectory-analysis"

Use a fresh output directory for another analysis invocation.

### 10.6 Excessive-depth audit

The original exploratory audit source is preserved as:

    scripts/audit_bc_excessive_depth.py

The script accepts the experiment root as its positional
argument and reads the established artifact directory layout.

Run it in a separate reproduction workspace containing the
required summaries and traces to avoid replacing original
evidence.

    mkdir -p "$EXP/excessive-depth-reproduction"

    for name in held-out-benchmark horizon-sensitivity trajectory-analysis
    do
        ln -s "$EXP/$name" "$EXP/excessive-depth-reproduction/$name"
    done

    mkdir -p \
        "$EXP/excessive-depth-reproduction/excessive-depth-audit"

    uv run --locked python -u \
        scripts/audit_bc_excessive_depth.py \
        "$EXP/excessive-depth-reproduction"

The original physical feasibility audit is retained externally
with its fingerprint. Its initial inline generation script
was not preserved as a standalone repository module.

This is a remaining reproducibility limitation for the
preliminary feasibility investigation. The final scenario
generation and benchmark protocol are preserved in Git.

### 10.7 Scientific figures

Use the original verified evidence and a fresh output directory.

    uv run --locked --group tracking python -u \
        scripts/plot_bc_week13.py \
        --issue127 "$EXP" \
        --issue126 "$PREVIOUS" \
        --output "$EXP/figure-reproduction"

### 10.8 Consolidated evidence

    uv run --locked python -u \
        scripts/consolidate_bc_week13.py \
        --experiment-root "$EXP" \
        --output "$EXP/reproduced-publication-evidence.json"

The reporting scripts verify the recorded experimental
fingerprints.

A fresh experimental run may produce different provenance
fingerprints even if its physical outcomes match.

Those results require a separate comparison rather than
overwriting the frozen publication evidence.

## 11. Evidence integrity and artifact storage

The repository retains:

- Frozen policy selection and checkpoint identities.
- Frozen evaluation protocol.
- All 1,001 physical scenario definitions.
- Aggregate experimental results.
- All 4,514 primary and supplementary evaluation identities.
- Individual trace fingerprints.
- Scientific figures and figure input data.
- Experiment and reporting implementations.

The external artifact directory retains:

- Model checkpoints.
- MLflow tracking data.
- Full compressed rollout trajectories.
- Raw experimental summaries.
- Physical feasibility audit.
- Execution manifests.

All 4,514 final trace fingerprints were verified during
publication consolidation.

The 510 extended evaluations repeat primary timeout episodes
and are not additional independent physical scenarios.

Full raw artifact availability depends on external storage
and independent backup.

Fingerprints establish artifact integrity but not availability.

## 12. Roadmap acceptance assessment

| Requirement | Assessment |
|---|---|
| Credible reproducible BC benchmark | Met |
| Clean-condition task success >=80% | Met descriptively: 3/3 |
| Multiple training seeds | Met: three frozen checkpoints |
| >=200 episodes per randomized main condition | Met |
| Additional frozen small-offset generalization gate | Met: 200/200 per checkpoint |
| Offline versus closed-loop performance analysis | Met |
| Trajectory, force and normalized feature diagnostics | Met |
| Failure outcome classification | Met within recorded telemetry |
| Direct expert-relative compounding-error measurement | Not established |
| Broad robustness to noise, latency and model mismatch | Not evaluated |
| Physically validated maximum-depth safety limit | Not established |
| Real-robot execution | Not evaluated |

The nominal environment is deterministic and contains one
physical initial state. Three trained-policy evaluations
cannot provide a statistically strong population estimate.

The randomized conditions meet the evaluation budget and
provide substantially stronger physical scenario coverage.

The Week 13 credible benchmark acceptance gate is met, while
the broader deployment-oriented project goals remain open.

## 13. Limitations and future work

### Learned policy

- Improve recovery under larger positional perturbations.
- Reduce training-seed sensitivity.
- Improve alignment correction and execution efficiency.
- Investigate Joint 2 training support and policy sensitivity.
- Collect expert labels at policy-visited states using DAgger.
- Evaluate improvements on fresh, separately frozen scenarios.

### Independent runtime monitoring

- Establish physically justified maximum insertion depth.
- Add alignment-aware progression monitoring.
- Investigate retreat and recovery conditions.
- Monitor progress and sustained misalignment.
- Record contact-specific telemetry.
- Validate stopping behavior under controller and physics limits.

### Evaluation

- Retain the 8.16 second primary BC reference.
- Retain the 24 second exploratory recovery reference.
- Compare future methods using matched runtime conditions.
- Introduce fresh confirmatory scenarios after model changes.
- Extend robustness evaluation to noise, latency and model mismatch.
- Preserve successful and unsuccessful episodes consistently.

The extended horizon must not be interpreted as a replacement
for independent safety monitoring.

## 14. Final conclusion

Week 13 demonstrates that behavior cloning can learn the
simulated insertion task and generalize reliably to small
unseen fixture perturbations.

Residual action representation, appropriate feature selection
and training normalization were associated with substantially
improved closed-loop performance.

The experiments also demonstrate that offline validation error,
task success rate and force-limit termination counts are
insufficient on their own to establish deployment readiness.

The benchmark provides a measured reference for subsequent
DAgger experiments and identifies concrete weaknesses in
alignment recovery, execution efficiency and task monitoring.

The next milestone should build upon these findings without
retrospectively changing the frozen BC baseline.

## 15. Supplementary collision case study

Following visual inspection, the persistent timeout with the
largest achieved insertion depth was selected for a recorded-command
physics replay.

Episode identity:

    P6_H0_seed_42__xy_200__seed-128116

All 12,000 physics steps were replayed with zero measured discrepancy
in insertion depth, lateral error and wrist force.

The recorded contact audit identified five loaded geometry pairs
and retained 16,670 individual contact records.

### 15.1 Measured contact sequence

| Event | Simulation time |
|---|---:|
| Initial peg-left-wall contact | 4.898 s |
| Required insertion depth reached | 8.694 s |
| Left-finger/right-wall contact | 18.760 s |
| Right-finger/left-wall contact | 19.070 s |
| Peg-front-wall contact | 20.784 s |
| Final timeout | 24.000 s |

The peg reached the target depth with approximately 1.518 mm
lateral error, exceeding the 1 mm success tolerance.

Maximum observed insertion depth was 58.159 mm.

The finger collisions occurred substantially later than the initial
peg-wall interaction. They are evidence of additional mechanical
interference exposed by excessive insertion, rather than an
explanation of the initial misalignment.

No loaded peg-bottom contact was detected in this episode.

### 15.2 Identified collision geometries

| Geometry | Robot body | Peak summed normal load |
|---|---|---:|
| geom_68 | left_finger | 12.079 N |
| geom_76 | right_finger | 42.018 N |
| geom_77 | right_finger | 0.027 N |

At the peak geom_76 contact load, the simultaneous peg-tool force
sensor reading was approximately 1.254 N.

The maximum simulated penetration for the geom_76 collision pair
was approximately 0.917 mm.

Simulated contact penetration depends on the contact solver and
must not be interpreted as measured physical deformation.

### 15.3 Sensor coverage limitation

Both panda_wrist_force and panda_wrist_torque are attached to
the panda_wrist_ft site on the peg_tool body.

The colliding finger bodies are attached separately to the hand
and are outside the peg_tool subtree.

Consequently, finger contact loads are not directly within the
peg-tool force/torque measurement boundary.

Summed contact normal magnitudes and force sensor resultants
are distinct physical quantities and cannot be equated directly.

The existing 50 N force termination criterion therefore does not
constitute comprehensive whole-robot collision monitoring.

### 15.4 Engineering implications

Future development should investigate:

- Physically justified maximum insertion-depth constraints.
- Independent unintended robot-fixture collision monitoring.
- Appropriate whole-hand force/torque sensor placement.
- Gripper and tool assembly interference.
- Alignment-aware progression and retreat behavior.
- Expert recovery demonstrations for contact-rich policy states.

The original frozen benchmark and its outcome classifications
remain unchanged.

The case study concerns one deliberately selected extreme episode.
Its observations must not be generalized to all unsuccessful
episodes without additional evidence.

The full experimental contact records are retained externally.
The original inline collision-audit implementation was not
preserved as a standalone repository script.

The compact evidence and source fingerprints are available in
[bc_collision_case_study.json](bc_collision_case_study.json).
