# Week 14 — Prospective V2 recovery validation

## 1. Scope and decision

Issue #140 prospectively evaluates the recovery expert and provisional
screening established in issues #133 and #139.

The study uses the 45 mm V2 insertion task, frozen execution contracts,
fresh development scenarios and independent physical evidence
reconstruction.

**Decision: restricted go for initial-state demonstrations and
controlled unloaded recovery; no-go for unrestricted recovery
collection.**

Dataset acceptance remains a separate requirement. Actual V2
learner-visited recovery validation remains pending.

This is simulation development evidence, not hardware validation or
a universal recoverability guarantee.

## 2. Frozen task and protocol

The V2 contract uses:

- 45 mm target insertion depth and 50 mm excessive-depth boundary.
- 33-dimensional float32 learner observations.
- Seven-dimensional arm action targets.
- Absolute and residual action representations.
- A 2 ms physics timestep and 160 ms policy update interval.
- A 24-second original episode horizon (12,000 physics steps).
- Orientation-qualified, velocity-qualified, settled insertion success.
- An 80-physics-step success dwell requirement.
- A 50 N production wrist-force termination threshold.

The prospective study executes absolute arm targets. Historical P6
policies retain their original legacy observation and inference
semantics; the diagnostic experiment does not reinterpret them as
trained V2 policies.

The protocol and supplement were frozen before primary execution.
Their exact SHA256 fingerprints are recorded in the accompanying
machine-readable evidence.

There are 180 distinct primary physical scenarios and 220 primary
executions. The difference arises from matched evaluation of three
historical checkpoints on each of 20 physical scenarios.

An additional reserved confirmatory population remains untouched.

Known historical development and held-out scenario identities,
environment seeds and physical offsets were checked during provenance
and reset validation. These checks cover the available historical
registries, not every possible previously generated state.

## 3. Implementation architecture

The prospective recovery implementation comprises 15 modules.

| Component | Responsibility |
|---|---|
| Physical measurement and accounting | Record geometry, loads, motion and execution completeness |
| Protocol | Verify frozen scenario, reset and checkpoint provenance |
| Runner | Generate first matching handoff and execute screened recovery |
| Journal | Persist planned, incomplete and completed executions |
| Study executor | Bind frozen scenarios to persistent execution |
| Structural integrity | Reconstruct interval and physics-step accounting |
| Physical integrity | Independently reconstruct measurements and termination decisions |
| Combined evidence | Reconcile physical, timing, actuator and structural evidence |
| Aggregation and metrics | Preserve outcome denominators and physical summaries |
| Readiness gates | Enforce the frozen collection-domain criteria |
| Diagnostic guard | Assess admission and monitor every recovery physics boundary |
| Diagnostic execution and runtime | Reproduce handoffs and enforce guarded advancement |
| Diagnostic recovery | Execute raw expert candidates without accepting training labels |

These components distinguish execution integrity from physical success.
A failed insertion can be a valid, completely recorded experimental
result.

## 4. Study populations

| Cohort | Physical scenarios | Executions | Purpose |
|---|---:|---:|---|
| A | 60 | 60 | Initial-state expert validation |
| B | 100 | 100 | Controlled recovery validation |
| C | 20 | 60 | Matched historical learner diagnostics |
| D | Subset of B/C | 25 | Guarded counterfactual recovery |

Cohort D contains 26 excluded candidate states, one of which did not
meet the minimum remaining-horizon requirement.

Cohort D is not an independent additional physical scenario population.

For B and C, the handoff is the first matching queryable policy
boundary in the frozen regime. Selection is independent of the later
screening result and recovery outcome.

No failed generation or recovery execution is replaced. Recovery
retains the original episode horizon.

Historical checkpoint seeds 42, 43 and 44 are evaluated on matched
physical scenarios. Their executions must not be interpreted as
independent environmental samples.

## 5. Frozen acceptance criteria

Initial-state strata require at least ten completed trials and an
observed strict success rate of at least 90%.

Controlled recovery regimes require at least twenty eligible physical
recovery attempts and an observed strict success rate of at least 90%
among eligible handoffs.

Complete primary population and runtime integrity are mandatory.

The criteria are empirical development gates, not statistical proof
of a population success probability exceeding 90%.

Historical learner diagnostics and guarded counterfactual executions
cannot independently establish production collection support.

## 6. Initial-state expert results

| Stratum | Strict successes | Mean completion time |
|---|---:|---:|
| Near-nominal translation | 10/10 | 10.417 s |
| Moderate translation | 10/10 | 10.577 s |
| Challenging translation | 10/10 | 10.657 s |
| Rotation | 10/10 | 11.264 s |
| Moderate combined | 10/10 | 10.753 s |
| Challenging combined | 10/10 | 11.328 s |

All six initial-state strata satisfy the frozen empirical criteria.
All 60 executions pass independent evidence verification.

The supported domain is limited to the tested perturbation strata
under the frozen simulator, task and expert contracts.

## 7. Controlled recovery results

| Regime | Planned | Handoffs | Eligible | Successes |
|---|---:|---:|---:|---:|
| Unloaded approach | 20 | 20 | 20 | 20 |
| Loaded shallow | 20 | 6 | 6 | 6 |
| Loaded intermediate | 20 | 8 | 8 | 8 |
| Loaded deep | 20 | 6 | 0 | 0 |
| Loaded very deep | 20 | 5 | 0 | 0 |
| Total | 100 | 45 | 34 | 34 |

All 34 eligible recovery attempts succeed.

However, valid handoffs are generated in only 45 of 100 executions.
There are 51 classical generator command rejections, associated
with its configured lateral-force limit, and four other
no-handoff outcomes.

Only unloaded approach meets the frozen minimum eligible-attempt
count. Loaded shallow and intermediate recovery remain insufficiently
validated despite perfect observed conditional success.

The eleven deep or very-deep handoffs are excluded by the production
screen. They are not failed production recovery attempts.

## 8. Historical learner diagnostics

| Regime | Planned | Handoffs | Eligible | Successes |
|---|---:|---:|---:|---:|
| Unloaded approach | 12 | 12 | 12 | 12 |
| Loaded shallow | 12 | 2 | 2 | 2 |
| Loaded intermediate | 12 | 2 | 2 | 1 |
| Loaded deep | 12 | 8 | 0 | 0 |
| Loaded very deep | 12 | 7 | 0 | 0 |
| Total | 60 | 31 | 16 | 15 |

Observed success among eligible recoveries is 15/16, or 93.75%.
Unconditional pipeline success is 15/60, or 25%.

All three historical checkpoints produce five strict successes.
Four physical scenarios succeed across all three checkpoints,
one succeeds across two checkpoints, one succeeds for one
checkpoint and fourteen produce no strict pipeline success.

Historical learner-generated states expose important differences
in contact-state coverage and force amplification. However, the
controlled and historical populations differ in scenario design.
Differences cannot be attributed exclusively to generator type.

These results do not validate a trained V2 learner.

## 9. Guarded counterfactual recovery

All 26 excluded primary states are excluded for unsupported loaded
depth.

The diagnostic inventory is frozen before counterfactual execution.

Admission requires an exact replay of the original handoff, live
unsupported-candidate classification, permitted screening reasons,
loaded peg contact, depth below 45 mm, lateral error below 2 mm,
wrist force below 20 N, peg normal load below 25 N, tracking error
at most 0.03 rad, no unintended loaded contact and at least 2,000
remaining physics steps.

Diagnostic recovery uses a separate per-physics-boundary guard.
The production screening decision is recorded but explicitly bypassed
for admitted diagnostic candidates.

The guard prevents subsequent advancement after a detected violation.
It does not guarantee that the violating boundary itself cannot occur.

| Source/regime | Executed | Success | Timeout | Guard interruption |
|---|---:|---:|---:|---:|
| B / deep | 6 | 6 | 0 | 0 |
| B / very deep | 5 | 0 | 5 | 0 |
| C / deep | 8 | 3 | 2 | 3 |
| C / very deep | 6 | 0 | 1 | 5 |
| Total | 25 | 9 | 8 | 8 |

All 25 attempted replays reproduce the original handoff exactly.
All 130,411 guarded recovery boundaries pass evidence reconciliation.

The unassessed candidate, 140-C-018__seed-43, has only 1,200
remaining physics steps at handoff. No diagnostic physics is executed
for this candidate.

No diagnostic training labels are accepted.

## 10. Screening assessment

There are 50 eligible primary recovery executions, of which 49
succeed and one times out.

The empirical eligible failure fraction is 1/50 (2%).

Of 26 excluded candidates, 25 are assessable under the guarded
counterfactual procedure. Nine recover successfully.

The assessable false-exclusion fraction is therefore 9/25 (36%).
One candidate remains unassessed.

These are descriptive fractions under different execution contracts,
not population-level screening classifier error rates.

A successful counterfactual shows that the original excluded state
is recoverable under the tested procedure. A timeout or guard
interruption does not prove that the state is fundamentally
unrecoverable.

The eligible timeout is a false eligibility relative to strict
completion within the original horizon, not necessarily a failure
of the production safety classification.

## 11. Physical failure and load amplification

Across 50 screened primary and 25 diagnostic recovery executions:

| Group | Maximum wrist force | Maximum normal load |
|---|---:|---:|
| B / unloaded approach | 0.572 N | 0 N |
| C / unloaded approach | 0.582 N | 0 N |
| B / loaded shallow | 5.648 N | 6.665 N |
| C / loaded shallow | 10.761 N | 11.311 N |
| B / loaded intermediate | 20.204 N | 14.756 N |
| C / loaded intermediate | 26.329 N | 19.274 N |
| D / successful | 8.812 N | 5.970 N |
| D / guard interrupted | 20.978 N | 19.919 N |

Two screened primary recoveries reach or exceed the separate
20 N diagnostic wrist-force threshold. Neither exceeds the
50 N production termination threshold.

All eight diagnostic interruptions originate from historical
learner-generated states. Their initial wrist forces are
approximately 0.423 to 2.909 N.

Maximum observed diagnostic wrist-force amplification is 47.299
times the handoff load. Ratios are omitted for baseline loads
below 0.01 N; absolute load increases are also retained.

The maximum observed diagnostic wrist force is 20.978 N.
The measured overshoot illustrates the limitations of discrete
reactive monitoring.

Low instantaneous handoff force is not a sufficient predictor of
low subsequent recovery force.

Matched scenario 140-C-016 demonstrates that nearly identical
handoff depths can produce different recovery outcomes. Seeds 42
and 43 recover successfully, while seed 44 reaches the diagnostic
wrist-force limit.

This establishes dynamic load amplification, not the unique causal
mechanism behind each force transient.

## 12. Horizon-related failures

Nine recovery executions time out: one screened historical
recovery and eight diagnostic recoveries.

Five finish below the 45 mm target. Four reach the target depth
but fail strict settled-success requirements.

All nine record retreat below the fixture entrance before subsequent
reinsertion. The observed retreat-and-reinsertion strategy incurs
a substantial time cost.

The screened historical timeout 140-C-012__seed-42 starts with
11.2 seconds remaining and finishes at approximately 44.647 mm.
Its peak wrist force reaches 26.329 N.

Diagnostic case 140-C-015__seed-43 finishes at approximately
45.369 mm, with very small orientation error and low linear speed,
but does not complete strict success before the original horizon.

Geometric arrival must not replace settled, orientation-qualified
success. No episode horizon is extended retrospectively.

## 13. Evidence integrity and accounting

| Evidence category | Verified physics boundaries |
|---|---:|
| Cohort A | 324,978 |
| Cohort B | 432,092 |
| Cohort C | 422,584 |
| Primary total | 1,179,654 |
| Diagnostic exact generation replay | 113,200 |
| Guarded diagnostic recovery | 130,411 |
| Combined total | 1,423,265 |

All 220 primary executions and 25 diagnostic executions complete
their respective verification procedures.

All fourteen formal primary integrity counters are zero, including
uncaptured physics, uncertain accounting, query mutations, invalid
accepted labels and incorrect success classifications.

The full primary population retains every outcome:

| Outcome | Executions |
|---|---:|
| Strict success | 109 |
| Generator command rejected | 51 |
| No handoff | 33 |
| Screening excluded | 26 |
| Recovery timeout | 1 |

Independent verification reconstructs recorded measurements and
execution decisions. It does not constitute a second independent
physical experiment.

The evidence verifier does not independently reconstruct every
reset telemetry field or every commanded interpolation from first
principles. These limitations remain distinct from the completed
accounting and physical measurement checks.

## 14. Preserved verifier repair

During Cohort B, execution 140-B-037 exposed a mismatch between
the independent termination verifier's reason strings and the
production StopReason vocabulary.

Four divergent reason names were corrected. The independent physical
decision logic and production termination implementation were
not changed.

The repair also standardized reason comparisons for truncation
classification.

All 97 executions completed at the time were retrospectively
revalidated. The previous 96 reports were reproduced exactly,
and B-037 passed corrected verification with its original
orientation-unqualified-arrival outcome.

Original experimental outcomes and protected inputs remained
unchanged.

A later reporting assertion incorrectly assumed that recovery
accounting existed for a no-handoff execution. This reporting
defect was corrected without repeating simulation physics.

The failed attempts, repair diffs, revalidation results and
original source fingerprints remain part of the external evidence.

## 15. Formal readiness decision

The complete primary population was passed through
assess_primary_journal, including its independent evidence
reconstruction path.

| Domain | Formal or engineering decision |
|---|---|
| All six tested initial-state strata | Restricted go |
| Controlled unloaded recovery | Restricted go |
| Loaded shallow recovery | Insufficient prospective coverage |
| Loaded intermediate recovery | Insufficient prospective coverage |
| Loaded deep recovery | Retain exclusion |
| Loaded very-deep recovery | Retain exclusion |
| Unrestricted recovery collection | No-go |
| Actual V2 learner-visited collection | Pending |

Production screening thresholds and expert configuration are retained.

The supported recovery domain concerns recovery initiation.
Ordinary successful insertion demonstrations may naturally traverse
loaded states under the established execution contract.

The results do not authorize intentionally initiating recovery
from unsupported loaded handoffs.

## 16. Required downstream work

Issue #141 may collect and freeze the separate V2 demonstration
dataset within the supported domain, subject to dataset acceptance.

Issue #142 must train and evaluate a matched V2 behaviour-cloning
baseline using the new data and observation/action contracts.

Actual V2 learner-visited state recovery must then be prospectively
validated before DAgger learner-visited collection is authorized.

Historical P6 checkpoint diagnostics cannot substitute for this gate.

Any revised screening thresholds, time budgets or recovery strategy
must be evaluated separately. Reserved confirmatory scenarios are
not consumed by this development study.

## 17. Limitations

- Simulation evidence only; no hardware safety or deployment claim.
- Empirical development gates do not establish population reliability.
- The controlled generator has limited loaded-state coverage.
- Historical checkpoint executions are clustered by physical scenario.
- Motion and tracking are recorded continuously but are not independent
  prospectively stratified experimental dimensions.
- The selected handoff regimes do not cover every possible learner state.
- Guarded diagnostic execution differs from production recovery.
- Discrete runtime monitoring cannot eliminate all physical overshoot.
- Unsupported states are not proven universally unrecoverable.
- No actual V2-trained learner has been validated in this study.
- No diagnostic actions are accepted as training labels.

## 18. Evidence provenance and reproducibility

The accompanying week14_prospective_recovery_evidence.json contains
the frozen primary scenario identities, cohort summaries, physical
analysis distributions, readiness decision, integrity counters,
verifier repair summary and source artifact fingerprints.

The external evidence root is:

    ~/robustlearn-artifacts/experiments/week14/issue140

The primary and diagnostic artifact manifests contain 15,956 and
6,446 entries respectively.

The raw interval journals, detailed physical measurements,
orchestration scripts, diagnostic traces, frozen reserved population
and preserved failed investigations remain external to Git.

The compact repository evidence records the completed study.
It does not replace full raw-evidence reconstruction, and it cannot
alone reproduce the complete historical-policy experiment without
the external checkpoints and artifacts.

Repository-contained deterministic integration regressions exercise
representative frozen scenarios through the actual V2 simulator
and recovery runner. They require neither historical checkpoints
nor the external experiment directory.

Run:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest \
        tests/integration/test_week14_prospective_recovery_acceptance.py -v

These regressions are implementation checks, not new independent
prospective experimental samples.
