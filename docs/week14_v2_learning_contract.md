# Week 14 — V2 learning and execution contract

## 1. Scope and status

Issue: #139.

Base implementation: issue #133, merged through PR #138.

Task: orientation-aware, settled 45 mm square-peg insertion.

This contract establishes the observation, action, telemetry,
expert-candidate, execution and termination interfaces required
before collecting a new V2 demonstration dataset.

Development implementation, targeted validation and final local
Python repository validation are complete.

Remote CI acceptance and pull-request merge remain pending.

The historical V1 task, dataset, observation representation and
benchmark semantics are not replaced by this contract.

This work does not include demonstration dataset collection,
Behaviour Cloning training, DAgger training or hardware safety
certification.

## 2. Contract architecture

Production modules:

- `robustlearn/v2_telemetry.py`
- `robustlearn/v2_observation.py`
- `robustlearn/v2_action.py`
- `robustlearn/v2_actuator_context.py`
- `robustlearn/v2_termination.py`
- `robustlearn/v2_execution.py`
- `robustlearn/v2_expert.py`

Exact machine-readable contract definitions and SHA256 fingerprints
are retained in `week14_v2_contracts.json`.

Contract fingerprints identify declared interface semantics.
Source fingerprints separately identify implementation bytes.

Neither type of fingerprint authenticates an arbitrary physical
measurement or detached record.

## 3. Task and control timing

| Parameter | Value |
|---|---:|
| Target insertion depth | 45 mm |
| Maximum insertion depth | 50 mm |
| Success lateral tolerance | 1 mm |
| Failure lateral threshold | 2.2 mm |
| Success orientation tolerance | 0.5 degrees |
| Physics timestep | 2 ms |
| Physics frequency | 500 Hz |
| Policy interval | 160 ms |
| Policy frequency | 6.25 Hz |
| Interpolation duration | 100 ms |
| Remaining policy hold | 60 ms |
| Episode horizon | 24 s |
| Maximum physics intervals | 12000 |
| Maximum policy intervals before terminal handling | 150 |
| Maximum terminal hold | 1 s |
| Required qualified dwell | 160 ms |

The task profile is `panda_insertion_v2_45mm`.

Execution can interrupt a policy interval when monitored arrival
or another terminal condition occurs.

Terminal stabilization consumes the original episode budget.
It does not create an additional episode horizon.

## 4. Dual-source telemetry

Telemetry version: `v2_dual_source_telemetry_1`.

A completed transition contains two explicitly distinguished sources.

### Current integrated configuration

- Current joint positions and velocities.
- Current peg and receptacle geometry.
- Current spatial Jacobian.
- Current peg linear and angular velocity.
- Current depth and lateral displacement.
- Last applied arm actuator targets.

Current geometry is reconstructed using detached scratch MuJoCo data
with integration-state restoration, `mj_kinematics` and `mj_comPos`.

The live simulator is not forwarded or stepped to obtain these
kinematic quantities.

### Original transition measurements

- Original cached wrist force and torque.
- Original cached wrist rotation used for frame conversion.
- Original cached transition contacts.
- Cached joint-sensor positions and velocities.
- Applied full actuator command.

For a completed transition, the original measurement configuration
corresponds to the pre-integration configuration. The measurement
becomes available at the completed transition boundary.

These sources are explicitly not simultaneous measurements of a
single physical configuration.

Reset measurements originate from reset-forward initialization.
They do not represent an already executed physics interval.

### Evidence

Matched telemetry investigations covered 9645 physics transitions,
including 449 loaded-contact boundaries.

Cached joint measurements matched pre-integration joint states,
while synchronized current kinematics matched post-integration states.

Recomputed dynamics produced different force, torque and contact
measurements from the original cached transition measurements.

There were 102 contact-pair discrepancies between cached and
recomputed measurements in the matched replay investigation.

The selected kinematics-only synchronization method reproduced the
reference geometry and spatial Jacobians in the tested trajectories.

Kinematics without the required center-of-mass position calculation
did not reproduce the reference Jacobians.

The production telemetry replay reproduced the tested reference
trajectories without modifying live integration state during capture.

These are simulator consistency measurements, not hardware
ground-truth or real-time scheduling guarantees.

## 5. Learner observation

Observation version: `v2_o33_2`.

Shape: `(33,)`.

Storage dtype: `float32`.

All values must be finite.

Indices below use zero-based, half-open intervals.

| Indices | Dimension | Feature | Unit |
|---|---:|---|---|
| 0:7 | 7 | Current joint position | rad |
| 7:14 | 7 | Current joint velocity | rad/s |
| 14:17 | 3 | Receptacle center minus peg tip, world frame | m |
| 17:20 | 3 | Original transition wrist force, world frame | N |
| 20:23 | 3 | Original transition wrist torque, world frame | Nm |
| 23:26 | 3 | Square-symmetry orientation error, world frame | rad |
| 26:33 | 7 | Previous applied arm targets | rad |

The observation is detached and carries schema and telemetry-contract
fingerprints, physics-step provenance and measurement timing.

Detached observations validate their timestamps and exact float32
value representation.

Tracking error is derivable as previous commanded joint targets
minus current measured joint positions.

It is not appended as a redundant additional feature.

### Square-peg symmetry

Orientation correction selects the nearest of four equivalent
square-peg orientations separated by 90-degree rotations.

The representation is symmetry-aware rather than a raw yaw scalar.

Symmetry-selection ties are deterministic for identical inputs.
Discontinuities can occur at boundaries between equivalent
orientation choices.

### Observation investigation

Candidate representations included:

- O10: historical position-only input.
- O23: historical canonical input.
- O26: O23 plus orientation correction.
- O33: O26 plus previous arm targets.
- O35: diagnostic O33 plus privileged contact information.

Five controlled yaw resets produced identical O10 and O23 inputs
despite requiring different orientation-aware expert targets.

There were eight conflicting exact-equality pairs in the ten
reset-state comparisons.

Adding orientation information resolved these demonstrated exact
aliases.

The historical learner-state investigation included 2555 candidate
labels. O10 and O23 exhibited 69 conflicting exact-observation pairs.
O26, O33 and O35 exhibited no such conflicting pairs in that corpus.

A separate controlled previous-command investigation produced 552
conflicting O26 pairs. Appending previous commands resolved those
demonstrated conflicts in O33.

These results motivate O33 as the initial V2 learner representation.
They do not establish universal state sufficiency or Markovianity.

## 6. Privileged information and remaining aliasing

O33 excludes explicit simulator contact identities and normal loads.

The recovery expert uses additional physical-state information,
including:

- Peg-fixture contact identities.
- Contact-force measurements.
- Spatial Jacobian.
- Task geometry and physical-state classification.
- Bound actuator configuration.

A controlled detached-state investigation demonstrated identical O33
observations with different privileged contact information and
different expert decisions.

The synthetic contact changed the expert phase from insertion to
retreat and changed the absolute joint target by approximately
0.00624 rad in its largest component.

This demonstrates a remaining structural aliasing possibility.
It does not establish its frequency in physically realized V2
learner trajectories.

Explicit simulator contact features remain expert-only.

Deployment of O33 requires suitable joint sensing, robot kinematics,
fixture-pose estimation, wrench sensing and command-history tracking.
Actual hardware availability, calibration, synchronization and
accuracy remain unverified.

## 7. Action contract

Action version: `v2_joint_target_action_1`.

Dimension: seven ordered Panda arm joint targets.

Units: radians.

Both action modes use float64 physical conversion.

### Absolute mode

The represented action is the requested absolute arm joint target.

### Residual mode

The represented action is the requested absolute target minus the
current joint positions from canonical observation indices 0:7.

Decoding adds the residual to those same canonical positions.

The residual reference is not the previous command.

Normalization belongs to a separately versioned training contract.
No implicit normalization or clipping is performed by this interface.

Invalid dimensions, nonfinite values and decoded targets outside
actuator limits are rejected.

Absolute and residual execution equivalence was demonstrated for
the tested expert-generated trajectories.

Equivalent physical execution does not imply equivalent learning
performance or optimization behaviour.

## 8. Actuator context

Actuator-context version: `v2_actuator_context_1`.

The immutable context contains:

- Seven ordered arm actuator IDs.
- Complete eight-actuator lower command limits.
- Complete eight-actuator upper command limits.
- Derived arm-specific command limits.
- Deterministic configuration fingerprint.

Every successfully evaluated execution boundary carries the context.

The expert verifies exact arm-configuration correspondence against
the context contained in its query boundary.

The recorded full actuator command must satisfy the context bounds,
including the non-arm actuator.

The expert candidate includes the boundary context fingerprint.

This establishes configuration correspondence, not complete model
identity or cryptographic authenticity.

The caller must respect exclusive runtime ownership of simulator
advancement and must not arbitrarily mutate the live model.

## 9. Execution and sampling semantics

Execution version: `v2_monitored_execution_3`.

The runtime owns reset, policy scheduling, physics stepping,
sample capture, independent monitoring and terminal holding.

A policy decision uses the exact current observation object.

Stale observation objects, including equivalent observations from
earlier resets, are rejected.

An execution boundary contains:

- Detached telemetry.
- Canonical O33 observation.
- Independent termination decision.
- Immutable actuator context.

An action starts from the previously applied full command.

Arm targets are interpolated over 50 physics intervals, followed
by up to 30 additional hold intervals.

Non-arm actuator commands remain unchanged.

Every physics boundary is independently monitored.

Qualified arrival interrupts the policy schedule and freezes the
last actually applied full actuator command.

The requested action, requested absolute target, planned schedule,
attempted physics intervals and captured valid transitions are
distinguished in execution accounting.

Simulator-time advancement provides independent accounting of
observed completed physics intervals.

Confirmed physics advancement without a valid captured boundary
is reported separately.

Unexpected advancement is represented explicitly as accounting
uncertainty rather than silently inferred as successful execution.

Invalid boundaries are excluded from captured valid transitions.
Invalidation withdraws the current execution observation and
requires reset before further execution.

Simulator-time accounting does not prove actual execution history
under arbitrary external mutation.

## 10. Independent termination

Termination version: `v2_orientation_settled_termination_1`.

Geometric insertion alone is insufficient for V2 success.

Qualified arrival requires:

- Insertion depth at least 45 mm.
- Lateral error at most 1 mm.
- Square-symmetry orientation error at most 0.5 degrees.

Arrival must occur without a higher-priority failure condition.

The runtime then preserves the last applied full actuator command
during terminal stabilization.

Qualified dwell additionally requires:

- Peg linear speed at most 0.5 mm/s.
- Peg angular speed at most 0.5 degrees/s.
- Continuous qualification over 80 elapsed physics intervals.

Velocity qualification loss resets the dwell counter.
Loss of qualified arrival terminates the episode as a failure.

### Stop precedence

1. Invalid state.
2. Excessive insertion depth.
3. Wrist-force limit.
4. Unintended loaded contact.
5. Lateral task failure.
6. Orientation-unqualified geometric arrival.
7. Loss of qualified arrival.
8. Successful settled insertion.
9. Episode-horizon truncation.
10. Terminal-hold-budget truncation.

Success precedes timeout when both occur at the same valid boundary.

Depth, wrist force and unintended contact monitoring operate
independently of expert screening.

The wrist-force termination threshold is 50 N.

Unintended contact is considered loaded when its recorded force
magnitude reaches 0.01 N.

The depth and lateral-failure thresholds are evaluated according to
the precise production termination contract.

The monitor operates on sampled simulator boundaries. It does not
guarantee continuous-time collision detection or hardware safety.

There is no separate runtime peg-normal-load termination threshold
or wrist-torque termination threshold in this contract.

The expert screening thresholds must not be confused with runtime
termination thresholds.

## 11. Settling investigation

Holding the previous applied command was evaluated against holding
the current measured joint position.

In the initial nominal experiment, the previous-command hold
stabilized the peg without violating the monitored limits, but
orientation qualification was not satisfied.

The measured-position hold exceeded the 50 mm insertion-depth
limit in that experiment.

The selected strategy therefore preserves the last applied command.

Subsequent orientation-aware experiments achieved qualified arrival
and the selected 160 ms dwell in all eight controlled scenarios.

The chosen dwell configuration is a development-validated
engineering threshold, not a statistically optimized parameter.

## 12. Screened expert candidates

Expert-label version: `v2_screened_expert_candidate_3`.

The historical recovery algorithm is reused through an explicit
adapter from the V2 execution boundary.

The expert has no live simulator access.

Queries are supported during active approach, not during terminal
settling, dwell or completed episodes.

The expert may return a structural action candidate or an
action-free abstention.

Screening configuration:

| Parameter | Value |
|---|---:|
| Loaded-contact threshold | 0.01 N |
| Maximum supported loaded insertion depth | 15 mm |
| Maximum supported loaded lateral error | 1.5 mm |
| Maximum supported peg normal load | 25 N |

The exact recovery and screening parameters are retained in the
machine-readable contract.

Malformed telemetry, inconsistent boundary components, invalid
actuator context and unsupported recovery states cannot produce
a valid screened action candidate under the tested rejection cases.

A structural candidate is not an accepted training label.

The candidate-generation interface always reports
`accepted_for_training=False`.

Dataset admission must be implemented and validated separately.

A detached historical boundary may be queried intentionally.
The expert does not authorize that boundary for current execution.

## 13. Development closed-loop evidence

The pre-actuator-binding production implementation was evaluated
using six standard development conditions and two selected
loaded-contact control histories.

Both absolute and residual action representations were exercised.

| Experiment | Executions | Successful | Physics intervals |
|---|---:|---:|---:|
| Standard closed-loop insertion | 12 | 12 | 66164 |
| Loaded-contact recovery | 4 | 4 | 32346 |
| Total | 16 | 16 | 98510 |

Across these executions:

- 1096 structural expert candidates were generated.
- 1096 approach-query nonmutation checks passed.
- 2842 frozen terminal-command checks passed.
- Eight paired action-representation outcome comparisons matched.
- No execution errors were recorded.
- No uncaptured physics advancement was recorded.
- No accounting uncertainty was recorded.
- No training labels were accepted.

These experiments used execution contract version 2 and expert
candidate contract version 2, before actuator-context binding.

The corresponding historical fingerprints must remain associated
with this evidence.

### Contact recovery

The selected yaw handoff occurred at physics step 1840 with
approximately 2.954 N peg normal load.

The selected combined handoff occurred at physics step 2240 with
approximately 1.369 N peg normal load.

Both supported recovery conditions produced retreat candidates.

The peg was withdrawn beyond the receptacle opening before
alignment correction and reinsertion.

All four executions completed qualified settled insertion.

The contact handoffs were selected retrospectively from development
diagnostics and are not prospective validation cases.

### Preserved failed investigations

The first contact-recovery experiment selected a yaw policy boundary
without verifying that loaded contact persisted until that boundary.

The follow-up diagnostic identified an eligible loaded boundary and
established exact command and depth correspondence with the
historical prefix.

A subsequent experiment incorrectly required exact equality after
a metres-to-millimetres-to-metres conversion.

The numerical diagnosis reproduced rounding differences with
maximum magnitude approximately 3.47e-18 m.

Direct comparison of original SI-valued telemetry eliminated the
discrepancy without relaxing the acceptance requirement.

Both failed experiments remain preserved as development evidence.

## 14. Current implementation regression validation

The current actuator-bound execution and expert contracts were
validated independently of the earlier development experiments.

Targeted results:

- 187 V2 unit tests passed.
- Four permanent simulation integration tests passed.
- Five synthetic contact rejection regressions passed.
- 27 actuator-context regressions passed.
- Ruff passed.
- Strict mypy passed for 17 V2 source and test files.
- Production mypy passed for 77 source files.

The five contact rejection and 27 actuator-context cases are
included in the 187 unit tests, not additional tests.

Permanent integration results:

| Scenario | Mode | Terminal step | Final depth |
|---|---|---:|---:|
| Nominal | Absolute | 5208 | 45.369465 mm |
| Combined translation and yaw | Residual | 5686 | 45.371068 mm |
| Loaded yaw | Absolute | 7768 | 45.370076 mm |
| Loaded combined | Residual | 8405 | 45.371730 mm |

All four cases completed the required 80-interval qualified dwell.

The contact integration tests regenerate the classical approach
through the monitored runtime. They do not require recorded
experiment commands or external artifact files.

Exact terminal-step correspondence is a regression assertion for
the tested software environment and controlled conditions.
Cross-platform bitwise reproducibility has not been established.

## 15. Issue acceptance assessment

| Requirement | Development status |
|---|---|
| Explicit versioned observation schema | Implemented and tested |
| Opposite-yaw observation aliasing | Demonstrated cases resolved |
| Remaining observation insufficiency | Investigated and documented |
| Privileged expert information separated | Implemented |
| Observation/action temporal correspondence | Implemented and tested |
| Nonmutating simulator queries | Tested |
| Orientation-unqualified success rejected | Tested |
| Independent runtime monitoring | Implemented and tested |
| Invalid states cannot become accepted labels | Tested candidate interface |
| Absolute/residual target consistency | Tested |
| Historical V1 semantics preserved | Source integrity verified |
| Targeted unit and integration validation | Passed |
| Full local Python repository validation | Passed |
| Remote CI and merge acceptance | Pending |

## 16. Remaining limitations and subsequent work

The development results do not establish a general recovery success
probability, complete observation sufficiency or hardware readiness.

O33 retains demonstrated synthetic contact-dependent aliasing.

The recovery screening envelope is development-derived and requires
prospective evaluation.

The monitor validates sampled boundary quantities but does not
authenticate contact identity or prove every possible detached
physical-field relationship.

The actuator context does not protect against arbitrary external
model mutation.

Hardware fixture sensing, wrench calibration, time synchronization,
controller tracking and safety mechanisms remain unverified.

Subsequent work proceeds through:

- Issue #140: prospective recovery validation.
- Issue #141: collect and freeze a V2 demonstration dataset.
- Issue #142: train and evaluate a matched V2 BC baseline.
- Subsequent DAgger runtime, aggregation and iterative training.

No V2 BC or DAgger performance claim is made by this contract.

## 17. Reproducibility

Run the permanent targeted validation from the repository root:

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest tests/unit/test_v2_*.py -q

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest tests/integration/test_v2_learning_contract.py -v

    uv run --locked ruff check robustlearn/v2_*.py tests/unit/test_v2_*.py tests/integration/test_v2_learning_contract.py

    uv run --locked mypy robustlearn/v2_*.py tests/unit/test_v2_*.py tests/integration/test_v2_learning_contract.py

    uv run --locked mypy robustlearn

Experimental artifacts are retained outside the repository.
The evidence manifest records their local provenance and content
fingerprints.

Permanent repository tests do not require access to those artifacts.

## 18. Final local repository validation

The final local pre-commit validation covered the complete Python
repository and all new V2 source and test modules.

| Validation | Result |
|---|---:|
| Full pytest passing tests | 1696 |
| Skipped tests | 3 |
| Warnings | 4 |
| Test failures | 0 |
| Full repository Ruff | Passed |
| Production mypy | 77 source files passed |
| Issue-specific strict mypy | 17 source and test files passed |
| New V2 unit tests | 187 passed |
| New V2 simulation integration tests | 4 passed |

The historical baseline contained 1505 passing tests.

The additional 191 V2 regression tests account for the complete
increase in the passing test count.

The three skipped tests require CUDA, which was unavailable in
the local validation environment.

The four warnings correspond to the existing MLflow/SQLAlchemy
deprecation warning and Gymnasium environment-checker warnings.

No additional warnings were reported relative to the historical
baseline.

All 23 intended changed files were fingerprinted before validation
and verified unchanged afterward.

The final acceptance-metadata update changes only this document
and its evidence manifest. Production code, tests and machine-readable
contract definitions remain unchanged.

The final validation environment was:

- Python 3.12.3.
- MuJoCo 3.12.0.
- Gymnasium 1.3.0.
- NumPy 2.5.2.
- PyTorch 2.15.0+cpu.
- Pytest 8.4.2.
- Linux x86_64.

Remote Python and ROS CI results are not established by this local
validation.

No prospective recovery, GPU execution or hardware validation
claim is made by this acceptance record.
