# BC Observation Shift and Early Error Amplification

Issue: #124

## Objective

Diagnose the reproducible Week 12 unsafe-action failure
using the original checkpoint, frozen training distributions,
recorded rollout observations and offline sensitivity experiments.

## Reproduction

The original checkpoint was lost from temporary storage.
Deterministic retraining reproduced its exact SHA-256 fingerprint,
historical trajectory and rejected-action diagnostics.

See `bc_baseline_reconstruction.json` for recovery evidence.

From the repository root, using the recovered checkpoint:

```bash
ROOT="$HOME/robustlearn-artifacts"
EXP="$ROOT/experiments/week13/issue124"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --locked python -m robustlearn.bc_diagnostics \
  --checkpoint "$ROOT/checkpoints/week13/reconstructed-baseline/best.pt" \
  --dataset-root datasets/v0.1 \
  --rollout "$EXP/reconstructed-rollout-seed2026.json" \
  --output-dir "$EXP/diagnostics"
```

## Integrity and repeatability

- Dataset SHA-256: `eb28d409db76e18c6a8e6f6f0ccb49429f0271d4bf8a6f16881637ae0dd5db3f`
- Checkpoint SHA-256: `d3497a3438e183130a66646856fc59c3bc406b4663add17b450791558f2c21b9`
- Training samples: 2573
- Initial demonstration samples: 65
- Frozen snapshot verification: passed.
- Recomputed training normalization exactly matches the checkpoint.
- Recorded policy predictions reproduced exactly.
- Two diagnostic executions produced byte-identical JSON and CSV files.

## Observation distribution shift

| Metric | Before first action | After first action |
|---|---:|---:|
| Observation time (s) | 0.000 | 0.010 |
| Maximum absolute z-score | 184.811 | 1190.237 |
| Features outside training range | 6/23 | 15/23 |
| Features outside initial demonstration range | 14/23 | 16/23 |
| Joint-6 target (rad) | 0.798382 | -7.325173 |
| Action accepted | Yes | No |

The maximum absolute normalized deviation increased by
a factor of 6.440
following one executed transition.

Substantial mismatch was already present before policy execution.
The observations establish early distribution-shift amplification,
not long-horizon compounding-error behavior.

## Per-feature evolution

| Feature | Unit | Initial z | Second z | Change in absolute z |
|---|---|---:|---:|---:|
| joint_position_1 | rad | 0.943 | 0.156 | -0.787 |
| joint_position_2 | rad | -4.300 | -4.471 | 0.172 |
| joint_position_3 | rad | -1.454 | -1.872 | 0.418 |
| joint_position_4 | rad | -0.354 | -0.513 | 0.159 |
| joint_position_5 | rad | 0.937 | -0.226 | -0.711 |
| joint_position_6 | rad | 0.676 | 0.685 | 0.009 |
| joint_position_7 | rad | -0.572 | -3.655 | 3.083 |
| joint_velocity_1 | rad/s | -0.238 | -149.148 | 148.910 |
| joint_velocity_2 | rad/s | 3.087 | -22.660 | 19.574 |
| joint_velocity_3 | rad/s | -0.321 | -108.917 | 108.597 |
| joint_velocity_4 | rad/s | -0.274 | -147.798 | 147.524 |
| joint_velocity_5 | rad/s | -4.076 | -300.030 | 295.954 |
| joint_velocity_6 | rad/s | -2.651 | 2.845 | 0.194 |
| joint_velocity_7 | rad/s | -0.158 | -571.919 | 571.760 |
| relative_position_x | m | 0.424 | 3.172 | 2.748 |
| relative_position_y | m | -0.086 | 3.496 | 3.411 |
| relative_position_z | m | -1.055 | -0.867 | -0.188 |
| wrist_force_x | N | -70.743 | -748.104 | 677.360 |
| wrist_force_y | N | -39.898 | -814.422 | 774.525 |
| wrist_force_z | N | -184.811 | -916.771 | 731.960 |
| wrist_torque_x | Nm | -30.419 | -557.933 | 527.515 |
| wrist_torque_y | Nm | 48.734 | 550.358 | 501.625 |
| wrist_torque_z | Nm | 1.152 | 1190.237 | 1189.085 |

Small training-derived scales amplify physical deviations.
Wrist wrench features dominate the largest observed normalized
deviations, with additional substantial joint-velocity deviations.

## Training source composition

| Source | Training frames |
|---|---:|
| scripted | 2540 |
| teleop | 33 |

## Demonstration timing

| Source | Intervals | Minimum (s) | Median (s) | Maximum (s) | Nonpositive |
|---|---:|---:|---:|---:|---:|
| scripted | 2476 | 0.118336 | 0.159969 | 0.161605 | 0 |
| teleop | 32 | 0.520565 | 1.929653 | 19.040697 | 0 |

The BC evaluation control interval is 0.01 seconds.
Recorded demonstration intervals are not automatically equivalent
to controller update periods or physics integration timesteps.

## First-action target displacement

| Joint | Training p99 (rad) | Training max (rad) | First rollout command (rad) | Outside training range |
|---|---:|---:|---:|---|
| 1 | 0.000576 | 0.001017 | 0.009003 | Yes |
| 2 | 0.010380 | 0.010588 | 0.002871 | No |
| 3 | 0.000550 | 0.000966 | 0.007746 | Yes |
| 4 | 0.012259 | 0.012672 | 0.461274 | Yes |
| 5 | 0.000454 | 0.000459 | 0.007766 | Yes |
| 6 | 0.006164 | 0.006234 | 0.772408 | Yes |
| 7 | 0.001114 | 0.001940 | 0.052272 | Yes |

Displacements represent absolute target-minus-observation
magnitudes, not measured physical movement or achieved velocity.
An actuator-limit-valid command can still be outside the
demonstrated command-displacement distribution.

## Rejected action

| Joint | Target (rad) | Lower limit | Upper limit | Violation (rad) |
|---|---:|---:|---:|---:|
| 1 | -0.117108 | -2.897300 | 2.897300 | 0.000000 |
| 2 | -0.158931 | -1.762800 | 1.762800 | 0.000000 |
| 3 | -0.089299 | -2.897300 | 2.897300 | 0.000000 |
| 4 | -1.649559 | -3.071800 | -0.069800 | 0.000000 |
| 5 | -0.052025 | -2.897300 | 2.897300 | 0.000000 |
| 6 | -7.325173 | -0.017500 | 3.752500 | 7.307673 |
| 7 | -1.269605 | -2.897300 | 2.897300 | 0.000000 |

The existing actuator-limit check rejected the second command
before application. No safety behavior was modified.

## Offline feature-group sensitivity

| Feature group replaced with training mean | Joint-6 target (rad) | Change (rad) |
|---|---:|---:|
| joint_position | -7.384191 | -0.059017 |
| joint_velocity | -6.591667 | 0.733506 |
| relative_position | -7.326944 | -0.001771 |
| wrist_force | -3.553618 | 3.771555 |
| wrist_torque | -4.715346 | 2.609828 |
| wrist_wrench | -0.095474 | 7.229699 |

Replacing the complete wrist wrench reduced the joint-6
limit violation from 7.307673
to 0.077974 rad,
a reduction of 98.9330%.

The modified prediction still violated the joint-6 lower limit.
No modified observation or resulting command was executed.

The intervention demonstrates model sensitivity to wrench inputs.
It does not prove a safe controller correction or closed-loop
task success. Group interventions overlap and are not additive.

## Sensor-frame provenance

Both historical demonstration collectors and the current adapter
use the intended world-oriented force and torque convention.
Task-relative position subtraction conventions also agree.

See `bc_sensor_frame_audit.md` for historical source references.

Historical numerical sensor equivalence remains unverified.
A simple coordinate-frame mismatch is not supported by the audit.

## Measured conclusions

- Observation mismatch exists before the first policy action.
- Normalized observation deviations increase after one transition.
- Wrench features exhibit extreme normalized deviations.
- Offline wrench replacement substantially changes the unsafe prediction.
- The original normalization statistics were restored correctly.
- The actuator-limit rejection prevented the second command.

## Unresolved causal hypotheses

- Historical versus current sensor numerical equivalence.
- Controller gains, execution semantics and dynamics differences.
- Sampling and sensor synchronization differences.
- Insufficient training coverage of transient states.
- Effects of alternative normalization strategies.

Only one environment transition was executed.
Long-horizon compounding-error dynamics cannot be inferred.

## Implications for issue #125

Evaluate controlled normalization and controller interventions
against the unchanged original baseline.

Preserve raw prediction and safety diagnostics.
Do not classify lower actuator-limit violation alone as success.
Report task completion, forces, termination reasons and
explicit evaluation-condition coverage.

## Preserved evidence

- `bc_baseline_reconstruction.json`
- `bc_observation_shift_evidence.json`
- `bc_sensor_frame_audit.md`

The frozen dataset, original checkpoint, policy inference,
training implementation and baseline rollout remain unchanged.
