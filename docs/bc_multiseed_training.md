# Week 13 BC Multi-seed Training and Model Selection

Issue: #126

## Objective

Evaluate whether consistent normalization, observation selection,
residual actions and hyperparameter tuning improve closed-loop insertion.

## Experimental scope

- Frozen dataset v0.1 and canonical splits unchanged.
- 39 complete training runs across seeds 42, 43 and 44.
- 78 best/final checkpoint fingerprints verified.
- 39 distinct MLflow run IDs.
- 480 unique development evaluations across six scenarios.
- 226 successful development evaluations.
- Two runtime configurations evaluated under matched conditions.
- Held-out data and scenarios excluded from candidate selection.

## Representation study

| Representation | Mean MAE (rad) | MAE std (rad) | RMSE (rad) |
|---|---:|---:|---:|
| P5_residual_no_wrench | 0.000102909 | 0.000000719 | 0.000254172 |
| P4_residual | 0.000103157 | 0.000003169 | 0.000254945 |
| P6_residual_position_only | 0.000152539 | 0.000001765 | 0.000313949 |
| P1_robust_normalization | 0.000445350 | 0.000012634 | 0.000921053 |
| P2_no_wrench | 0.000459225 | 0.000023191 | 0.000967442 |
| P3_position_only | 0.000510122 | 0.000005082 | 0.001057344 |
| P0_original | 0.000769905 | 0.000026371 | 0.001677699 |

## Initial shifted closed-loop comparison

| Representation | Runtime | Success | Force | Unsafe | Geometric | Timeout |
|---|---|---:|---:|---:|---:|---:|
| P0_original | R0_raw | 0/15 | 10 | 5 | 0 | 0 |
| P1_robust_normalization | R0_raw | 0/15 | 6 | 5 | 4 | 0 |
| P2_no_wrench | R0_raw | 0/15 | 10 | 1 | 4 | 0 |
| P3_position_only | R0_raw | 0/15 | 5 | 1 | 5 | 4 |
| P4_residual | R0_raw | 12/15 | 0 | 0 | 0 | 3 |
| P5_residual_no_wrench | R0_raw | 8/15 | 0 | 0 | 0 | 7 |
| P6_residual_position_only | R0_raw | 15/15 | 0 | 0 | 0 | 0 |
| historical_week12 | R0_raw | 0/5 | 5 | 0 | 0 | 0 |
| P0_original | R1_displacement_constrained | 0/15 | 4 | 0 | 11 | 0 |
| P1_robust_normalization | R1_displacement_constrained | 0/15 | 0 | 0 | 15 | 0 |
| P2_no_wrench | R1_displacement_constrained | 0/15 | 1 | 0 | 12 | 2 |
| P3_position_only | R1_displacement_constrained | 0/15 | 0 | 0 | 6 | 9 |
| P4_residual | R1_displacement_constrained | 12/15 | 0 | 0 | 0 | 3 |
| P5_residual_no_wrench | R1_displacement_constrained | 8/15 | 0 | 0 | 0 | 7 |
| P6_residual_position_only | R1_displacement_constrained | 15/15 | 0 | 0 | 0 | 0 |
| historical_week12 | R1_displacement_constrained | 0/5 | 0 | 0 | 5 | 0 |

## Hyperparameter search

| Setting | Learning rate | Batch size |
|---|---:|---:|
| H0 | 0.0003 | 256 |
| H1 | 0.0001 | 256 |
| H2 | 0.001 | 256 |
| H3 | 0.0003 | 128 |

P4 and P6 were chosen from development closed-loop success.
All other training parameters remained fixed.
The epoch budget was fixed, not the optimizer-update budget.

| Configuration | Mean MAE (rad) | MAE std (rad) | RMSE (rad) |
|---|---:|---:|---:|
| hyperparameter_H2__P4_residual__lr-0.001__batch-256 | 0.000091591 | 0.000002723 | 0.000230343 |
| hyperparameter_H3__P4_residual__lr-0.0003__batch-128 | 0.000097306 | 0.000002720 | 0.000239020 |
| representation__P4_residual__lr-0.0003__batch-256 | 0.000103157 | 0.000003169 | 0.000254945 |
| hyperparameter_H1__P4_residual__lr-0.0001__batch-256 | 0.000107206 | 0.000001594 | 0.000270553 |
| hyperparameter_H2__P6_residual_position_only__lr-0.001__batch-256 | 0.000148784 | 0.000007523 | 0.000314002 |
| representation__P6_residual_position_only__lr-0.0003__batch-256 | 0.000152539 | 0.000001765 | 0.000313949 |
| hyperparameter_H3__P6_residual_position_only__lr-0.0003__batch-128 | 0.000153025 | 0.000005314 | 0.000316329 |
| hyperparameter_H1__P6_residual_position_only__lr-0.0001__batch-256 | 0.000161051 | 0.000002927 | 0.000333063 |

## Shifted hyperparameter comparison: raw runtime

| Configuration | Success | Seed 42 | Seed 43 | Seed 44 | Mean success time (s) | Worst force (N) |
|---|---:|---:|---:|---:|---:|---:|
| P6_residual_position_only__H0 | 15/15 | 5/5 | 5/5 | 5/5 | 6.7928 | 0.6143 |
| P6_residual_position_only__H2 | 15/15 | 5/5 | 5/5 | 5/5 | 7.2201 | 0.6132 |
| P6_residual_position_only__H1 | 13/15 | 5/5 | 5/5 | 3/5 | 5.8338 | 10.1000 |
| P4_residual__H0 | 12/15 | 5/5 | 2/5 | 5/5 | 4.6582 | 0.6256 |
| P4_residual__H2 | 10/15 | 5/5 | 0/5 | 5/5 | 5.9750 | 0.6241 |
| P4_residual__H3 | 10/15 | 5/5 | 0/5 | 5/5 | 4.4764 | 48.6677 |
| P6_residual_position_only__H3 | 5/15 | 0/5 | 0/5 | 5/5 | 5.3448 | 2.5429 |
| P4_residual__H1 | 5/15 | 5/5 | 0/5 | 0/5 | 2.8852 | 69.4453 |

## Selected configuration

P6-H0: 10 observation features and seven residual joint actions.
Training-fitted normalization uses explicit observation scale floors.

The selected configuration achieved 3/3 nominal and 15/15 shifted
successes under both tested runtime configurations.
No displacement corrections were required.

P6-H2 matched the success counts but completed shifted episodes more
slowly. Its slightly lower supervised MAE did not justify selection.

P4-H2 achieved the lowest mean supervised MAE but only 10/15
shifted successes. Offline error is therefore insufficient for
deployment selection.

The final ranking rule was finalized using development evidence
before the held-out benchmark. It was not a preregistered
confirmatory statistical test.

All three P6-H0 training seeds are retained for held-out evaluation.

## Historical reproducibility

Original best epoch, model weights, normalization tensors,
best-checkpoint history and complete training history reproduced exactly.
The original version-1 checkpoint remains unchanged.

## Reproduction

Reusable experiment entry points:

- `python -m robustlearn.bc_multiseed`
- `python -m robustlearn.bc_development_benchmark`
- `python -m robustlearn.bc_hyperparameter_search`
- `python -m robustlearn.bc_hyperparameter_evaluation`

Use the locked CPU environment, one computation thread,
the tracking dependency group for training, and fresh artifact directories.
The complete arguments and source hashes are retained in the
experiment protocols and machine-readable evidence.

## Limitations

- Development conditions were reused for model selection.
- Five distinct shifted scenarios were evaluated.
- Three training seeds do not establish broad robustness.
- Physical initialization compatibility remains unresolved.
- Force termination thresholds are not hard force caps.
- The interpolation controller is not exact ROS replay.
- No hardware safety or transfer claim is made.
- Full traces and checkpoints are stored outside Git.

The 480 evaluations are not 480 independent task scenarios.
Repeated runtime configurations and trained checkpoints share
the same six development initial conditions.

## Next milestone

Issue #127 must evaluate the frozen configuration on unseen scenarios
without further tuning based on those held-out outcomes.

## Evidence

- `docs/bc_selected_policy.json`
- `docs/bc_multiseed_evidence.json`
- Persistent MLflow stores, checkpoint files and rollout traces.
