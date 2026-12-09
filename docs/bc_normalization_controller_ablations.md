# BC Normalization and Controller Ablations

Issue: #125

## Objective

Evaluate explicit runtime interventions against the original
frozen Week 12 behavior-cloning checkpoint.

No policy retraining was performed.

## Experimental protocol

- Twelve timing and ablation configurations.
- One nominal scenario and five shifted scenarios.
- Shifted evaluation seeds: 2026 through 2030.
- Receptacle X/Y perturbations within +/-0.25 mm.
- Common simulation horizon: 8.16 seconds.
- Physics timestep: 2 milliseconds.
- Force termination threshold: 50 N.
- Force monitoring after every physics integration step.
- Original dataset, checkpoint and task thresholds unchanged.

## Timing and initialization

The 64 scripted training episodes have a median recorded duration
of 6.03948 seconds and a maximum of 6.43967 seconds.

The evaluation horizon uses the maximum recorded scripted training
duration plus 25 percent, rounded upward to a multiple of 160 ms.

Recorded demonstration intervals have a median of approximately
160 ms. Historical expert defaults specify a 20 ms control timer
and a 100 ms trajectory duration.

The original evaluation used a 10 ms policy interval and a
one-second simulation horizon.

The original reset observation is outside the scripted initial
demonstration range for 18 of 23 features.

Historical physical initialization remains unresolved.

## Configurations

| ID | Intervention |
|---|---|
| A0 | Original policy |
| A1 | Normalized observation clipping at +/-5 |
| A2 | Feature-specific minimum normalization scales |
| A3 | Replace wrist wrench inputs with training means |
| A4 | Explicit actuator target projection |
| A5 | Training-derived joint target displacement constraints |
| A6 | Observation clipping and displacement constraints |

A0 was evaluated at immediate policy intervals of 10, 20, 40,
80 and 160 ms, and at 160 ms with 100 ms linear interpolation.

A1 through A6 use the interpolated 160 ms configuration.

The interpolation is a simplified experimental command ramp,
not an exact reproduction of the historical ROS controller.

## Nominal screening results


| Variant | Timing | Outcome | Time s | Depth mm | Peak N |
|---|---|---|---:|---:|---:|
| A0_baseline | T0_immediate_10ms | unsafe_action | 0.010 | -17.5915 | 3.1507 |
| A0_baseline | T1_immediate_20ms | unsafe_action | 0.020 | -10.9396 | 3.1507 |
| A0_baseline | T2_immediate_40ms | excessive_force | 0.030 | 0.3141 | 904.1415 |
| A0_baseline | T3_immediate_80ms | excessive_force | 0.030 | 0.3141 | 904.1415 |
| A0_baseline | T4_immediate_160ms | excessive_force | 0.030 | 0.3141 | 904.1415 |
| A0_baseline | T5_interpolated_160ms | excessive_force | 0.044 | -0.2428 | 520.0420 |
| A1_observation_clip | T5_interpolated_160ms | excessive_force | 0.086 | 0.3656 | 211.0576 |
| A2_normalization_floor | T5_interpolated_160ms | excessive_force | 0.142 | -0.0472 | 52.3238 |
| A3_wrench_mean | T5_interpolated_160ms | excessive_force | 0.114 | 0.2628 | 110.3570 |
| A4_actuator_projection | T5_interpolated_160ms | excessive_force | 0.044 | -0.2428 | 520.0420 |
| A5_displacement_constraint | T5_interpolated_160ms | task_failure | 1.058 | 0.0380 | 0.6375 |
| A6_clip_and_displacement | T5_interpolated_160ms | task_failure | 1.600 | 0.0470 | 0.6632 |

## Matched shifted-condition outcomes

| Configuration | Success | Force | Unsafe | Geometric |
|---|---:|---:|---:|---:|
| A0_baseline__T0_immediate_10ms | 0/5 | 0 | 5 | 0 |
| A0_baseline__T1_immediate_20ms | 0/5 | 0 | 5 | 0 |
| A0_baseline__T2_immediate_40ms | 0/5 | 5 | 0 | 0 |
| A0_baseline__T3_immediate_80ms | 0/5 | 5 | 0 | 0 |
| A0_baseline__T4_immediate_160ms | 0/5 | 5 | 0 | 0 |
| A0_baseline__T5_interpolated_160ms | 0/5 | 5 | 0 | 0 |
| A1_observation_clip__T5_interpolated_160ms | 0/5 | 5 | 0 | 0 |
| A2_normalization_floor__T5_interpolated_160ms | 0/5 | 5 | 0 | 0 |
| A3_wrench_mean__T5_interpolated_160ms | 0/5 | 4 | 0 | 1 |
| A4_actuator_projection__T5_interpolated_160ms | 0/5 | 5 | 0 | 0 |
| A5_displacement_constraint__T5_interpolated_160ms | 0/5 | 0 | 0 | 5 |
| A6_clip_and_displacement__T5_interpolated_160ms | 0/5 | 0 | 0 | 5 |

## Force, task geometry and duration

| Configuration | Mean peak N | Worst peak N | Mean depth mm | Mean lateral mm | Mean time s |
|---|---:|---:|---:|---:|---:|
| A0_baseline__T0_immediate_10ms | 3.1602 | 3.1998 | -17.5916 | 1.1548 | 0.0100 |
| A0_baseline__T1_immediate_20ms | 3.1602 | 3.1998 | -10.9398 | 4.7768 | 0.0200 |
| A0_baseline__T2_immediate_40ms | 893.8127 | 904.6860 | 0.3136 | 10.8135 | 0.0300 |
| A0_baseline__T3_immediate_80ms | 893.8127 | 904.6860 | 0.3136 | 10.8135 | 0.0300 |
| A0_baseline__T4_immediate_160ms | 893.8127 | 904.6860 | 0.3136 | 10.8135 | 0.0300 |
| A0_baseline__T5_interpolated_160ms | 520.8252 | 525.8691 | -0.2333 | 21.2771 | 0.0440 |
| A1_observation_clip__T5_interpolated_160ms | 206.6081 | 227.6606 | 0.2478 | 12.5097 | 0.0856 |
| A2_normalization_floor__T5_interpolated_160ms | 53.0716 | 55.2237 | 0.0845 | 10.8610 | 0.1448 |
| A3_wrench_mean__T5_interpolated_160ms | 87.6047 | 115.4212 | 0.2475 | 7.7419 | 0.1152 |
| A4_actuator_projection__T5_interpolated_160ms | 520.8252 | 525.8691 | -0.2333 | 21.2771 | 0.0440 |
| A5_displacement_constraint__T5_interpolated_160ms | 10.4782 | 29.8196 | 0.0379 | 7.9082 | 1.0916 |
| A6_clip_and_displacement__T5_interpolated_160ms | 0.6539 | 0.6632 | 0.0329 | 4.9199 | 0.9364 |

## Action smoothness and intervention frequency

Action changes are mean L2 differences between successive commands.
Missing measurements are not replaced with zero.

Policy-rate and physics-rate measurements are distinct.
Different execution frequencies complicate direct comparison.

| Configuration | Policy change rad | Physics change rad | Modified targets |
|---|---:|---:|---:|
| A0_baseline__T0_immediate_10ms | N/A | 0.00000000 | 0 |
| A0_baseline__T1_immediate_20ms | N/A | 0.00000000 | 0 |
| A0_baseline__T2_immediate_40ms | N/A | 0.00000000 | 0 |
| A0_baseline__T3_immediate_80ms | N/A | 0.00000000 | 0 |
| A0_baseline__T4_immediate_160ms | N/A | 0.00000000 | 0 |
| A0_baseline__T5_interpolated_160ms | N/A | 0.01800249 | 0 |
| A1_observation_clip__T5_interpolated_160ms | N/A | 0.00277336 | 0 |
| A2_normalization_floor__T5_interpolated_160ms | N/A | 0.00074422 | 0 |
| A3_wrench_mean__T5_interpolated_160ms | N/A | 0.00120164 | 0 |
| A4_actuator_projection__T5_interpolated_160ms | N/A | 0.01800249 | 0 |
| A5_displacement_constraint__T5_interpolated_160ms | 0.01458055 | 0.00018872 | 36 |
| A6_clip_and_displacement__T5_interpolated_160ms | 0.01551659 | 0.00020837 | 32 |

## Findings

- Zero successful insertions across twelve nominal configurations.
- Zero successful insertions across sixty shifted evaluations.
- Shifted outcomes: 39 force stops, 10 unsafe actions and
  11 geometric task failures.
- Longer immediate policy intervals exposed severe force events.
- Linear interpolation alone did not resolve the failures.
- Normalization floors reduced force but did not prevent
  force termination in the tested scenarios.
- Actuator projection alone produced no observed benefit under T5.
- A5 and A6 avoided force and unsafe-action termination across
  all five shifted scenarios.
- Both displacement-constrained variants failed task geometry.
- A6 maintained the most consistent low sampled peak forces.
- A6 is a candidate experimental runtime, not a successful policy.

## Reproducibility

All twelve nominal configurations reproduced exactly after canonical
JSON serialization. The initial comparison error arose from
tuple-versus-list representation rather than numerical drift.

A fresh experiment directory reproduced all twelve nominal
reference results and all sixty shifted trace fingerprints.

The complete aggregate benchmark summary was byte-identical.

The benchmark summary SHA-256 is:

`647f4a03c747635e12b79c9e9602a34440f2e459302d97db98484a70cba7aef9`

The benchmark CLI supports generating missing nominal references
through its generate-nominal option.

## Reproduction command

```bash
ROOT="$HOME/robustlearn-artifacts"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
uv run --locked python -m robustlearn.bc_ablation_benchmark --checkpoint "$ROOT/checkpoints/week13/reconstructed-baseline/best.pt" --dataset-root datasets/v0.1 --evidence docs/bc_observation_shift_evidence.json --experiment-root "$ROOT/experiments/week13/issue125-reproduction" --generate-nominal
```

## Scientific and safety limitations

- Sixty shifted evaluations represent five distinct scenarios
  reused across twelve configurations.
- Only one trained checkpoint was evaluated.
- No statistical significance or broad robustness claim is made.
- The experiment matrix is not a full factorial design.
- Force thresholds are termination triggers, not hard force caps.
- Physics-step monitoring cannot prevent all contact transients.
- Target displacement constraints are not certified safety limits.
- Inference-time normalization is not equivalent to retraining.
- Improved sampled force behavior does not establish insertion success.
- Full traces remain in persistent artifact storage outside Git.

## Implications for issue #126

Prioritize consistent training and inference normalization,
residual joint action representation and observation feature ablations.

Investigate demonstration-compatible physical initialization
as a separate experimental variable.

Retain the original checkpoint as the historical control.

Evaluate retrained candidates using closed-loop task outcomes
rather than supervised validation loss alone.

## Preserved evidence

- docs/bc_ablation_evidence.json
- Original and reproduced full experimental traces.
- Machine-readable artifact fingerprints.

The frozen dataset and original checkpoint remain unchanged.
