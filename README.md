# RobustLearn-Manip

**Deployment-oriented robot learning for contact-rich manipulation under uncertainty.**

A simulation-first robotics engineering project integrating classical motion
planning, contact-rich control, imitation learning, reproducible experimentation
and runtime safety investigation around a Franka Panda manipulator.

![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E)
![C++](https://img.shields.io/badge/C%2B%2B-Robotics-00599C)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo-555555)
![PyTorch](https://img.shields.io/badge/Learning-PyTorch-EE4C2C)
![MoveIt 2](https://img.shields.io/badge/Planning-MoveIt_2-555555)
![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2)

**Current milestone:** Week 14 — Deep-insertion task and recovery expert validation.

**Project maturity:** Validated simulation and classical ROS 2 manipulation
infrastructure, with experimentally evaluated state-based learned policies.
Physical hardware deployment and comprehensive runtime safety validation
remain future work.

[Experimental results](#experimental-results) |
[Scientific figures](#scientific-figures) |
[System architecture](#system-architecture) |
[Failure investigation](#failure-investigation) |
[Getting started](#getting-started) |
[Roadmap](#development-roadmap)

---

## Experimental highlights

### Historical 10 mm reference benchmarks

| Metric | Measured result |
|---|---:|
| Classical hybrid expert benchmark | **98.5% — 197/200** |
| BC nominal task success | **100% — 3/3** |
| BC small-offset task success | **100% — 600/600** |
| BC primary pooled task success | **79.99% — 2,402/3,003** |
| BC exploratory extended-horizon success | **88.74% — 2,665/3,003** |
| Multi-seed training experiments | **39** |
| Distinct held-out physical scenarios | **1,001** |
| Verified primary and supplementary evaluation artifacts | **4,514** |
| Passing Python regression tests | **1,380** |

The classical expert and learned-policy benchmarks use different evaluation
protocols. Their success rates are not a controlled head-to-head comparison.

The nominal BC result covers one deterministic physical initial state and
three trained checkpoints. The extended-horizon result is exploratory and
does not replace the primary frozen benchmark.

All results are simulation-based.

**Full report:** [Week 13 Behaviour Cloning acceptance report](docs/week13_bc_acceptance.md).

### Week 14: 45 mm insertion and recovery feasibility

The primary development objective has transitioned from 10 mm
to 45 mm insertion. Historical datasets, checkpoints and benchmark
results remain frozen under the original task definition.

| Development experiment | Measured result |
|---|---:|
| Controlled orientation-qualified deep insertion | 6/6 |
| Recovery from classical contact handoffs | 8/8 |
| Frozen BC diagnostic rollouts on the deeper task | 24 |
| Learner-visited expert candidate queries | 2,555 |
| Selected learner-state physical recovery cases | 12 |
| Successful conditional learner-state recoveries | 3/12 |
| Successful recoveries within original episode budget | 2/12 |
| Candidates retained by provisional screening | 1,795/2,555 |
| Repository-contained physical integration regressions | 3/3 |

The recovery screening thresholds were selected retrospectively
using development evidence. Eligibility is not a guarantee of
physical recoverability or robot safety.

The diagnostic BC rollouts reuse policies trained for the historical
10 mm objective and are not a trained 45 mm BC benchmark.

**Reports:**
[Versioned insertion task](docs/insertion_task_v2.md) |
[Recovery expert acceptance](docs/week14_recovery_expert_acceptance.md) |
[Machine-readable evidence](docs/week14_recovery_expert_evidence.json).

---

## Project objective

RobustLearn-Manip investigates how learned local manipulation controllers
can be developed, evaluated and eventually deployed within a structured
robotics software architecture.

The flagship task is precision peg insertion into a receptacle under
positional and rotational uncertainty.

The central engineering principle is to separate:

- Global collision-aware motion planning.
- Local contact-rich manipulation.
- Policy training and experiment management.
- Independent runtime monitoring and failure handling.
- Reproducible evaluation and deployment validation.

The project does not treat a trained neural network as a complete
robotics system. A learned policy is one component of a larger
control, sensing, evaluation and safety architecture.

## System architecture

### Implemented classical execution path

```text
MoveIt 2 global motion planning
              |
              v
Collision-aware approach trajectory
              |
              v
Measured pre-insertion handoff
              |
              v
Phase-based classical local expert
              |
              v
panda_arm_controller
              |
              v
ros2_control / controller_manager
              |
              v
Project-owned C++ MuJoCoSystem hardware plugin
              |
              v
MuJoCo Franka Panda manipulation workcell
              |
              +---- Joint-state feedback
              +---- Peg-tool force/torque feedback
              +---- RGB and depth sensing
```

The project-owned ros2_control hardware plugin connects the ROS control
architecture to the actual MuJoCo physics simulation.

The classical local expert commands the robot through the same
JointTrajectoryController used for global motion execution.

The measured MoveIt-to-expert handoff retains a maximum joint error
tolerance of 0.002 rad.

### Implemented robot-learning pipeline

```text
Scripted expert and manual demonstrations
                     |
                     v
Validated structured state/action dataset
                     |
                     v
Frozen dataset v0.1
                     |
                     v
Episode-level train / validation / test splits
                     |
                     v
PyTorch behaviour cloning training
                     |
                     +---- MLflow experiment tracking
                     +---- Multi-seed training
                     +---- Representation ablations
                     +---- Hyperparameter search
                     |
                     v
Frozen selected policy checkpoints
                     |
                     v
Standalone MuJoCo closed-loop evaluation
                     |
                     v
Robustness benchmarks and failure analysis
```

The Week 13 BC benchmark uses the standalone MuJoCo evaluation path.
Full learned-policy integration through the ROS 2 deployment runtime
is a subsequent milestone.

### Target deployment architecture

```text
Global planner
      |
      v
Measured staging handoff
      |
      v
Learned local controller
      |
      v
Independent runtime safety supervisor
      |
      v
ROS 2 / ros2_control execution
      |
      v
Simulation or physical robot
```

The complete learned-controller deployment and independent safety
supervisor are target capabilities, not claims of completed implementation.

### Implemented recovery supervision path

```text
Live MuJoCo state at decision boundary
                 |
                 v
Read-only recovery-state capture
                 |
                 v
Terminal and invalid-state classification
                 |
                 v
Provisional recovery eligibility screening
                 |
                 +---- Unsupported state: action-free abstention
                 |
                 v
Orientation-aware recovery expert
                 |
                 +---- Retreat
                 +---- Orient
                 +---- Align
                 +---- Insert
                 |
                 v
Bounded seven-joint action candidate
                 |
                 v
Absolute / residual action representation
```

The recovery query does not execute its proposed command or advance
learner physics. Command execution is a separate runtime operation.

The screening interface excludes known unsupported recovery conditions,
but it does not replace an independent runtime safety supervisor.

DAgger collection, aggregation, training and evaluation remain
subsequent work.

## Technology stack

| Layer | Technologies |
|---|---|
| Robot middleware | ROS 2 Jazzy |
| Robotics implementation | Modern C++, Python 3.12 |
| Physics simulation | MuJoCo, Gymnasium |
| Robot representation | URDF, Xacro, MJCF |
| Motion planning | MoveIt 2, OMPL |
| Robot control | ros2_control, JointTrajectoryController |
| Local expert | Jacobian-based and phase-based insertion control |
| Robot learning | PyTorch, Behaviour Cloning |
| Experiment tracking | MLflow |
| Data collection | Scripted expert, keyboard teleoperation, structured JSON |
| Runtime recording | rosbag2, MCAP |
| Numerical analysis | NumPy, Matplotlib |
| Build and dependencies | CMake, ament, colcon, rosdep, uv |
| Software quality | pytest, Ruff, mypy, GitHub Actions |
| Planned learning extensions | DAgger, SAC |
| Planned deployment extensions | ONNX Runtime, Docker, hardware validation |

---

## Dataset and learning

### Frozen demonstration dataset v0.1

The training dataset contains 94 episodes and 3,727 recorded frames.

| Split | Episodes | Frames |
|---|---:|---:|
| Training | 65 | 2,573 |
| Validation | 15 | 593 |
| Test | 14 | 561 |
| **Total** | **94** | **3,727** |

The dataset pipeline includes deterministic validation, statistics,
episode-level splitting and fingerprint-based version control.

Normalization statistics are fitted on training data only.
The offline test split is not used for model selection.

See:

- [Dataset v0.1 release](docs/week11_dataset_v01_release.md)
- [Dataset validation](docs/week11_dataset_validation.md)
- [Deterministic dataset splitting](docs/week11_dataset_splits.md)
- [Week 12 BC dataset](docs/week12_bc_dataset.md)

### Behaviour Cloning development

The initial absolute joint-target BC policy exhibited poor closed-loop
performance despite low offline prediction error.

Week 13 investigated:

- Observation normalization and distribution shift.
- Absolute versus residual joint-target prediction.
- Wrench and velocity feature selection.
- Controller update frequency and command interpolation.
- Multi-seed sensitivity.
- Hyperparameter selection.
- Generalization to previously unseen physical perturbations.

Seven observation/action representations were compared.

| Representation | Input features | Output representation |
|---|---:|---|
| P0 — Original | 23 | Absolute joint targets |
| P1 — Robust normalization | 23 | Absolute joint targets |
| P2 — No wrench | 17 | Absolute joint targets |
| P3 — Position only | 10 | Absolute joint targets |
| P4 — Residual | 23 | Residual joint targets |
| P5 — Residual without wrench | 17 | Residual joint targets |
| P6 — Residual position only | 10 | Residual joint targets |

A total of 39 training runs and 480 unique development rollout executions
supported policy selection.

### Selected policy

**P6_residual_position_only__H0**

```text
7 joint positions
       +
3 relative task-position features
       |
       v
Training-fitted observation normalization
with explicit scale floors
       |
       v
MLP: 256 -> 256 -> 256
       |
       v
7 residual joint-target predictions
       |
       v
Decoded absolute joint targets
       |
       v
Interpolated MuJoCo actuator commands
```

| Parameter | Configuration |
|---|---|
| Observation dimension | 10 |
| Action dimension | 7 |
| Training seeds | 42, 43, 44 |
| Training loss | Huber |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Batch size | 256 |
| Physics frequency | 500 Hz |
| Policy frequency | 6.25 Hz |
| Command interpolation | 100 ms |
| Primary episode horizon | 8.16 s |

All three checkpoints were frozen before held-out evaluation.
No checkpoint was retrospectively replaced or excluded.

See the [multi-seed training report](docs/bc_multiseed_training.md)
and [frozen policy configuration](docs/bc_selected_policy.json).

---

## Experimental results

### Classical hybrid expert

The Week 9 deterministic hybrid acceptance matrix achieved
20/20 successful scenarios.

The Week 10 classical expert benchmark subsequently evaluated
200 reproducibly perturbed initial configurations.

| Outcome | Episodes |
|---|---:|
| Successful | 197 |
| Failed | 3 |
| **Success rate** | **98.5%** |

All three failed episodes terminated during MoveIt trajectory execution.

The original failures remain part of the reported benchmark.

The classical expert benchmark is a separate evaluation protocol from the
standalone learned-policy benchmark below.

### Primary held-out Behaviour Cloning benchmark

The frozen evaluation matrix contains 1,001 distinct physical scenarios,
evaluated with all three selected P6 checkpoints and the historical
Week 12 checkpoint.

| Condition | P6 successes | P6 success rate | Historical BC |
|---|---:|---:|---:|
| Clean | 3/3 | 100% | 0/1 |
| XY +/-0.25 mm | 600/600 | 100% | 0/200 |
| XY +/-0.50 mm | 554/600 | 92.33% | 0/200 |
| XY +/-1.00 mm | 387/600 | 64.50% | 0/200 |
| XY +/-2.00 mm | 287/600 | 47.83% | 0/200 |
| Yaw +/-10 degrees | 571/600 | 95.17% | 0/200 |
| **Total** | **2,402/3,003** | **79.99%** | **0/1,001** |

The 600 evaluations per randomized condition represent 200 shared
physical scenarios across three trained checkpoints.

The pooled success rate describes the experimental matrix rather than
an assumed real-world deployment distribution.

The historical checkpoint was evaluated using the matched frozen runtime.

### Training-seed sensitivity

| Condition | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Clean | 100% | 100% | 100% |
| XY +/-0.25 mm | 100% | 100% | 100% |
| XY +/-0.50 mm | 100% | 77% | 100% |
| XY +/-1.00 mm | 53% | 63% | 77.5% |
| XY +/-2.00 mm | 30.5% | 49% | 64% |
| Yaw +/-10 degrees | 85.5% | 100% | 100% |

Performance degrades under larger translational disturbances, and
training-seed sensitivity remains significant.

### Supplementary horizon sensitivity

All 510 original P6 timeout episodes were evaluated with a
supplementary maximum horizon of 24 seconds.

Every recorded original trajectory prefix was reproduced exactly.

| Horizon | Successful evaluations | Success rate |
|---|---:|---:|
| 8.16 s | 2,402/3,003 | 79.99% |
| 12.80 s | 2,554/3,003 | 85.05% |
| 16.32 s | 2,577/3,003 | 85.81% |
| 24.00 s | 2,665/3,003 | 88.74% |

Among the 510 extended episodes:

- 263 eventually succeeded.
- 195 remained timed out.
- 52 terminated with geometric failure.

This is a post-hoc exploratory experiment. The primary benchmark remains
frozen at 8.16 seconds.

---

## Scientific figures

All figures are generated directly from recorded experimental artifacts.

The plotting implementation, numerical inputs, artifact manifests and
SHA-256 fingerprints are retained in the repository.

### 1. Robustness across unseen physical perturbations

![Primary robustness across training seeds](docs/figures/week13/01_primary_robustness.svg)

The selected policy achieves perfect measured success under small
translation offsets, while larger positional perturbations expose
significant generalization and training-seed limitations.

The clean condition represents one physical initial state.

### 2. Execution horizon sensitivity

![Exploratory horizon sensitivity](docs/figures/week13/02_horizon_sensitivity.svg)

Additional execution time recovers 263 of the 510 original timeout
episodes, but does not eliminate persistent alignment failures.

The extension is exploratory rather than a replacement acceptance gate.

### 3. Offline prediction accuracy versus closed-loop success

![Physical joint-target MAE versus task success](docs/figures/week13/05_physical_mae_vs_success.svg)

Lower offline prediction error does not necessarily imply higher
closed-loop success.

The figure compares 39 training runs against five reused shifted
development scenarios per run.

These are development observations rather than independent held-out
generalization estimates.

### 4. Representative closed-loop trajectories

![Insertion depth lateral error and wrist force trajectories](docs/figures/week13/06_representative_trajectories.svg)

Recorded trajectories expose the interaction between insertion progress,
lateral alignment and measured wrist force.

Representative episodes were selected using the recorded deterministic
median-final-depth rule.

### 5. Excessive insertion-depth behaviour

![Excessive-depth exceedance curves](docs/figures/week13/08_excessive_depth.svg)

Persistent timeout episodes can continue inserting far beyond the
required 10 mm target depth without satisfying lateral alignment.

Even some mathematically successful episodes exhibit substantial
depth overshoot.

The plotted thresholds are diagnostic, not validated safe operating limits.

<details>
<summary><strong>6. Terminal outcome distribution</strong></summary>

![Primary versus extended failure outcomes](docs/figures/week13/03_failure_outcomes.svg)

The extended horizon converts some original timeouts into successful
episodes and others into geometric failures.

</details>

<details>
<summary><strong>7. Normalized validation loss versus closed-loop success</strong></summary>

![Normalized validation loss versus success](docs/figures/week13/04_normalized_loss_vs_success.svg)

Normalized losses are representation-specific and should not be directly
compared across different action representations.

</details>

<details>
<summary><strong>8. Normalized policy feature evolution</strong></summary>

![Normalized observation evolution](docs/figures/week13/07_normalized_feature_evolution.svg)

Persistent failures exhibit larger normalized observation excursions.

Joint 2 position is the dominant normalized feature in all 195
persistent extended-horizon timeouts.

This observation identifies a diagnostic lead rather than a proven
causal mechanism.

</details>

[Scientific figure manifest](docs/figures/week13/manifest.json) |
[Offline/online numerical data](docs/figures/week13/offline_online_data.json) |
[Plot generation source](scripts/plot_bc_week13.py)

---

## Failure investigation

### Primary failure outcomes

| Outcome | Selected P6 policy | Historical BC |
|---|---:|---:|
| Success | 2,402 | 0 |
| Timeout | 510 | 0 |
| Geometric failure | 91 | 0 |
| Excessive-force termination | 0 | 1,001 |
| Unsafe-action termination | 0 | 0 |
| Sensor-failure termination | 0 | 0 |

Zero excessive-force terminations do not imply that all executions
were collision-free or physically safe.

### Excessive insertion depth

Trajectory analysis covered 3,513 recorded P6 trajectories.

The existing task success criterion requires:

- Insertion depth of at least 10 mm.
- Lateral error of at most 1 mm.

Geometric failure requires positive insertion depth and lateral
error of at least 2.2 mm.

The absence of an independent maximum-depth condition creates
a termination gap between successful alignment and geometric failure.

| Persistent timeout diagnostic | Result |
|---|---:|
| Episodes | 195 |
| Reached required insertion depth | 171 |
| Exceeded 50 mm depth | 150 |
| Median final insertion depth | 56.126 mm |
| Median final lateral error | 1.534 mm |
| Median peak absolute normalized input | 12.551 |
| Worst sampled wrist force | 47.891 N |

The policy can continue progressing axially without resolving the
lateral alignment error.

### Contact and collision case study

A targeted replay investigated the persistent timeout with the
largest achieved insertion depth.

Episode:

```text
P6_H0_seed_42__xy_200__seed-128116
```

All 12,000 physics steps were replayed with zero measured discrepancy
in insertion depth, lateral error and wrist force.

The investigation confirmed:

- Peg-to-receptacle wall contact during initial insertion.
- Additional gripper-finger collisions at excessive insertion depth.
- Five loaded collision geometry pairs.
- No loaded peg-bottom contact in the selected episode.

| Measured quantity | Result |
|---|---:|
| Required insertion depth | 10 mm |
| Maximum observed depth | 58.159 mm |
| Peak summed right-finger normal contact load | 42.018 N |
| Simultaneous peg-tool force sensor reading | 1.254 N |

The sensor named `panda_wrist_force` is attached to the `peg_tool` body.
The colliding finger bodies are outside that measurement subtree.

The peg-tool force/torque sensor therefore does not directly cover all
finger-fixture contact loads.

Summed contact normal magnitudes and force sensor resultants are
different physical quantities.

The contact investigation concerns one deliberately selected extreme
episode. Its findings do not establish collision prevalence across
the entire evaluation population.

### Engineering implications

The project distinguishes three complementary problems:

| Layer | Identified limitation |
|---|---|
| Policy learning | Inadequate alignment recovery under larger disturbances |
| Local control | Continued insertion despite persistent misalignment |
| Runtime safety | Incomplete depth monitoring and collision coverage |

Future improvements will investigate DAgger recovery demonstrations,
alignment-aware progression, retreat behaviour, force measurement scope
and independent unintended-collision monitoring.

These improvements must be evaluated against the preserved BC reference
without retrospectively changing its benchmark conditions.

See [collision case study evidence](docs/bc_collision_case_study.json)
and the [full acceptance report](docs/week13_bc_acceptance.md).

---

## Implemented engineering capabilities

| Subsystem | Current implementation |
|---|---|
| Robot model | Franka Panda URDF/Xacro and vendored MuJoCo Menagerie MJCF |
| Workcell | Project-owned peg, fixture and workstation geometry |
| Simulation | Deterministic seeded reset and controlled physics stepping |
| Sensing | Joint states, peg-tool wrench, RGB and depth |
| Robot control | Project-owned C++ MuJoCo ros2_control hardware plugin |
| Planning | MoveIt 2 global motion planning and MuJoCo execution |
| Local expert | Phase-based insertion, orientation correction, retreat and measured handoff |
| Episode management | Structured terminal outcomes and failure categories |
| Teleoperation | Joint and Cartesian demonstration collection workflows |
| Recording | MCAP runtime logging and structured episode datasets |
| Dataset engineering | Validation, statistics, deterministic splits and freeze |
| Robot learning | PyTorch BC training, multi-seed configuration search and screened recovery supervision |
| Evaluation | Frozen physical scenarios, lossless traces and artifact verification |
| Analysis | Robustness curves, trajectory diagnostics, collision investigation and learner-state recovery feasibility |

## Repository structure

```text
robustlearn-manip/
├── .github/workflows/       # Automated CI
├── datasets/v0.1/          # Frozen demonstration dataset
├── docs/                   # Architecture, experiments and acceptance reports
│   └── figures/week13/     # Scientific SVG figures and numerical inputs
├── robot_description/      # Robot and workcell representations
├── robustlearn/            # Python simulation, learning and evaluation
│   ├── envs/
│   ├── sim/
│   ├── bc_robustness_protocol.py
│   ├── bc_robustness_benchmark.py
│   ├── bc_horizon_sensitivity.py
│   └── bc_trajectory_analysis.py
├── ros2_ws/src/            # ROS 2 C++ and Python packages
├── scripts/               # Scientific reporting and analysis
├── tests/                 # Unit and integration regression tests
├── tools/                 # Runtime tools and acceptance runners
├── pyproject.toml
├── uv.lock
└── README.md
```

The MJCF representation is authoritative for MuJoCo physics.
URDF/Xacro provides the ROS 2 and MoveIt robot representation.

Cross-model joint mapping and forward-kinematics consistency have
been explicitly investigated and validated.

---

## Getting started

### Development environment

- Ubuntu 24.04 LTS.
- ROS 2 Jazzy.
- Python 3.12.
- uv-managed Python dependencies.
- CMake, ament and colcon.

Detailed fresh-clone instructions are available in the
[reproducibility guide](docs/reproducibility.md).

### Python environment

From the repository root:

```bash
uv venv \
  --python /usr/bin/python3 \
  --system-site-packages \
  .venv

source .venv/bin/activate

touch .venv/COLCON_IGNORE

uv sync --locked
```

### Run Python validation

```bash
uv run --locked ruff check .

uv run --locked mypy robustlearn

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest
```

### Build the ROS 2 workspace

```bash
source /opt/ros/jazzy/setup.bash

cd ros2_ws

rosdep install \
  --from-paths src \
  --ignore-src \
  --rosdistro jazzy \
  -r -y

colcon build --symlink-install

source install/setup.bash
```

### Run ROS 2 validation

From the ROS workspace:

```bash
colcon test

colcon test-result --verbose
```

### Run the deterministic simulation acceptance test

From the repository root:

```bash
uv run --locked pytest \
  tests/integration/test_week4_acceptance.py -v
```

### Training and benchmark reproduction

Use the versioned documentation for the exact commands, dataset paths,
checkpoint identities and required experimental artifacts.

- [Behaviour Cloning training](docs/bc_training.md)
- [MLflow tracking and offline evaluation](docs/bc_experiment_tracking.md)
- [Multi-seed training and model selection](docs/bc_multiseed_training.md)
- [Week 13 benchmark reproduction](docs/week13_bc_acceptance.md)

The complete benchmark is intentionally not executed as part of routine CI.

The Week 14 controlled physical integration regressions can be
executed without external model checkpoints:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest \
    tests/integration/test_week14_recovery_acceptance.py -v
```

These regressions exercise nominal insertion and combined translation
with positive and negative fixture yaw using the screened expert.
They are deterministic development regressions, not held-out evaluations.


---

## Software quality and reproducibility

Latest Week 13 local Python validation:

| Check | Result |
|---|---|
| Ruff | Passed |
| Production mypy | Passed — 65 source files |
| pytest | 1,380 passed |
| Failed tests | 0 |
| Skipped tests | 3 |
| Reported warnings | 4 |
| Verified final benchmark trace fingerprints | 4,514/4,514 |
| Verified supplementary trajectory prefixes | 510/510 |

### Week 14 incremental validation

| Check | Result |
|---|---|
| Ruff | Passed |
| Production mypy | Passed — 70 source files |
| New recovery source and unit-test mypy | Passed — 10 files |
| Recovery unit regressions | 122 passed |
| Physical integration regressions | 3 passed |
| Physical integration decision queries | 201 |
| Physical integration physics steps | 16,049 |

The historical full-repository strict mypy audit contains pre-existing
test and tool diagnostics. The production package and all newly
introduced recovery tests pass strict type checking.

The final combined Python validation and pull-request CI remain
to be completed.

The project uses GitHub Actions for automated Python and ROS 2 validation.

Reproducibility principles include:

- Locked dependencies.
- Explicit training and evaluation seeds.
- Deterministic scenario generation.
- Versioned dataset and policy definitions.
- SHA-256 artifact fingerprints.
- Preserved failed episodes.
- Recorded experimental configurations.
- Separation of development and held-out evaluation.
- Regression tests and issue-based development.

The repository contains compact experimental evidence, the complete
frozen scenario manifest and scientific figures.

Full compressed traces and model checkpoints are retained in external
experiment storage. Their availability is required for complete raw
experiment reproduction and is not guaranteed by Git alone.

The preliminary physical feasibility and collision audits retain measured
evidence but have documented limitations in standalone script reproduction.

## Development roadmap

| Milestone | Status |
|---|---|
| Weeks 1–3 — ROS 2 and robotics foundations | Completed |
| Weeks 4–6 — Deterministic simulation, sensing and evaluation | Completed |
| Weeks 7–8 — ros2_control and MoveIt execution | Completed |
| Weeks 9–10 — Classical expert and episode infrastructure | Completed |
| Week 11 — Demonstration dataset and v0.1 freeze | Completed |
| Week 12 — Initial Behaviour Cloning baseline | Completed |
| Week 13 — BC ablations and robustness benchmark | Completed; frozen historical reference |
| Week 14 — Deep insertion and recovery-state learning | Recovery expert implemented and locally validated; DAgger pending |
| SAC reinforcement learning | Planned |
| Independent runtime safety improvements | Planned |
| Broader robustness to noise, latency and model mismatch | Planned |
| Learned-policy ROS 2 deployment | Planned |
| ONNX export and inference profiling | Planned |
| Docker-based deployment reproducibility | Planned |
| Physical hardware validation | Not performed |

Week 13 establishes a credible BC benchmark and a measured reference
for subsequent learning experiments.

The clean-condition performance target is achieved descriptively.
The nominal evaluation does not establish a statistically strong
population success estimate.

Deployment readiness and comprehensive hardware safety have not been
established.

---

## Technical documentation

<details>
<summary><strong>Simulation and robot control</strong></summary>

- [Deterministic simulation](docs/determinism.md)
- [Gymnasium environment](docs/gymnasium_environment.md)
- [Historical insertion task](docs/insertion_task.md)
- [Versioned 45 mm insertion task](docs/insertion_task_v2.md)
- [Robot sensing](docs/sensing.md)
- [Camera implementation](docs/cameras.md)
- [Scripted insertion](docs/scripted_insertion.md)
- [Domain randomization](docs/week6_randomization.md)
- [Policy interface](docs/week6_policy_api.md)
- [MuJoCo hardware integration](docs/mujoco_hardware.md)
- [Panda joint mapping](docs/panda_joint_mapping.md)
- [Cross-model forward kinematics](docs/cross_model_fk_validation.md)
- [MoveIt execution in MuJoCo](docs/moveit_mujoco_execution.md)

</details>

<details>
<summary><strong>Demonstration collection and learning</strong></summary>

- [Week 11 acceptance](docs/week11_acceptance.md)
- [Scripted demonstration collection](docs/week11_scripted_collection.md)
- [Cartesian teleoperation](docs/week11_cartesian_teleop.md)
- [Dataset curation](docs/week11_dataset_curation.md)
- [Frozen dataset release](docs/week11_dataset_v01_release.md)
- [Week 12 BC policy](docs/week12_bc_policy.md)
- [BC training](docs/bc_training.md)
- [BC experiment tracking](docs/bc_experiment_tracking.md)
- [Week 12 closed-loop acceptance](docs/week12_bc_closed_loop_acceptance.md)

</details>

<details>
<summary><strong>Experimental research and diagnostics</strong></summary>

- [Historical BC benchmark](docs/bc_benchmark.md)
- [Observation distribution shift](docs/bc_observation_shift.md)
- [Sensor frame audit](docs/bc_sensor_frame_audit.md)
- [Normalization and controller ablations](docs/bc_normalization_controller_ablations.md)
- [Multi-seed training and model selection](docs/bc_multiseed_training.md)
- [Frozen selected policy](docs/bc_selected_policy.json)
- [Frozen robustness protocol](docs/bc_robustness_protocol.json)
- [Frozen physical scenarios](docs/bc_robustness_scenarios.json)
- [Consolidated Week 13 evidence](docs/bc_week13_evidence.json)
- [Collision case study](docs/bc_collision_case_study.json)
- [Week 13 acceptance report](docs/week13_bc_acceptance.md)
- [Week 14 recovery expert acceptance](docs/week14_recovery_expert_acceptance.md)
- [Week 14 recovery evidence manifest](docs/week14_recovery_expert_evidence.json)

</details>

<details>
<summary><strong>Earlier milestones and historical documentation</strong></summary>

- [Week 4 acceptance](docs/week4_acceptance.md)
- [Week 5 acceptance](docs/week5_acceptance.md)
- [Week 6 acceptance](docs/week6_acceptance.md)
- [Week 8 acceptance](docs/week8_acceptance.md)
- [Week 9 acceptance](docs/week9_acceptance.md)
- [Historical README and detailed ROS tutorials](docs/project_history_through_week10.md)
- [Fresh-clone reproducibility](docs/reproducibility.md)

</details>

---

## Engineering philosophy

A robotics result is not complete merely because it works once.

RobustLearn-Manip prioritizes measurable performance, reproducible
experiments, explicit failure investigation, documented limitations
and incremental integration over isolated policy demonstrations.

The objective is to develop a manipulation system whose behaviour
can be understood, evaluated, improved and eventually deployed
within a validated robotics architecture.

## Week 14 — V2 learning and execution contract

Issue #139 establishes a versioned simulation-side learning and
execution interface for the orientation-aware 45 mm insertion task.

The historical V1 task, frozen dataset, Behaviour Cloning checkpoints
and reported benchmark results remain separate and unchanged.

### V2 implementation

| Component | Contract |
|---|---|
| Learner observation | O33, float32 |
| Joint action | Seven-dimensional absolute or residual target |
| Physics timestep | 2 ms |
| Policy interval | 160 ms |
| Command interpolation | 100 ms |
| Insertion objective | 45 mm |
| Maximum insertion depth | 50 mm |
| Orientation tolerance | 0.5 degrees |
| Required qualified dwell | 160 ms |
| Episode horizon | 24 s |

The V2 learner observation includes current joint positions and
velocities, relative peg-fixture position, sampled wrist wrench,
square-symmetry orientation error and previous arm targets.

Privileged simulator contact information remains expert-only.

The monitored runtime distinguishes post-integration kinematics
from original cached transition measurements, binds actuator
configuration to execution boundaries, validates requested actions
and monitors sampled depth, wrist force, unintended contact and
termination conditions independently of expert screening.

Geometric arrival alone is not sufficient for success. The peg must
also satisfy orientation and continuous settling requirements.

### Development validation

| Validation | Result |
|---|---:|
| Standard development executions | 12/12 |
| Selected loaded-contact recovery executions | 4/4 |
| Combined development physics intervals | 98510 |
| Current V2 unit tests | 187/187 |
| Current permanent simulation integration tests | 4/4 |
| Production mypy | 77 files passed |

The 16 development executions precede actuator-context binding.
The four permanent integration tests validate the current
actuator-bound implementation using self-contained repository code.

These are controlled development results, not a prospective
estimate of recovery robustness.

No V2 demonstration dataset, BC model or DAgger model has been
trained as part of issue #139.

Hardware sensing, timing, calibration and safety validation remain
outstanding.

### V2 documentation

- [Technical learning and execution contract](docs/week14_v2_learning_contract.md)
- [Machine-readable contract definitions](docs/week14_v2_contracts.json)
- [Experimental and validation evidence](docs/week14_v2_learning_evidence.json)
- [Recovery expert acceptance](docs/week14_recovery_expert_acceptance.md)

The historical recovery-expert evidence manifest has also been
reconciled with the retained issue #133 final validation logs.

### Subsequent work

- #140: prospective recovery validation.
- #141: collect and freeze a V2 demonstration dataset.
- #142: train and evaluate a matched V2 Behaviour Cloning baseline.
- Subsequent issues: DAgger execution, aggregation and iterative training.


## Week 14 — Prospective recovery validation

Issue #140 completes the frozen prospective V2 recovery study.

### Experimental evidence

| Population | Result |
|---|---|
| Initial-state expert | 60/60 strict successes |
| Controlled recovery | 34/34 eligible recoveries succeed |
| Historical learner diagnostics | 15/16 eligible recoveries succeed |
| Guarded counterfactual recovery | 9/25 strict successes |
| Primary execution integrity | 220/220 verified |

The study covers 180 distinct primary physical scenarios and
1,423,265 verified physics boundaries, including exact diagnostic
replays and guarded recovery.

Controlled recovery generates valid handoffs in only 45 of 100
planned executions. Loaded recovery therefore remains insufficiently
validated despite strong conditional recovery performance.

Eight excluded historical learner states reach the diagnostic
wrist-force guard. Nine excluded states recover successfully under
the separate guarded procedure. These findings do not authorize
relaxing the production screening threshold.

### Collection readiness

- Restricted go: all six tested initial-state perturbation strata.
- Restricted go: controlled unloaded recovery initiation.
- Insufficient evidence: loaded shallow and intermediate recovery.
- Retain exclusion: loaded deep and very-deep recovery.
- No-go: unrestricted recovery-label collection.

A supported ordinary insertion demonstration may progress through
loaded contact states. The recovery restriction concerns recovery
initiation from unsupported handoffs.

The next steps are restricted V2 dataset collection, matched V2
behaviour-cloning training and prospective validation of actual V2
learner-visited recovery before DAgger collection.

Historical checkpoint experiments remain diagnostic-only.
No hardware validation, universal recoverability or unrestricted
DAgger readiness is claimed.

### Prospective acceptance evidence

- [Scientific acceptance report](docs/week14_prospective_recovery_acceptance.md)
- [Machine-readable evidence](docs/week14_prospective_recovery_evidence.json)
- [Deterministic acceptance regressions](tests/integration/test_week14_prospective_recovery_acceptance.py)

The complete raw experiment journals remain external to Git.

### Week 14 — Scalable independent evidence verification

Issue #145 adds process-level parallel verification, persistent
fingerprint-bound checkpoints and resumable collection-readiness
assessment.

The complete 220-execution primary population, containing
1,179,654 recorded physics boundaries, achieved a 5.42x parallel
verification speedup with six workers and a mean 10.19x warm-cache
speedup in the full-population benchmark.

Final production readiness validation selected eight workers for
the evaluated workstation. The portable API remains sequential
by default, with parallel and resumable modes explicitly enabled.

Scientific readiness gates and original experimental evidence
remain unchanged. Actual V2 learner-visited validation is pending.

See [verification performance and resumability](docs/week14_verification_performance.md)
for architecture, benchmark methodology, operational usage,
acceptance evidence and limitations.
