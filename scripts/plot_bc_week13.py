"""Generate Week 13 scientific figures from verified BC evidence."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from robustlearn.bc_multiseed import save_json, sha256_file
from robustlearn.bc_robustness_benchmark import read_trace

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
    "svg.hashsalt": "robustlearn-week13",
    "svg.fonttype": "none",
})

COLORS = {
    42: "#2563eb",
    43: "#d97706",
    44: "#0d9488",
}

TRANSLATION_CONDITIONS = [
    "clean",
    "xy_025",
    "xy_050",
    "xy_100",
    "xy_200",
]

CONDITIONS = [
    *TRANSLATION_CONDITIONS,
    "yaw_10",
]

LABELS = {
    "clean": "Clean",
    "xy_025": "XY +/-0.25 mm",
    "xy_050": "XY +/-0.50 mm",
    "xy_100": "XY +/-1.00 mm",
    "xy_200": "XY +/-2.00 mm",
    "yaw_10": "Yaw +/-10 deg",
}

FEATURES = [
    "q1", "q2", "q3", "q4", "q5",
    "q6", "q7", "rel_x", "rel_y", "rel_z",
]


def load(path):
    return json.loads(path.read_text())


def save_figure(fig, output, name):
    path = output / f"{name}.svg"

    fig.savefig(
        path,
        format="svg",
        bbox_inches="tight",
        metadata={
            "Date": None,
            "Creator": "RobustLearn-Manip",
        },
    )

    plt.close(fig)

    print(
        "Created:", path,
        "| SHA-256:", sha256_file(path),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--issue127", type=Path, required=True)
    parser.add_argument("--issue126", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    exp = args.issue127
    previous = args.issue126
    output = args.output

    primary_root = exp / "held-out-benchmark"
    recovery_root = exp / "horizon-sensitivity"

    sources = {
        "primary": primary_root / "summary.json",
        "recovery": recovery_root / "summary.json",
        "trajectory": exp / "trajectory-analysis/summary.json",
        "depth": exp / "excessive-depth-audit/summary.json",
        "training": previous / "representation-matrix/summary.json",
        "development": previous / "development-benchmark/summary.json",
        "search": previous / "hyperparameter-search/summary.json",
        "tuned": previous / "hyperparameter-evaluation/summary.json",
    }

    data = {
        name: load(path)
        for name, path in sources.items()
    }

    primary = data["primary"]
    recovery = data["recovery"]
    trajectory = data["trajectory"]
    depth = data["depth"]

    assert primary["completed_evaluations"] == 4004
    assert recovery["completed_extended_evaluations"] == 510
    assert trajectory["analysed_trajectories"] == 3513
    assert depth["analysed_trajectories"] == 3513

    assert sha256_file(sources["primary"]) == (
        recovery["primary_summary_sha256"]
    )

    output.mkdir(parents=True, exist_ok=False)

    # Figure 01: translation and yaw robustness.
    print("\n[1/8] Translation robustness", flush=True)

    aggregate = {
        (row["condition"], row["candidate_id"]): row
        for row in primary["aggregates"]
    }

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.8),
        gridspec_kw={"width_ratios": [3, 1]},
    )

    x = np.asarray([0, 0.25, 0.5, 1.0, 2.0])

    for seed, color in COLORS.items():
        rows = [
            aggregate[
                condition,
                f"P6_H0_seed_{seed}",
            ]
            for condition in TRANSLATION_CONDITIONS
        ]

        rates = np.asarray([
            row["success_rate"] * 100
            for row in rows
        ])

        axes[0].plot(
            x, rates,
            marker="o",
            label=f"P6 seed {seed}",
            color=color,
        )

        randomized = rows[1:]

        lower = np.asarray([
            row["success_interval_95"][0] * 100
            for row in randomized
        ])

        upper = np.asarray([
            row["success_interval_95"][1] * 100
            for row in randomized
        ])

        axes[0].errorbar(
            x[1:],
            rates[1:],
            yerr=[
                np.maximum(0, rates[1:] - lower),
                np.maximum(0, upper - rates[1:]),
            ],
            fmt="none",
            color=color,
            alpha=0.65,
            capsize=3,
        )

    axes[0].plot(
        x,
        [
            aggregate[
                condition,
                "historical_week12",
            ]["success_rate"] * 100
            for condition in TRANSLATION_CONDITIONS
        ],
        "k--s",
        label="Historical BC",
    )

    axes[0].axhline(
        80,
        color="gray",
        linestyle=":",
        label="80% reference",
    )

    axes[0].set(
        xlabel="X/Y randomization limit (mm)",
        ylabel="Task success (%)",
        ylim=(-3, 105),
        title="Translation robustness",
    )

    axes[0].legend(fontsize=8, loc="lower left")

    yaw_rates = [
        aggregate[
            "yaw_10",
            f"P6_H0_seed_{seed}",
        ]["success_rate"] * 100
        for seed in COLORS
    ]

    axes[1].bar(
        ["42", "43", "44"],
        yaw_rates,
        color=list(COLORS.values()),
    )

    axes[1].set(
        xlabel="Training seed",
        ylabel="Task success (%)",
        ylim=(0, 105),
        title="Yaw +/-10 deg",
    )

    fig.suptitle("Frozen primary benchmark: 8.16 s horizon")

    fig.tight_layout()

    save_figure(fig, output, "01_primary_robustness")

    # Figure 02: exploratory horizon sensitivity.
    print("\n[2/8] Horizon sensitivity", flush=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    horizons = sorted({
        row["horizon_ms"]
        for row in recovery["condition_summaries"]
    })

    for condition in CONDITIONS:
        rows = sorted(
            [
                row for row in recovery["condition_summaries"]
                if row["training_seed"] is None
                and row["condition"] == condition
            ],
            key=lambda row: row["horizon_ms"],
        )

        assert len(rows) == 4

        ax.plot(
            [row["horizon_ms"] / 1000 for row in rows],
            [row["success_rate"] * 100 for row in rows],
            marker="o",
            label=LABELS[condition],
        )

    ax.plot(
        [row["horizon_ms"] / 1000 for row in recovery["overall"]],
        [row["success_rate"] * 100 for row in recovery["overall"]],
        color="black",
        linewidth=2.5,
        marker="s",
        label="Pooled P6",
    )

    ax.set(
        xlabel="Episode horizon (s)",
        ylabel="Task success (%)",
        ylim=(0, 105),
        xticks=[value / 1000 for value in horizons],
        title="Exploratory time-budget sensitivity",
    )

    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()

    save_figure(fig, output, "02_horizon_sensitivity")

    # Figure 03: terminal outcome distribution.
    print("\n[3/8] Failure outcomes", flush=True)

    fig, ax = plt.subplots(figsize=(11, 5))

    positions = np.arange(len(CONDITIONS))

    categories = [
        ("success", "#0d9488"),
        ("timeout", "#d97706"),
        ("task_failure", "#dc2626"),
        ("excessive_force", "#7c3aed"),
        ("unsafe_action", "#475569"),
        ("sensor_failure", "#64748b"),
    ]

    for horizon, shift in [(8160, -0.19), (24000, 0.19)]:
        rows = {
            row["condition"]: row
            for row in recovery["condition_summaries"]
            if row["training_seed"] is None
            and row["horizon_ms"] == horizon
        }

        bottom = np.zeros(len(CONDITIONS))

        for outcome, color in categories:
            values = np.asarray([
                rows[condition]["outcome_counts"].get(outcome, 0)
                / rows[condition]["evaluation_count"] * 100
                for condition in CONDITIONS
            ])

            ax.bar(
                positions + shift,
                values,
                width=0.36,
                bottom=bottom,
                color=color,
                alpha=0.65 if horizon == 8160 else 1.0,
                label=outcome if horizon == 24000 else None,
            )

            bottom += values

    ax.set(
        ylabel="Episode proportion (%)",
        ylim=(0, 105),
        title="Terminal outcomes: primary (left) vs extended (right)",
    )

    ax.set_xticks(
        positions,
        [LABELS[name] for name in CONDITIONS],
        rotation=20,
        ha="right",
    )

    ax.legend(fontsize=8, ncol=3, loc="upper center")

    fig.tight_layout()

    save_figure(fig, output, "03_failure_outcomes")

    # Join offline and closed-loop development data by exact run ID.
    training_rows = [
        *data["training"]["results"],
        *data["search"]["results"],
    ]

    assert len(training_rows) == 39
    assert len({row["run_id"] for row in training_rows}) == 39

    development_rows = [
        *data["development"]["results"],
        *data["tuned"]["results"],
    ]

    offline_online = []

    for row in training_rows:
        matched = [
            evaluation
            for evaluation in development_rows
            if evaluation["run_id"] == row["run_id"]
            and evaluation["runtime"] == "R0_raw"
            and evaluation["condition"] == "shifted"
        ]

        assert len(matched) == 5, row["run_id"]

        assert all(
            item["checkpoint_sha256"]
            == row["best_checkpoint_sha256"]
            for item in matched
        )

        representation = row["experiment"]["representation"]["name"]

        offline_online.append({
            "run_id": row["run_id"],
            "representation": representation,
            "training_seed": row["experiment"]["training"]["seed"],
            "normalized_validation_loss": row["best_validation_loss"],
            "physical_mae_rad": row["validation_metrics"]["mae_rad"],
            "physical_rmse_rad": row["validation_metrics"]["rmse_rad"],
            "shifted_success_count": sum(
                evaluation["success"]
                for evaluation in matched
            ),
            "shifted_evaluation_count": len(matched),
        })

    assert len(offline_online) == 39

    assert sum(
        row["shifted_evaluation_count"]
        for row in offline_online
    ) == 195

    # Figure 04: normalized loss within representation.
    print("\n[4/8] Offline normalized loss versus success", flush=True)

    representations = sorted({
        row["representation"]
        for row in offline_online
    })

    assert len(representations) == 7

    fig, axes = plt.subplots(
        2, 4,
        figsize=(14, 7),
        sharey=True,
    )

    for ax, representation in zip(
        axes.flat,
        representations,
        strict=False,
    ):
        rows = [
            row for row in offline_online
            if row["representation"] == representation
        ]

        for seed, color in COLORS.items():
            subset = [
                row for row in rows
                if row["training_seed"] == seed
            ]

            ax.scatter(
                [
                    row["normalized_validation_loss"]
                    for row in subset
                ],
                [
                    row["shifted_success_count"] / 5 * 100
                    for row in subset
                ],
                color=color,
                label=f"Seed {seed}",
                s=40,
            )

        ax.set(
            xlabel="Best normalized validation loss",
            ylim=(-5, 105),
            title=representation.replace("_", " "),
        )

        ax.set_xscale("log")

    axes[0, 0].set_ylabel("Shifted success (%)")
    axes[1, 0].set_ylabel("Shifted success (%)")

    axes.flat[-1].axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()

    axes.flat[-1].legend(
        handles,
        labels,
        loc="center",
        frameon=False,
    )

    fig.suptitle(
        "Development-only offline/online comparison: "
        "normalized losses are representation-specific"
    )

    fig.tight_layout()

    save_figure(fig, output, "04_normalized_loss_vs_success")

    # Figure 05: comparable physical prediction errors.
    print("\n[5/8] Physical prediction error versus success", flush=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for representation in representations:
        rows = [
            row for row in offline_online
            if row["representation"] == representation
        ]

        ax.scatter(
            [
                row["physical_mae_rad"] * 1000
                for row in rows
            ],
            [
                row["shifted_success_count"] / 5 * 100
                for row in rows
            ],
            s=50,
            alpha=0.8,
            label=representation.split("_")[0],
        )

    ax.set(
        xlabel="Validation absolute joint-target MAE (mrad)",
        ylabel="Shifted development success (%)",
        ylim=(-5, 105),
        title="Offline prediction accuracy versus task completion",
    )

    ax.set_xscale("log")

    ax.legend(title="Representation", ncol=2)

    fig.text(
        0.5, 0.01,
        "39 training runs; five reused development scenarios per run. "
        "Not an independent held-out comparison.",
        ha="center",
        fontsize=8,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    save_figure(fig, output, "05_physical_mae_vs_success")

    # Choose examples using the recorded deterministic median-depth rule.
    examples = []

    desired = [
        ("primary", "xy_025", "success"),
        ("primary", "xy_100", "timeout"),
        ("extended", "xy_100", "success"),
        ("extended", "xy_200", "timeout"),
        ("extended", "xy_200", "task_failure"),
    ]

    for stage, condition, outcome in desired:
        matches = [
            row for row in trajectory["representative_examples"]
            if row["stage"] == stage
            and row["condition"] == condition
            and row["outcome"] == outcome
        ]

        assert len(matches) == 1

        example = matches[0]

        root = primary_root if stage == "primary" else recovery_root

        path = root / "traces" / example["artifact_name"]

        assert sha256_file(path) == example["artifact_sha256"]

        result = read_trace(path)["rollout"]

        assert result["outcome"] == outcome

        examples.append((example, result))

    # Figure 06: actual time-resolved trajectories.
    print("\n[6/8] Representative trajectory measurements", flush=True)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(11, 10),
        sharex=True,
    )

    for example, result in examples:
        trace = result["physics_trace"]

        times = [row["time_s"] for row in trace]

        label = (
            f"{example['stage']} / "
            f"{example['condition']} / "
            f"{example['outcome']} / "
            f"seed {example['training_seed']}"
        )

        axes[0].plot(
            times,
            [row["insertion_depth_m"] * 1000 for row in trace],
            label=label,
        )

        axes[1].plot(
            times,
            [row["lateral_error_m"] * 1000 for row in trace],
        )

        axes[2].plot(
            times,
            [row["wrist_force_n"] for row in trace],
        )

    axes[0].axhline(10, color="green", linestyle="--")
    axes[0].axhline(0, color="gray", linestyle=":")
    axes[1].axhline(1, color="green", linestyle="--")
    axes[1].axhline(2.2, color="red", linestyle=":")
    axes[2].axhline(50, color="red", linestyle="--")

    for ax in axes:
        ax.axvline(8.16, color="gray", linestyle=":")

    axes[0].set_ylabel("Insertion depth (mm)")
    axes[1].set_ylabel("Lateral error (mm)")
    axes[2].set_ylabel("Wrist force magnitude (N)")
    axes[2].set_xlabel("Simulation time (s)")

    axes[0].legend(fontsize=7)

    fig.suptitle(
        "Recorded representative P6 trajectories "
        "(median final-depth selection)"
    )

    fig.tight_layout()

    save_figure(fig, output, "06_representative_trajectories")

    # Figure 07: actual selected normalized features.
    print("\n[7/8] Normalized feature evolution", flush=True)

    fig, axes = plt.subplots(
        len(examples), 1,
        figsize=(11, 13),
        sharex=True,
    )

    for ax, (example, result) in zip(
        axes,
        examples,
        strict=True,
    ):
        attempts = [
            row for row in result["attempts"]
            if row["prediction"] is not None
        ]

        time = np.asarray([
            row["time_s"] for row in attempts
        ])

        values = np.asarray([
            row["prediction"]["variant_normalized_observation"]
            for row in attempts
        ])

        assert values.shape == (len(time), 10)

        for index, name in enumerate(FEATURES):
            ax.plot(
                time,
                values[:, index],
                label=name,
                linewidth=2 if index == 1 else 0.9,
                alpha=1 if index == 1 else 0.65,
            )

        ax.axhline(3, color="gray", linestyle=":")
        ax.axhline(-3, color="gray", linestyle=":")
        ax.axvline(8.16, color="gray", linestyle=":")

        ax.set(
            ylabel="Normalized input",
            title=(
                f"{example['stage']} / "
                f"{example['condition']} / "
                f"{example['outcome']} / "
                f"seed {example['training_seed']}"
            ),
        )

    axes[0].legend(
        fontsize=7,
        ncol=5,
        loc="upper right",
    )

    axes[-1].set_xlabel("Simulation time (s)")

    fig.suptitle(
        "Policy inputs: training-fitted normalization with scale floors"
    )

    fig.tight_layout()

    save_figure(fig, output, "07_normalized_feature_evolution")

    # Figure 08: excessive-depth empirical survival curves.
    print("\n[8/8] Excessive-depth behavior", flush=True)

    depth_records = depth["records"]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    thresholds = np.linspace(10, 60, 251)

    for stage, outcome, color in [
        ("primary", "success", "#0d9488"),
        ("primary", "timeout", "#2563eb"),
        ("extended", "success", "#16a34a"),
        ("extended", "timeout", "#dc2626"),
        ("extended", "task_failure", "#d97706"),
    ]:
        rows = [
            row for row in depth_records
            if row["stage"] == stage
            and row["outcome"] == outcome
        ]

        maxima = np.asarray([
            row["maximum_depth_mm"]
            for row in rows
        ])

        assert len(maxima) > 0

        rates = [
            float(np.mean(maxima > threshold)) * 100
            for threshold in thresholds
        ]

        ax.step(
            thresholds,
            rates,
            where="post",
            color=color,
            label=f"{stage} {outcome} (n={len(rows)})",
        )

    ax.set(
        xlabel="Maximum observed insertion depth threshold (mm)",
        ylabel="Episodes exceeding threshold (%)",
        ylim=(0, 105),
        title="Excessive-depth behavior by outcome group",
    )

    ax.legend(fontsize=8)

    fig.text(
        0.5, 0.01,
        "Diagnostic thresholds only; "
        "no physically safe maximum depth established.",
        ha="center",
        fontsize=8,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    save_figure(fig, output, "08_excessive_depth")

    # Retain exact numerical inputs and source identities.
    save_json(
        output / "offline_online_data.json",
        offline_online,
    )

    example_index = [
        {
            "stage": row["stage"],
            "evaluation_id": row["evaluation_id"],
            "artifact_name": row["artifact_name"],
            "artifact_sha256": row["artifact_sha256"],
        }
        for row, _ in examples
    ]

    save_json(
        output / "trajectory_examples.json",
        example_index,
    )

    figures = sorted(output.glob("*.svg"))

    assert len(figures) == 8

    manifest = {
        "schema_version": 1,
        "figure_count": len(figures),
        "offline_online_training_runs": len(offline_online),
        "development_evaluations": 195,
        "representative_trajectories": example_index,
        "source_sha256": {
            name: sha256_file(path)
            for name, path in sources.items()
        },
        "plotting_source_sha256": sha256_file(Path(__file__)),
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "files": {
            path.name: sha256_file(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        },
        "development_outcome_counts": dict(
            Counter(
                row["shifted_success_count"]
                for row in offline_online
            )
        ),
        "limitations": [
            "Normalized losses are representation-specific.",
            "Offline/online comparison uses development scenarios.",
            "Intervals describe fixed checkpoints, not training populations.",
            "Primary and extended episodes are not independent samples.",
            "Trajectory examples follow the recorded median-depth rule.",
            "Goal-space errors are not expert-relative imitation errors.",
            "Wrist force does not establish collision-specific causes.",
        ],
    }

    save_json(output / "manifest.json", manifest)

    print("\n===== FIGURE GENERATION COMPLETE =====")
    print("Figures:", len(figures))
    print("Training runs matched:", len(offline_online))
    print("Matched development evaluations: 195")
    print("Representative trajectories:", len(examples))
    print("Manifest SHA-256:", sha256_file(output / "manifest.json"))


if __name__ == "__main__":
    main()
