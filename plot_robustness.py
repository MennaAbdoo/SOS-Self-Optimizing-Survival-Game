"""
Generate publication-ready robustness plots from EXISTING CSV results.
This script does not rerun evaluation, train agents, or modify model files.

Run from the project root:
    python plot_robustness.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path("results/robustness/20261211_040841")
METRICS_DIR = RUN_DIR / "metrics"
PLOTS_DIR = RUN_DIR / "plots"

ALGORITHM_ORDER = ["policy_iteration", "q_learning", "reinforce"]
CONDITION_ORDER = [
    "original",
    "starting_states",
    "stochastic_dynamics",
    "modified_rewards",
]

DISPLAY_NAMES = {
    "policy_iteration": "Policy Iteration",
    "q_learning": "Q-Learning",
    "reinforce": "REINFORCE",
}
CONDITION_NAMES = {
    "original": "Original",
    "starting_states": "Starting States",
    "stochastic_dynamics": "Stochastic Dynamics",
    "modified_rewards": "Modified Rewards",
}


def require_columns(df, columns, filename):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def ordered_subset(df, algorithm):
    subset = df[df["algorithm"] == algorithm].copy()
    subset["condition"] = pd.Categorical(
        subset["condition"],
        categories=CONDITION_ORDER,
        ordered=True,
    )
    return subset.sort_values("condition")


def save_combined_return_plot(aggregate):
    """Overview chart; useful for comparing all three algorithms."""
    require_columns(
        aggregate,
        ["algorithm", "condition", "mean_return", "return_sd_across_seeds"],
        "aggregate_metrics.csv",
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(CONDITION_ORDER))
    width = 0.24

    for index, algorithm in enumerate(ALGORITHM_ORDER):
        subset = aggregate[aggregate["algorithm"] == algorithm].set_index("condition")
        means = [subset.loc[c, "mean_return"] for c in CONDITION_ORDER]
        errors = [subset.loc[c, "return_sd_across_seeds"] for c in CONDITION_ORDER]
        positions = x + (index - 1) * width

        ax.bar(
            positions,
            means,
            width,
            yerr=errors,
            capsize=4,
            label=DISPLAY_NAMES[algorithm],
        )

    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_NAMES[c] for c in CONDITION_ORDER])
    ax.set_ylabel("Mean Episode Return")
    ax.set_title("Mean Episode Return Across Environment Conditions")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "mean_episode_return.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_individual_return_plots(aggregate):
    """
    Separate y-axis for each algorithm so small changes are visible
    without REINFORCE's large negative returns compressing the scale.
    """
    for algorithm in ALGORITHM_ORDER:
        subset = aggregate[aggregate["algorithm"] == algorithm].set_index("condition")
        means = [subset.loc[c, "mean_return"] for c in CONDITION_ORDER]
        errors = [subset.loc[c, "return_sd_across_seeds"] for c in CONDITION_ORDER]

        fig, ax = plt.subplots(figsize=(9, 5.5))
        x = np.arange(len(CONDITION_ORDER))

        bars = ax.bar(
            x,
            means,
            yerr=errors,
            capsize=5,
            width=0.58,
        )

        ax.axhline(0, color="black", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_NAMES[c] for c in CONDITION_ORDER])
        ax.set_ylabel("Mean Episode Return")
        ax.set_title(
            f"Mean Episode Return — {DISPLAY_NAMES[algorithm]}"
        )
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        # Label bars with their actual mean values.
        for bar, value in zip(bars, means):
            if value >= 0:
                y = bar.get_height()
                va = "bottom"
                offset = 4
            else:
                y = bar.get_height()
                va = "top"
                offset = -4

            ax.annotate(
                f"{value:.1f}",
                (bar.get_x() + bar.get_width() / 2, y),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=9,
            )

        fig.tight_layout()
        filename = f"mean_return_{algorithm}.png"
        fig.savefig(PLOTS_DIR / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)


def save_success_plot(aggregate):
    require_columns(
        aggregate,
        ["algorithm", "condition", "success_rate_percent"],
        "aggregate_metrics.csv",
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(CONDITION_ORDER))
    width = 0.24

    for index, algorithm in enumerate(ALGORITHM_ORDER):
        subset = aggregate[aggregate["algorithm"] == algorithm].set_index("condition")
        values = [subset.loc[c, "success_rate_percent"] for c in CONDITION_ORDER]
        positions = x + (index - 1) * width

        bars = ax.bar(
            positions,
            values,
            width,
            label=DISPLAY_NAMES[algorithm],
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_NAMES[c] for c in CONDITION_ORDER])
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Success Rate Across Environment Conditions")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "success_rate.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_return_change_plot(changes):
    require_columns(
        changes,
        ["algorithm", "condition", "return_change"],
        "paired_changes_vs_original.csv",
    )

    summary = (
        changes.groupby(["algorithm", "condition"], observed=False)["return_change"]
        .agg(["mean", "std"])
        .reset_index()
    )

    non_original = [c for c in CONDITION_ORDER if c != "original"]
    fig, ax = plt.subplots(figsize=(11, 7))
    x = np.arange(len(non_original))
    width = 0.24

    for index, algorithm in enumerate(ALGORITHM_ORDER):
        subset = summary[summary["algorithm"] == algorithm].set_index("condition")
        means = [subset.loc[c, "mean"] for c in non_original]
        errors = [
            0 if pd.isna(subset.loc[c, "std"]) else subset.loc[c, "std"]
            for c in non_original
        ]
        positions = x + (index - 1) * width

        ax.bar(
            positions,
            means,
            width,
            yerr=errors,
            capsize=4,
            label=DISPLAY_NAMES[algorithm],
        )

    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_NAMES[c] for c in non_original])
    ax.set_ylabel("Change in Mean Return (Variant − Original)")
    ax.set_title("Performance Change Relative to Original Environment")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / "return_change_vs_original.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_seed_variability_plot(per_model):
    require_columns(
        per_model,
        ["algorithm", "seed", "condition", "mean_return"],
        "per_model_metrics.csv",
    )

    fig, axes = plt.subplots(1, 3, figsize=(17, 6), sharey=False)

    for ax, algorithm in zip(axes, ALGORITHM_ORDER):
        subset = ordered_subset(per_model, algorithm)
        data = [
            subset[subset["condition"] == condition]["mean_return"].tolist()
            for condition in CONDITION_ORDER
        ]

        ax.boxplot(
            data,
            tick_labels=[CONDITION_NAMES[c] for c in CONDITION_ORDER],
            showmeans=True,
        )
        ax.set_title(DISPLAY_NAMES[algorithm])
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel("Mean Return per Training Seed")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    fig.suptitle("Variation Across the Five Independent Training Seeds")
    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / "training_seed_variability.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    aggregate_path = METRICS_DIR / "aggregate_metrics.csv"
    per_model_path = METRICS_DIR / "per_model_metrics.csv"
    changes_path = METRICS_DIR / "paired_changes_vs_original.csv"

    for path in [aggregate_path, per_model_path, changes_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required results file not found: {path}")

    aggregate = pd.read_csv(aggregate_path)
    per_model = pd.read_csv(per_model_path)
    changes = pd.read_csv(changes_path)

    save_combined_return_plot(aggregate)
    save_individual_return_plots(aggregate)
    save_success_plot(aggregate)
    save_return_change_plot(changes)
    save_seed_variability_plot(per_model)

    print("Enhanced plots created successfully.")
    print("No evaluation was rerun and no trained model was modified.")
    print(f"Output folder: {PLOTS_DIR.resolve()}")
    for path in sorted(PLOTS_DIR.glob("*.png")):
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
