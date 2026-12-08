
"""Comparative experiment visualization for the S.O.S. project."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import ALGORITHM_NAMES, RESULTS_DIR, MAX_STEPS
from evaluation.metrics import (
    moving_episode_metrics,
    convergence_diagnostics,
)


ALGORITHM_COLORS = {
    "policy_iteration": "#2563eb",
    "q_learning": "#16a34a",
    "reinforce": "#ea580c",
}


COMPARATIVE_METRICS = {
    "mean_episode_reward": "Mean Episode Reward",
    "success_rate_percent": "Success Rate (%)",
    "mean_episode_steps": "Mean Episode Steps",
    "total_training_time_seconds": "Training Time (seconds)",
    "mean_batteries_collected": "Mean Batteries Collected",
    "mean_hazard_encounters": "Mean Hazard Encounters",
}


def save_figure(fig, path):
    """Save a PNG figure without overwriting existing results."""

    path = Path(path)

    try:
        if path.suffix.lower() != ".png":
            raise ValueError("Figure path must end in .png.")

        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("xb") as file:
            fig.savefig(
                file,
                format="png",
                dpi=150,
                bbox_inches="tight",
            )

    finally:
        plt.close(fig)

    return path



def plot_comparative_metric(summaries, metric, output_path):
    """Compare run-level means and sample standard deviations."""

    if metric not in COMPARATIVE_METRICS:
        raise ValueError(f"Unsupported comparative metric: {metric}")

    summaries = list(summaries)

    if not summaries:
        raise ValueError("Aggregate summaries cannot be empty.")

    modes = {summary["mode"] for summary in summaries}

    if len(modes) != 1:
        raise ValueError("Cannot mix validation and final results.")

    algorithms = [
        summary["algorithm"]
        for summary in summaries
    ]

    if len(set(algorithms)) != len(algorithms):
        raise ValueError("Each algorithm must appear once.")

    fig, ax = plt.subplots(figsize=(8, 5.5))

    try:
        plotted = 0
        plotted_means = []

        for index, summary in enumerate(summaries):

            algorithm = summary["algorithm"]
            statistics = summary["metrics"][metric]

            mean_value = statistics["mean"]
            sample_std = statistics["sample_std"]

            if mean_value is None:
                continue

            plotted_means.append(mean_value)

            ax.bar(
                index,
                mean_value,
                color=ALGORITHM_COLORS[algorithm],
                width=0.6,
                alpha=0.85,
            )

            if sample_std is not None:
                ax.errorbar(
                    index,
                    mean_value,
                    yerr=sample_std,
                    fmt="none",
                    color="black",
                    capsize=5,
                )

            # Display exact mean values above error bars.

            if metric == "total_training_time_seconds":
                value_label = f"{mean_value:.4f} s"

            elif metric == "success_rate_percent":
                value_label = f"{mean_value:.2f}%"

            else:
                value_label = f"{mean_value:.2f}"

            annotation_y = mean_value + (
                sample_std if sample_std is not None else 0
            )

            ax.annotate(
                value_label,
                xy=(index, annotation_y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

            plotted += 1

        if plotted == 0:
            raise ValueError("No available metric values to plot.")

        ax.set_xticks(
            range(len(algorithms)),
            [ALGORITHM_NAMES[a] for a in algorithms],
        )

        label = COMPARATIVE_METRICS[metric]

        ax.set_ylabel(label)

        ax.set_title(
            f"{label} — {next(iter(modes)).title()}"
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.7,
        )

        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        ax.margins(y=0.15)

        note = (
            "Bars: mean across independent runs. "
            "Error bars: +/- 1 sample SD."
        )

        if metric == "success_rate_percent":

            note += (
                "\nActual success rates are bounded by 0-100%; "
                "SD intervals may extend beyond these limits."
            )

        elif metric == "mean_episode_steps":

            note += (
                f"\nActual episodes are limited to {MAX_STEPS} steps; "
                "SD intervals may exceed this limit."
            )

        elif metric == "mean_hazard_encounters":

            if all(value == 0 for value in plotted_means):

                ax.set_ylim(0, 1)

                note += (
                    "\nNo hazard encounters were recorded "
                    "in the evaluated runs."
                )

        elif metric == "total_training_time_seconds":

            note += (
                "\nRecorded times may reflect different "
                "hardware and software environments."
            )

        fig.text(
            0.5,
            0.025,
            note,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#555555",
        )

        fig.tight_layout(
            rect=(0, 0.12, 1, 1)
        )

        return save_figure(fig, output_path)

    finally:
        plt.close(fig)


def read_training_logs(path):
    """Restore typed training records from the shared CSV schema."""

    integer_fields = {
        "seed",
        "progress_index",
        "episode_steps",
        "evaluation_sweeps",
    }

    float_fields = {
        "episode_reward",
        "convergence_delta",
        "training_time_seconds",
        "epsilon",
        "mean_abs_td_error",
        "policy_update_norm",
    }

    boolean_fields = {
        "success",
        "policy_stable",
    }

    records = []

    with Path(path).open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        for row in csv.DictReader(file):

            record = {}

            for field, value in row.items():

                if value == "":
                    record[field] = None

                elif field in integer_fields:
                    record[field] = int(value)

                elif field in float_fields:
                    record[field] = float(value)

                elif field in boolean_fields:
                    if value not in ("True", "False"):
                        raise ValueError(
                            f"Invalid Boolean value: {value}"
                        )

                    record[field] = value == "True"

                else:
                    record[field] = value

            records.append(record)

    if not records:
        raise ValueError("Training log is empty.")

    return records


def plot_learning_curves(
    training_runs,
    output_path,
    window=50,
    metric="moving_mean_episode_reward",
):
    """Plot episode-based learning curves across independent seeds."""

    metric_labels = {
        "moving_mean_episode_reward": "Moving Mean Reward",
        "moving_success_rate_percent": "Moving Success Rate (%)",
    }

    if metric not in metric_labels:
        raise ValueError(f"Unsupported learning metric: {metric}")

    grouped = {}

    for records in training_runs:

        points = moving_episode_metrics(records, window)

        if not points:
            continue

        algorithm = points[0]["algorithm"]
        grouped.setdefault(algorithm, []).append(points)

    if not grouped:
        raise ValueError(
            "No episode-based runs with complete moving windows."
        )

    fig, ax = plt.subplots(figsize=(10, 5))

    try:
        plotted = 0

        for algorithm, runs in grouped.items():

            indices = sorted(
                set.intersection(
                    *[
                        {
                            point["progress_index"]
                            for point in run
                            if point[metric] is not None
                        }
                        for run in runs
                    ]
                )
            )

            if not indices:
                continue

            values = []

            for run in runs:

                lookup = {
                    point["progress_index"]: point[metric]
                    for point in run
                }

                values.append(
                    [lookup[index] for index in indices]
                )

            matrix = np.asarray(values, dtype=float)

            mean_values = matrix.mean(axis=0)

            color = ALGORITHM_COLORS[algorithm]

            ax.plot(
                indices,
                mean_values,
                label=ALGORITHM_NAMES[algorithm],
                color=color,
                linewidth=2,
            )

            if len(runs) > 1:

                std_values = matrix.std(axis=0, ddof=1)

                ax.fill_between(
                    indices,
                    mean_values - std_values,
                    mean_values + std_values,
                    color=color,
                    alpha=0.15,
                )

            plotted += 1

        if plotted == 0:
            raise ValueError("No comparable learning curve data.")

        ax.set_xlabel("Training Episode")
        ax.set_ylabel(metric_labels[metric])

        ax.set_title(
            f"{metric_labels[metric]} "
            f"(window={window})"
        )


        ax.legend()
        ax.grid(alpha=0.25)

        note = (
            "Solid lines: mean across independent runs. "
            "Shaded areas: +/- 1 sample SD when available."
        )

        if metric == "moving_success_rate_percent":

            note += (
                "\nActual success rates are bounded by 0-100%; "
                "SD intervals may extend beyond these limits."
            )

        fig.text(
            0.5,
            0.025,
            note,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#555555",
        )

        fig.tight_layout(
            rect=(0, 0.12, 1, 1)
        )

        return save_figure(fig, output_path)

    finally:
        plt.close(fig)



def plot_convergence(training_runs, algorithm, output_path):
    """Plot algorithm-specific diagnostics on their native progress axis."""

    diagnostic_fields = {
        "policy_iteration": (
            "convergence_delta",
            "evaluation_sweeps",
        ),
        "q_learning": (
            "convergence_delta",
            "mean_abs_td_error",
        ),
        "reinforce": (
            "policy_update_norm",
        ),
    }

    if algorithm not in diagnostic_fields:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    runs = []

    for records in training_runs:

        points = convergence_diagnostics(records)

        if points and points[0]["algorithm"] == algorithm:
            runs.append(points)

    if not runs:
        raise ValueError("No matching convergence records.")

    fields = [
        field
        for field in diagnostic_fields[algorithm]
        if any(
            point.get(field) is not None
            for run in runs
            for point in run
        )
    ]

    if not fields:
        raise ValueError("No convergence diagnostics available.")

    fig, axes = plt.subplots(
        len(fields),
        1,
        figsize=(9, 3.5 * len(fields)),
        squeeze=False,
    )

    try:
        for ax, field in zip(axes[:, 0], fields):

            for run in runs:

                points = [
                    point
                    for point in run
                    if point.get(field) is not None
                ]

                if not points:
                    continue

                ax.plot(
                    [
                        point["progress_index"]
                        for point in points
                    ],
                    [
                        point[field]
                        for point in points
                    ],
                    label=f"Seed {run[0]['seed']}",
                    alpha=0.8,
                )

            ax.set_ylabel(field.replace("_", " ").title())

            ax.set_xlabel(
                "Policy Iteration"
                if algorithm == "policy_iteration"
                else "Training Episode"
            )

            ax.grid(alpha=0.25)
            ax.legend()

        fig.suptitle(
            f"{ALGORITHM_NAMES[algorithm]} — Convergence"
        )

        fig.tight_layout()

        return save_figure(fig, output_path)

    finally:
        plt.close(fig)


def plot_policy_iteration_progress(training_runs, output_path):
    """Plot Policy Iteration rewards on a separate iteration axis."""

    fig, ax = plt.subplots(figsize=(8, 5))

    try:
        plotted = 0

        for records in training_runs:

            if not records:
                continue

            if records[0]["algorithm"] != "policy_iteration":
                continue

            ax.plot(
                [row["progress_index"] for row in records],
                [row["episode_reward"] for row in records],
                marker="o",
                label=f"Seed {records[0]['seed']}",
            )

            plotted += 1

        if plotted == 0:
            raise ValueError("No Policy Iteration records.")

        ax.set_xlabel("Policy Iteration")
        ax.set_ylabel("Greedy Rollout Reward")
        ax.set_title("Policy Iteration — Policy Progress")
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        return save_figure(fig, output_path)

    finally:
        plt.close(fig)


def generate_experiment_plots(
    experiment_result,
    results_dir=RESULTS_DIR,
    window=50,
):
    """Generate comparative and training figures for an experiment."""

    root = Path(results_dir)

    mode = experiment_result["mode"]
    experiment_id = experiment_result["experiment_id"]

    if mode not in ("validation", "final"):
        raise ValueError("Invalid experiment mode.")

    if (
        not isinstance(experiment_id, str)
        or not experiment_id
        or not all(
            character.isascii()
            and (
                character.isalnum()
                or character in "_-"
            )
            for character in experiment_id
        )
    ):
        raise ValueError("Invalid experiment_id.")

    summaries = experiment_result["aggregate_summaries"]

    training_runs = [
        read_training_logs(
            root / artifact["training_log_path"]
        )
        for artifact in experiment_result["run_artifacts"]
    ]

    output_dir = (
        root / "figures" / mode / experiment_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    paths = []

    for metric in COMPARATIVE_METRICS:

        paths.append(
            plot_comparative_metric(
                summaries,
                metric,
                output_dir / f"comparative_{metric}.png",
            )
        )

    episode_runs = [
        records
        for records in training_runs
        if (
            records[0]["progress_unit"] == "episode"
            and len(records) >= window
        )
    ]

    if episode_runs:

        for metric in (
            "moving_mean_episode_reward",
            "moving_success_rate_percent",
        ):

            paths.append(
                plot_learning_curves(
                    episode_runs,
                    output_dir / f"{metric}.png",
                    window=window,
                    metric=metric,
                )
            )

    algorithms = {
        records[0]["algorithm"]
        for records in training_runs
    }

    for algorithm in sorted(algorithms):

        paths.append(
            plot_convergence(
                training_runs,
                algorithm,
                output_dir / f"{algorithm}_convergence.png",
            )
        )

    if "policy_iteration" in algorithms:

        paths.append(
            plot_policy_iteration_progress(
                training_runs,
                output_dir / "policy_iteration_progress.png",
            )
        )

    return paths
