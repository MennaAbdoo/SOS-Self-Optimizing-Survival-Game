
"""Generate unified comparisons from verified final experiments."""

import argparse
from pathlib import Path

from evaluation.plots import (
    COMPARATIVE_METRICS,
    plot_comparative_metric,
    read_training_logs,
    plot_learning_curves,
    plot_convergence,
    plot_policy_iteration_progress,
)
from config import (
    RESULTS_DIR,
    EXPERIMENT_SEEDS,
    EVALUATION_EPISODES,
    ALGORITHM_NAMES,
)
from experiments.run_experiments import (
    save_json,
    save_csv,
    flatten_aggregate,
)

from experiments.validate_results import (
    validate_all_manifests,
    require,
)

from evaluation.metrics import aggregate_runs


ALGORITHMS = (
    "policy_iteration",
    "q_learning",
    "reinforce",
)
FINAL_EXPERIMENTS = {
    "policy_iteration": "pi_final_v1",
    "q_learning": "q_learning_unified_final_v1",
    "reinforce": "reinforce_final_v1",
}

DEFAULT_COMPARISON_ID = "comparison_v1"


# ============================================================
# Comparison Reliability Helpers
# ============================================================


def validate_comparison_id(comparison_id):
    """Reject invalid or unsafe comparison identifiers."""

    require(
        isinstance(comparison_id, str)
        and bool(comparison_id)
        and all(
            character.isascii()
            and (
                character.isalnum()
                or character in "_-"
            )
            for character in comparison_id
        ),
        "Invalid comparison identifier.",
    )


def check_comparison_output_paths(
    results_dir,
    comparison_id,
):
    """Reject existing comparison directories before writing."""

    validate_comparison_id(comparison_id)

    results_dir = Path(results_dir)

    metrics_dir = (
        results_dir
        / "metrics"
        / "final"
        / comparison_id
    )

    figures_dir = (
        results_dir
        / "figures"
        / "final"
        / comparison_id
    )

    for directory in (metrics_dir, figures_dir):

        if directory.exists() or directory.is_symlink():

            raise FileExistsError(
                f"Comparison output already exists: "
                f"{directory}"
            )

    return metrics_dir, figures_dir

# ============================================================
# Final Results Collection
# ============================================================


def collect_final_results(results_dir=RESULTS_DIR):
    """Collect verified final runs for all three algorithms."""

    report = validate_all_manifests(results_dir)

    require(
        not report["failed"],
        "Results validation failed. Comparison aborted.",
    )

    final_runs = [
        run
        for run in report["validated_runs"]
        if run["mode"] == "final"
    ]

    expected_run_count = (
        len(ALGORITHMS) * len(EXPERIMENT_SEEDS)
    )

    require(
        len(final_runs) == expected_run_count,
        "Incorrect number of final runs.",
    )

    grouped_runs = {}

    for algorithm in ALGORITHMS:

        runs = [
            run
            for run in final_runs
            if run["algorithm"] == algorithm
        ]

        runs.sort(key=lambda run: run["seed"])

        require(
            tuple(run["seed"] for run in runs)
            == tuple(EXPERIMENT_SEEDS),
            f"Incorrect final seeds: {algorithm}",
        )

        configuration_ids = {
            run["configuration_id"]
            for run in runs
        }

        require(
            len(configuration_ids) == 1,
            f"Inconsistent final configuration: {algorithm}",
        )

        require(
            all(
                run["evaluation_record_count"]
                == EVALUATION_EPISODES
                for run in runs
            ),
            f"Incorrect evaluation budget: {algorithm}",
        )

        grouped_runs[algorithm] = runs

    return grouped_runs


# ============================================================
# Cross-Experiment Aggregation
# ============================================================


def aggregate_final_results(grouped_runs):
    """Aggregate independent runs for each algorithm."""

    aggregates = []

    for algorithm in ALGORITHMS:

        summaries = [
            run["recalculated_metrics"]
            for run in grouped_runs[algorithm]
        ]

        aggregate = aggregate_runs(summaries)

        require(
            aggregate["run_count"]
            == len(EXPERIMENT_SEEDS),
            f"Incorrect aggregate run count: {algorithm}",
        )

        aggregates.append(aggregate)

    return aggregates


# ============================================================
# Comparison Summary
# ============================================================


def print_comparison_summary(grouped_runs, aggregates):
    """Display the verified final comparison."""

    print("\nFinal Cross-Algorithm Comparison")
    print("=" * 65)

    for aggregate in aggregates:

        algorithm = aggregate["algorithm"]
        metrics = aggregate["metrics"]
        runs = grouped_runs[algorithm]

        print(f"\nAlgorithm: {ALGORITHM_NAMES[algorithm]}")
        print("-" * 65)

        print(f"Independent runs: {len(runs)}")

        print(
            "Seeds: "
            + ", ".join(
                str(run["seed"])
                for run in runs
            )
        )

        evaluation_count = sum(
            run["evaluation_record_count"]
            for run in runs
        )

        print(f"Evaluation episodes: {evaluation_count}")

        selected_metrics = {
            "mean_episode_reward": "Average reward",
            "success_rate_percent": "Success rate (%)",
            "mean_episode_steps": "Average episode steps",
            "total_training_time_seconds": "Training time (s)",
            "mean_batteries_collected": "Collected batteries",
            "mean_hazard_encounters": "Hazard encounters",
        }

        for metric, label in selected_metrics.items():

            values = metrics[metric]

            mean = values["mean"]
            std = values["sample_std"]

            if mean is None:
                formatted = "N/A"

            elif std is None:
                formatted = f"{mean:.6f} (SD unavailable)"

            else:
                formatted = f"{mean:.6f} +/- {std:.6f}"

            print(f"{label}: {formatted}")

    total_runs = sum(
        len(runs)
        for runs in grouped_runs.values()
    )

    total_episodes = sum(
        run["evaluation_record_count"]
        for runs in grouped_runs.values()
        for run in runs
    )

    print("\n" + "=" * 65)
    print(f"Algorithms compared: {len(aggregates)}")
    print(f"Total final runs: {total_runs}")
    print(f"Total final evaluation episodes: {total_episodes}")

    print(
        "Training times are recorded measurements and "
        "may not be directly comparable across different "
        "hardware and software environments."
    )


# ============================================================
# Final Comparative Tables
# ============================================================


def save_comparison_tables(
    grouped_runs,
    aggregates,
    results_dir=RESULTS_DIR,
    comparison_id=DEFAULT_COMPARISON_ID,
):
    """Save verified final comparison tables."""

    validate_comparison_id(comparison_id)

    output_dir = (
        Path(results_dir)
        / "metrics"
        / "final"
        / comparison_id
    )

    # Never overwrite an existing comparison.
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    run_summaries = [
        run["recalculated_metrics"]
        for algorithm in ALGORITHMS
        for run in grouped_runs[algorithm]
    ]

    comparative_records = [
        flatten_aggregate(aggregate)
        for aggregate in aggregates
    ]

    configuration = {
        "comparison_id": comparison_id,
        "mode": "final",
        "algorithms": list(ALGORITHMS),
        "source_experiments": FINAL_EXPERIMENTS,
        "seeds": list(EXPERIMENT_SEEDS),
        "independent_runs_per_algorithm": len(
            EXPERIMENT_SEEDS
        ),
        "evaluation_episodes_per_run": EVALUATION_EPISODES,
        "total_runs": len(run_summaries),
        "total_evaluation_episodes": sum(
            run["evaluation_record_count"]
            for runs in grouped_runs.values()
            for run in runs
        ),
        "configuration_ids": {
            aggregate["algorithm"]:
                aggregate["configuration_id"]
            for aggregate in aggregates
        },
        "aggregation_method": (
            "Equal-weight mean and sample standard "
            "deviation across independent runs."
        ),
        "training_time_limitation": (
            "Recorded training times may not be directly "
            "comparable across different hardware and "
            "software environments."
        ),
        "environment_limitation": (
            "Evaluation uses a fixed deterministic "
            "environment and deterministic action selection. "
            "Repeated evaluation episodes do not establish "
            "generalization to unseen environments."
        ),
    }

    paths = {
        "run_summaries_path":
            output_dir / "run_summaries.csv",

        "comparative_path":
            output_dir / "comparative_metrics.csv",

        "aggregate_path":
            output_dir / "aggregate_metrics.json",

        "configuration_path":
            output_dir / "comparison_config.json",
    }


    save_csv(
        run_summaries,
        paths["run_summaries_path"],
    )

    save_csv(
        comparative_records,
        paths["comparative_path"],
    )

    save_json(
        aggregates,
        paths["aggregate_path"],
    )

    save_json(
        configuration,
        paths["configuration_path"],
    )


    print("\nFinal Comparative Tables")
    print("-" * 65)

    for path in paths.values():
        print(f"Saved: {path}")

    return paths


# ============================================================
# Final Comparative Figures
# ============================================================


def generate_comparison_figures(
    aggregates,
    results_dir=RESULTS_DIR,
    comparison_id=DEFAULT_COMPARISON_ID,
):
    """Generate cross-algorithm comparative figures."""

    validate_comparison_id(comparison_id)

    output_dir = (
        Path(results_dir)
        / "figures"
        / "final"
        / comparison_id
    )

    # Prevent accidental overwriting.
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    figure_paths = []

    for metric in COMPARATIVE_METRICS:

        output_path = (
            output_dir / f"{metric}.png"
        )

        plot_comparative_metric(
            aggregates,
            metric,
            output_path,
        )

        figure_paths.append(output_path)

    print("\nFinal Comparative Figures")
    print("-" * 65)

    for path in figure_paths:
        print(f"Saved: {path}")

    print(
        f"Total comparative figures: "
        f"{len(figure_paths)}"
    )

    return figure_paths


# ============================================================
# Learning Curves and Convergence Figures
# ============================================================


def generate_training_figures(
    grouped_runs,
    results_dir=RESULTS_DIR,
    comparison_id=DEFAULT_COMPARISON_ID,
    window=50,
):
    """Generate learning and convergence figures."""

    validate_comparison_id(comparison_id)

    require(
        isinstance(window, int)
        and not isinstance(window, bool)
        and window > 0,
        "Moving average window must be a positive integer.",
    )

    output_dir = (
        Path(results_dir)
        / "figures"
        / "final"
        / comparison_id
    )

    require(
        output_dir.is_dir(),
        "Comparative figures directory does not exist.",
    )

    training_runs = []

    for algorithm in ALGORITHMS:

        for run in grouped_runs[algorithm]:

            training_log_path = (
                run["paths"]["training_log_path"]
            )

            records = read_training_logs(
                training_log_path
            )

            training_runs.append(records)

    figure_paths = []

    # Model-free learning curves.

    learning_metrics = (
        "moving_mean_episode_reward",
        "moving_success_rate_percent",
    )

    for metric in learning_metrics:

        output_path = output_dir / f"{metric}.png"

        plot_learning_curves(
            training_runs,
            output_path,
            window=window,
            metric=metric,
        )

        figure_paths.append(output_path)

    # Algorithm-specific convergence diagnostics.

    for algorithm in ALGORITHMS:

        output_path = (
            output_dir
            / f"{algorithm}_convergence.png"
        )

        plot_convergence(
            training_runs,
            algorithm,
            output_path,
        )

        figure_paths.append(output_path)

    # Policy Iteration uses iterations, not episodes.

    output_path = (
        output_dir
        / "policy_iteration_progress.png"
    )

    plot_policy_iteration_progress(
        training_runs,
        output_path,
    )

    figure_paths.append(output_path)

    print("\nLearning and Convergence Figures")
    print("-" * 65)

    for path in figure_paths:
        print(f"Saved: {path}")

    print(
        f"Total training figures: "
        f"{len(figure_paths)}"
    )

    return figure_paths

# ============================================================
# Main Comparison Pipeline
# ============================================================



def compare_results(
    results_dir=RESULTS_DIR,
    comparison_id=DEFAULT_COMPARISON_ID,
):
    """Collect, aggregate and visualize final results."""

    metrics_dir, _ = check_comparison_output_paths(
        results_dir,
        comparison_id,
    )

    grouped_runs = collect_final_results(results_dir)

    aggregates = aggregate_final_results(grouped_runs)

    print_comparison_summary(
        grouped_runs,
        aggregates,
    )

    table_paths = save_comparison_tables(
        grouped_runs,
        aggregates,
        results_dir=results_dir,
        comparison_id=comparison_id,
    )

    figure_paths = generate_comparison_figures(
        aggregates,
        results_dir=results_dir,
        comparison_id=comparison_id,
    )

    training_figure_paths = generate_training_figures(
        grouped_runs,
        results_dir=results_dir,
        comparison_id=comparison_id,
        window=50,
    )

    all_figure_paths = (
        figure_paths + training_figure_paths
    )

    # Verify the expected number of generated artifacts.

    require(
        len(table_paths) == 4,
        "Incorrect number of comparison tables.",
    )

    require(
        len(figure_paths) == len(COMPARATIVE_METRICS),
        "Incorrect number of comparative figures.",
    )

    require(
        len(training_figure_paths) == 6,
        "Incorrect number of training figures.",
    )

    artifact_paths = (
        list(table_paths.values())
        + all_figure_paths
    )

    require(
        len(set(artifact_paths)) == len(artifact_paths),
        "Duplicate comparison artifact paths.",
    )

    for path in artifact_paths:

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Missing or empty comparison artifact: {path}",
        )

    # Mark the comparison as completed only after
    # all expected artifacts have been generated.

    completion_path = (
        metrics_dir / "completion.json"
    )

    completion = {
        "comparison_id": comparison_id,
        "mode": "final",
        "status": "completed",
        "algorithms_compared": len(aggregates),
        "total_runs": sum(
            len(runs)
            for runs in grouped_runs.values()
        ),
        "total_evaluation_episodes": sum(
            run["evaluation_record_count"]
            for runs in grouped_runs.values()
            for run in runs
        ),
        "tables_generated": len(table_paths),
        "comparative_figures": len(figure_paths),
        "training_figures": len(training_figure_paths),
        "total_figures": len(all_figure_paths),
        "total_artifacts": len(artifact_paths),
    }

    save_json(
        completion,
        completion_path,
    )

    print("\nComparison Generation Summary")
    print("=" * 65)

    print(f"Comparison ID: {comparison_id}")
    print(f"Tables generated: {len(table_paths)}")
    print(f"Comparative figures: {len(figure_paths)}")

    print(
        f"Learning and convergence figures: "
        f"{len(training_figure_paths)}"
    )

    print(f"Total figures: {len(all_figure_paths)}")
    print(f"Completion marker: {completion_path}")
    print("Comparison status: completed")

    return {
        "comparison_id": comparison_id,
        "grouped_runs": grouped_runs,
        "aggregate_summaries": aggregates,
        "table_paths": table_paths,
        "figure_paths": all_figure_paths,
        "completion_path": completion_path,
    }


# ============================================================
# Command-Line Interface
# ============================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare verified final results "
            "across all three algorithms."
        )
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Root directory containing experiment results.",
    )

    parser.add_argument(
        "--comparison-id",
        default=DEFAULT_COMPARISON_ID,
        help="Unique identifier for comparison outputs.",
    )

    args = parser.parse_args()

    try:

        compare_results(
            results_dir=args.results_dir,
            comparison_id=args.comparison_id,
        )

    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as error:

        parser.exit(
            1,
            f"Comparison failed: {error}\n",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
