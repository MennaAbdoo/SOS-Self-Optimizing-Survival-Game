
"""Automate independent S.O.S. training and evaluation experiments."""

import csv
import json
from pathlib import Path
from uuid import uuid4

from config import (
    EXPERIMENT_SEEDS,
    TRAIN_EPISODES,
    VALIDATION_EPISODES,
    EVALUATION_EPISODES,
    RESULTS_DIR,
)

from training.train import (
    AGENT_CLASSES,
    resolve_hyperparameters,
    train_agent,
)

from evaluation.evaluate import evaluate_training_result
from evaluation.metrics import aggregate_runs


DEFAULT_ALGORITHMS = tuple(AGENT_CLASSES)


def generate_experiment_id():
    """Generate a unique identifier for an experiment batch."""

    return f"experiment_{uuid4().hex}"


def validate_experiment_inputs(
    algorithms,
    seeds,
    mode,
    training_episodes,
    evaluation_episodes,
):
    """Validate experiment settings before starting any runs."""

    if mode not in ("validation", "final"):
        raise ValueError("mode must be 'validation' or 'final'.")

    if not algorithms:
        raise ValueError("At least one algorithm is required.")

    if len(set(algorithms)) != len(algorithms):
        raise ValueError("Algorithms must not be duplicated.")

    for algorithm in algorithms:
        if algorithm not in AGENT_CLASSES:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    if not seeds:
        raise ValueError("At least one seed is required.")

    for seed in seeds:
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
        ):
            raise ValueError(
                "Seeds must be nonnegative integers."
            )

    if len(set(seeds)) != len(seeds):
        raise ValueError("Experiment seeds must be distinct.")

    for name, value in (
        ("training_episodes", training_episodes),
        ("evaluation_episodes", evaluation_episodes),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    if mode == "final":

        if tuple(seeds) != tuple(EXPERIMENT_SEEDS):
            raise ValueError(
                "Final experiments must use the predefined seeds."
            )

        if training_episodes != TRAIN_EPISODES:
            raise ValueError(
                "Final experiments must use the agreed "
                "training episode budget."
            )

        if evaluation_episodes != EVALUATION_EPISODES:
            raise ValueError(
                "Final experiments must use the agreed "
                "evaluation episode count."
            )


def save_json(data, path):
    """Write a JSON artifact without overwriting."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )


def save_csv(records, path):
    """Write tabular records without overwriting."""

    if not records:
        raise ValueError("Cannot save empty records.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)


def flatten_aggregate(summary):
    """Convert nested aggregate metrics into a CSV-friendly row."""

    row = {
        "algorithm": summary["algorithm"],
        "mode": summary["mode"],
        "configuration_id": summary["configuration_id"],
        "run_count": summary["run_count"],
    }

    for metric, statistics in summary["metrics"].items():
        row[f"{metric}_mean"] = statistics["mean"]
        row[f"{metric}_sample_std"] = statistics["sample_std"]
        row[f"{metric}_n_runs"] = statistics["n_runs"]

    return row


def run_experiments(
    algorithms=DEFAULT_ALGORITHMS,
    seeds=EXPERIMENT_SEEDS,
    training_episodes=TRAIN_EPISODES,
    evaluation_episodes=None,
    hyperparameters=None,
    mode="validation",
    experiment_id=None,
    results_dir=RESULTS_DIR,
    verbose=True,
):
    """Train, evaluate, and aggregate independent experiment runs."""

    algorithms = tuple(algorithms)
    seeds = tuple(seeds)

    if evaluation_episodes is None:
        evaluation_episodes = (
            VALIDATION_EPISODES
            if mode == "validation"
            else EVALUATION_EPISODES
        )

    validate_experiment_inputs(
        algorithms,
        seeds,
        mode,
        training_episodes,
        evaluation_episodes,
    )

    supplied_parameters = dict(hyperparameters or {})

    unknown = set(supplied_parameters) - set(algorithms)

    if unknown:
        raise ValueError(
            f"Unexpected hyperparameter groups: {sorted(unknown)}"
        )

    if mode == "final":
        for algorithm in algorithms:
            if (
                algorithm not in supplied_parameters
                or set(supplied_parameters[algorithm])
                != set(resolve_hyperparameters(algorithm))
            ):
                raise ValueError(
                    "Final experiments require explicit frozen "
                    f"hyperparameters for {algorithm}."
                )

    resolved_parameters = {
        algorithm: resolve_hyperparameters(
            algorithm,
            supplied_parameters.get(algorithm),
        )
        for algorithm in algorithms
    }

    if experiment_id is None:
        experiment_id = generate_experiment_id()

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

    root = Path(results_dir)

    experiment_dir = (
        root / "metrics" / mode / experiment_id
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest_path = experiment_dir / "experiment_config.json"

    manifest = {
        "experiment_id": experiment_id,
        "mode": mode,
        "algorithms": list(algorithms),
        "seeds": list(seeds),
        "training_episodes": training_episodes,
        "evaluation_episodes": evaluation_episodes,
        "hyperparameters": resolved_parameters,
        "expected_runs": len(algorithms) * len(seeds),
    }

    save_json(manifest, manifest_path)

    run_summaries = []
    aggregate_summaries = []
    run_artifacts = []

    total_runs = len(algorithms) * len(seeds)
    completed_runs = 0

    for algorithm in algorithms:

        algorithm_summaries = []

        for seed in seeds:

            run_id = (
                f"{experiment_id}_{algorithm}_seed{seed}"
            )

            if verbose:
                print(
                    f"[{completed_runs + 1}/{total_runs}] "
                    f"Training {algorithm}, seed={seed}"
                )

            training = train_agent(
                algorithm=algorithm,
                seed=seed,
                episodes=training_episodes,
                hyperparameters=resolved_parameters[algorithm],
                mode=mode,
                run_id=run_id,
                results_dir=root,
            )

            evaluation = evaluate_training_result(
                training,
                episodes=evaluation_episodes,
                results_dir=root,
            )

            summary = evaluation["metrics"]

            algorithm_summaries.append(summary)
            run_summaries.append(summary)

            run_artifacts.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "run_id": run_id,
                    "configuration_id": evaluation[
                        "configuration_id"
                    ],
                    "model_path": str(
                        training["model_path"].relative_to(root)
                    ),
                    "training_log_path": str(
                        training["training_log_path"].relative_to(root)
                    ),
                    "config_path": str(
                        training["config_path"].relative_to(root)
                    ),
                    "evaluation_log_path": str(
                        evaluation[
                            "evaluation_log_path"
                        ].relative_to(root)
                    ),
                    "metrics_path": str(
                        evaluation["metrics_path"].relative_to(root)
                    ),
                }
            )

            completed_runs += 1

            if verbose:
                print(
                    f"  Mean reward: "
                    f"{summary['mean_episode_reward']:.2f}"
                    f" | Success rate: "
                    f"{summary['success_rate_percent']:.2f}%"
                )

        aggregated = aggregate_runs(
            algorithm_summaries
        )

        aggregate_summaries.append(aggregated)

    comparative_rows = [
        flatten_aggregate(summary)
        for summary in aggregate_summaries
    ]

    run_summaries_path = (
        experiment_dir / "run_summaries.csv"
    )

    comparative_path = (
        experiment_dir / "comparative_metrics.csv"
    )

    aggregate_path = (
        experiment_dir / "aggregate_metrics.json"
    )

    artifacts_path = (
        experiment_dir / "run_artifacts.json"
    )

    save_csv(
        run_summaries,
        run_summaries_path,
    )

    save_csv(
        comparative_rows,
        comparative_path,
    )

    save_json(
        aggregate_summaries,
        aggregate_path,
    )

    save_json(
        run_artifacts,
        artifacts_path,
    )

    completion_path = (
        experiment_dir / "completion.json"
    )

    save_json(
        {
            "experiment_id": experiment_id,
            "status": "completed",
            "completed_runs": completed_runs,
            "expected_runs": total_runs,
        },
        completion_path,
    )

    if verbose:
        print(
            f"\nExperiment completed: "
            f"{completed_runs}/{total_runs} runs."
        )
        print(f"Results: {experiment_dir}")

    return {
        "experiment_id": experiment_id,
        "mode": mode,
        "experiment_dir": experiment_dir,
        "completed_runs": completed_runs,
        "run_summaries": run_summaries,
        "aggregate_summaries": aggregate_summaries,
        "run_artifacts": run_artifacts,
        "manifest_path": manifest_path,
        "run_summaries_path": run_summaries_path,
        "comparative_path": comparative_path,
        "aggregate_path": aggregate_path,
        "artifacts_path": artifacts_path,
        "completion_path": completion_path,
    }
