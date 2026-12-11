
"""Command-line entry point for the S.O.S. survival game."""

import argparse
import json
import time
from pathlib import Path

from config import (
    ALGORITHM_NAMES,
    DEFAULT_RENDER_FPS,
    EXPERIMENT_SEEDS,
    MAX_STEPS,
    RESULTS_DIR,
    SEED,
    TRAIN_EPISODES,
)

from training.train import create_agent, train_agent
from evaluation.evaluate import (
    evaluate_saved_model,
    get_configuration_id,
    verify_model_integrity,
)
from experiments.run_experiments import run_experiments
from environment.gridworld import GridWorldEnv


ALGORITHMS = tuple(ALGORITHM_NAMES)


def positive_integer(value):
    """Parse a positive integer CLI argument."""

    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected an integer."
        ) from error

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Expected a positive integer."
        )

    return number


def nonnegative_integer(value):
    """Parse a nonnegative integer CLI argument."""

    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected an integer."
        ) from error

    if number < 0:
        raise argparse.ArgumentTypeError(
            "Expected a nonnegative integer."
        )

    return number


def read_json(path):
    """Read a JSON configuration or experiment artifact."""

    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_hyperparameters(path):
    """Load optional hyperparameters from a JSON file."""

    if path is None:
        return None

    parameters = read_json(path)

    if not isinstance(parameters, dict):
        raise ValueError(
            "Hyperparameters must be a JSON object."
        )

    return parameters


def validate_model_configuration(configuration, algorithm, seed):
    """Check saved model metadata against requested settings."""

    if configuration["algorithm"] != algorithm:
        raise ValueError("Configuration algorithm does not match.")

    if configuration["seed"] != seed:
        raise ValueError("Configuration seed does not match.")


def run_demo(
    agent,
    algorithm,
    seed=SEED,
    episodes=1,
    render_fps=DEFAULT_RENDER_FPS,
    hold_seconds=2.0,
):
    """Replay a trained deterministic policy using Pygame."""

    if episodes <= 0 or render_fps <= 0:
        raise ValueError(
            "Episodes and render FPS must be positive."
        )

    if hold_seconds < 0:
        raise ValueError("Hold duration cannot be negative.")

    env = GridWorldEnv(
        render_mode="human",
        algorithm_name=ALGORITHM_NAMES[algorithm],
        render_fps=render_fps,
    )

    completed = []

    try:
        for episode in range(1, episodes + 1):

            state, _ = env.reset(
                seed=seed if episode == 1 else None
            )

            if not env.render():
                return completed

            terminated = False
            truncated = False
            total_reward = 0.0
            steps = 0

            while not (terminated or truncated):

                action = agent.select_action(
                    state,
                    deterministic=True,
                )

                (
                    state,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(action)

                total_reward += float(reward)
                steps += 1

                if terminated or truncated:
                    completed.append(
                        {
                            "episode": episode,
                            "total_reward": total_reward,
                            "steps": steps,
                            "success": bool(info["success"]),
                            "terminated": bool(terminated),
                            "truncated": bool(truncated),
                        }
                    )

                if not env.render():
                    return completed

                if steps >= MAX_STEPS and not (
                    terminated or truncated
                ):
                    raise RuntimeError(
                        "Environment exceeded the time limit."
                    )

            print(
                f"Episode {episode}: "
                f"reward={total_reward:.2f}, "
                f"steps={steps}, "
                f"success={info['success']}"
            )

            # Keep the final frame visible while processing events.
            deadline = time.monotonic() + hold_seconds

            while time.monotonic() < deadline:
                if not env.render():
                    return completed

    finally:
        env.close()

    return completed


def handle_train(args):
    """Execute the training command."""

    result = train_agent(
        algorithm=args.algorithm,
        seed=args.seed,
        episodes=args.episodes,
        hyperparameters=load_hyperparameters(
            args.hyperparameters
        ),
        mode=args.mode,
        run_id=args.run_id,
        results_dir=args.results_dir,
    )

    print("Training completed.")
    print("Run ID:", result["run_id"])
    print("Training time:", result["training_time_seconds"])
    print("Model:", result["model_path"])
    print("Training log:", result["training_log_path"])
    print("Configuration:", result["config_path"])


def handle_evaluate(args):
    """Execute the saved-model evaluation command."""

    configuration = read_json(args.config)

    validate_model_configuration(
        configuration,
        args.algorithm,
        args.seed,
    )

    if args.mode != configuration["mode"]:
        raise ValueError(
            "Evaluation mode must match the model configuration."
        )

    result = evaluate_saved_model(
        model_path=args.model,
        algorithm=args.algorithm,
        seed=args.seed,
        hyperparameters=configuration["hyperparameters"],
        episodes=args.episodes,
        mode=args.mode,
        run_id=args.run_id or configuration["run_id"],
        results_dir=args.results_dir,
        configuration_id=get_configuration_id(
            configuration
        ),
        training_time_seconds=configuration[
            "training_time_seconds"
        ],
        model_sha256=configuration.get("model_sha256"),
    )

    print("Evaluation completed.")
    print("Run ID:", result["run_id"])
    print(
        json.dumps(
            result["metrics"],
            indent=4,
            allow_nan=False,
        )
    )
    print("Evaluation log:", result["evaluation_log_path"])
    print("Metrics:", result["metrics_path"])


def handle_experiment(args):
    """Execute the multi-seed experiment command."""

    result = run_experiments(
        algorithms=args.algorithms,
        seeds=args.seeds,
        training_episodes=args.training_episodes,
        evaluation_episodes=args.evaluation_episodes,
        hyperparameters=load_hyperparameters(
            args.hyperparameters
        ),
        mode=args.mode,
        experiment_id=args.experiment_id,
        results_dir=args.results_dir,
    )

    if args.plots:
        from evaluation.plots import generate_experiment_plots

        paths = generate_experiment_plots(
            result,
            results_dir=args.results_dir,
            window=args.window,
        )

        print("Generated figures:", len(paths))


def handle_plot(args):
    """Generate plots from an existing completed experiment."""

    experiment_id = args.experiment_id

    if not experiment_id or not all(
        character.isascii()
        and (
            character.isalnum()
            or character in "_-"
        )
        for character in experiment_id
    ):
        raise ValueError("Invalid experiment_id.")

    directory = (
        args.results_dir
        / "metrics"
        / args.mode
        / experiment_id
    )

    manifest = read_json(
        directory / "experiment_config.json"
    )

    completion = read_json(
        directory / "completion.json"
    )

    if (
        manifest["experiment_id"] != experiment_id
        or manifest["mode"] != args.mode
        or completion["experiment_id"] != experiment_id
        or completion["status"] != "completed"
        or completion["completed_runs"]
        != manifest["expected_runs"]
    ):
        raise ValueError(
            "Experiment is incomplete or inconsistent."
        )

    result = {
        "experiment_id": experiment_id,
        "mode": args.mode,
        "aggregate_summaries": read_json(
            directory / "aggregate_metrics.json"
        ),
        "run_artifacts": read_json(
            directory / "run_artifacts.json"
        ),
    }

    from evaluation.plots import generate_experiment_plots

    paths = generate_experiment_plots(
        result,
        results_dir=args.results_dir,
        window=args.window,
    )

    for path in paths:
        print(path)

    print("Generated figures:", len(paths))


def handle_demo(args):
    """Load a saved model and replay its policy."""

    configuration = read_json(args.config)

    validate_model_configuration(
        configuration,
        args.algorithm,
        args.seed,
    )
    verify_model_integrity(
        args.model,
        configuration.get("model_sha256"),
        required=(configuration["mode"] == "final"),
    )

    agent = create_agent(
        algorithm=args.algorithm,
        seed=args.seed,
        hyperparameters=configuration["hyperparameters"],
    )

    agent.load(args.model)

    completed = run_demo(
        agent=agent,
        algorithm=args.algorithm,
        seed=args.seed,
        episodes=args.episodes,
        render_fps=args.fps,
    )

    print("Completed demo episodes:", len(completed))

def handle_live_demo(args):
    """Load a verified frozen model and run one live robustness episode."""

    configuration = read_json(args.config)

    validate_model_configuration(
        configuration,
        args.algorithm,
        args.seed,
    )
    verify_model_integrity(
        args.model,
        configuration.get("model_sha256"),
        required=(configuration["mode"] == "final"),
    )

    agent = create_agent(
        algorithm=args.algorithm,
        seed=args.seed,
        hyperparameters=configuration["hyperparameters"],
    )
    agent.load(args.model)

    from robustness.live_runner import run_live_episode

    return run_live_episode(
        agent=agent,
        algorithm=args.algorithm,
        seed=args.seed,
        condition=args.condition,
        render_fps=args.fps,
    )


def handle_play(args):
    """Launch the graphical algorithm selection menu."""

    from game_menu import launch_menu

    launch_menu(
        demo_handler=handle_live_demo,
        results_dir=args.results_dir,
        fps=args.fps,
    )

def add_algorithm_argument(parser):
    parser.add_argument(
        "--algorithm",
        required=True,
        choices=ALGORITHMS,
    )


def add_seed_argument(parser):
    parser.add_argument(
        "--seed",
        type=nonnegative_integer,
        default=SEED,
    )


def add_mode_argument(parser):
    parser.add_argument(
        "--mode",
        choices=("validation", "final"),
        default="validation",
    )


def add_results_argument(parser):
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
    )


def add_model_arguments(parser):
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )


def build_parser():
    """Construct the unified command-line interface."""

    parser = argparse.ArgumentParser(
        description="S.O.S. - Self-Optimizing Survival Game"
    )

    commands = parser.add_subparsers(
        dest="command"
    )

    # Training
    train = commands.add_parser(
        "train",
        help="Train and save an agent.",
    )

    add_algorithm_argument(train)
    add_seed_argument(train)
    add_mode_argument(train)
    add_results_argument(train)

    train.add_argument(
        "--episodes",
        type=positive_integer,
        default=TRAIN_EPISODES,
    )

    train.add_argument("--run-id")

    train.add_argument(
        "--hyperparameters",
        type=Path,
    )

    train.set_defaults(handler=handle_train)

    # Evaluation
    evaluate = commands.add_parser(
        "evaluate",
        help="Evaluate a saved agent.",
    )

    add_algorithm_argument(evaluate)
    add_seed_argument(evaluate)
    add_mode_argument(evaluate)
    add_results_argument(evaluate)
    add_model_arguments(evaluate)

    evaluate.add_argument(
        "--episodes",
        type=positive_integer,
    )

    evaluate.add_argument("--run-id")

    evaluate.set_defaults(handler=handle_evaluate)

    # Experiments
    experiment = commands.add_parser(
        "experiment",
        help="Run multi-seed experiments.",
    )

    add_mode_argument(experiment)
    add_results_argument(experiment)

    experiment.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        default=ALGORITHMS,
    )

    experiment.add_argument(
        "--seeds",
        nargs="+",
        type=nonnegative_integer,
        default=EXPERIMENT_SEEDS,
    )

    experiment.add_argument(
        "--training-episodes",
        type=positive_integer,
        default=TRAIN_EPISODES,
    )

    experiment.add_argument(
        "--evaluation-episodes",
        type=positive_integer,
    )

    experiment.add_argument("--experiment-id")

    experiment.add_argument(
        "--hyperparameters",
        type=Path,
    )

    experiment.add_argument(
        "--plots",
        action="store_true",
    )

    experiment.add_argument(
        "--window",
        type=positive_integer,
        default=50,
    )

    experiment.set_defaults(handler=handle_experiment)

    # Plotting
    plot = commands.add_parser(
        "plot",
        help="Plot an existing completed experiment.",
    )

    add_mode_argument(plot)
    add_results_argument(plot)

    plot.add_argument(
        "--experiment-id",
        required=True,
    )

    plot.add_argument(
        "--window",
        type=positive_integer,
        default=50,
    )

    plot.set_defaults(handler=handle_plot)

    # Pygame demonstration
    demo = commands.add_parser(
        "demo",
        help="Replay a saved policy using Pygame.",
    )

    add_algorithm_argument(demo)
    add_seed_argument(demo)
    add_model_arguments(demo)

    demo.add_argument(
        "--episodes",
        type=positive_integer,
        default=1,
    )

    demo.add_argument(
        "--fps",
        type=positive_integer,
        default=DEFAULT_RENDER_FPS,
    )

    demo.set_defaults(handler=handle_demo)

    # Graphical main menu
    play = commands.add_parser(
        "play",
        help="Launch the graphical game menu.",
    )

    add_results_argument(play)

    play.add_argument(
        "--fps",
        type=positive_integer,
        default=DEFAULT_RENDER_FPS,
    )

    play.set_defaults(handler=handle_play)

    return parser


def main(argv=None):
    """Parse and execute a command."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        args.handler(args)

    except KeyboardInterrupt:
        print("\nExecution interrupted.")
        return 130

    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(
            status=1,
            message=f"Error: {error}\n",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
