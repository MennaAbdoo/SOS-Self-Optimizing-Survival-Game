
"""End-to-end integration tests for the SOS system."""

import csv
import json
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from config import (
    PROJECT_ROOT,
    MAX_STEPS,
    NUM_STATES,
    NUM_ACTIONS,
)

from training.train import (
    create_agent,
    train_agent,
)

from evaluation.evaluate import (
    evaluate_training_result,
    evaluate_saved_model,
    get_configuration_id,
)

from evaluation.plots import (
    generate_experiment_plots,
    read_training_logs,
)

from experiments.run_experiments import run_experiments

from main import run_demo


ALGORITHMS = (
    "policy_iteration",
    "q_learning",
    "reinforce",
)


def snapshot_parameters(agent, algorithm):
    """Capture learned parameters before evaluation."""

    if algorithm == "policy_iteration":

        return {
            "policy": agent.policy.copy(),
            "values": agent.values.copy(),
            "q_values": agent.q_values.copy(),
        }

    if algorithm == "q_learning":

        return {
            "q_table": agent.q_table.copy(),
            "epsilon": np.array(agent.epsilon),
        }

    if algorithm == "reinforce":

        return {
            "theta": agent.theta.copy(),
        }

    raise ValueError("Unknown algorithm.")


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_real_training_and_evaluation(
    algorithm,
    results_dir,
):

    training = train_agent(
        algorithm=algorithm,
        seed=42,
        episodes=10,
        mode="validation",
        results_dir=results_dir,
    )

    agent = training["agent"]

    before = snapshot_parameters(
        agent,
        algorithm,
    )

    evaluation = evaluate_training_result(
        training,
        episodes=5,
        results_dir=results_dir,
    )

    after = snapshot_parameters(
        agent,
        algorithm,
    )

    for name in before:

        np.testing.assert_array_equal(
            before[name],
            after[name],
        )

    assert agent.n_states == NUM_STATES
    assert agent.n_actions == NUM_ACTIONS

    assert training["model_path"].is_file()
    assert training["training_log_path"].is_file()
    assert training["config_path"].is_file()

    assert evaluation["evaluation_log_path"].is_file()
    assert evaluation["metrics_path"].is_file()

    assert evaluation["run_id"] == training["run_id"]

    assert len(evaluation["evaluation_logs"]) == 5

    assert evaluation["metrics"][
        "total_training_time_seconds"
    ] == training["training_time_seconds"]

    for record in evaluation["evaluation_logs"]:

        assert 1 <= record["steps"] <= MAX_STEPS

        assert (
            record["terminated"]
            != record["truncated"]
        )

        assert (
            record["success"]
            == record["terminated"]
        )

        assert np.isfinite(record["total_reward"])

    if algorithm == "policy_iteration":

        assert all(
            record["progress_unit"] == "iteration"
            for record in training["training_logs"]
        )

    else:

        assert len(training["training_logs"]) == 10

        assert all(
            record["progress_unit"] == "episode"
            for record in training["training_logs"]
        )


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_real_model_save_and_reload(
    algorithm,
    results_dir,
):

    training = train_agent(
        algorithm=algorithm,
        seed=42,
        episodes=10,
        results_dir=results_dir,
    )

    original_agent = training["agent"]

    restored_agent = create_agent(
        algorithm=algorithm,
        seed=42,
        hyperparameters=training[
            "configuration"
        ]["hyperparameters"],
    )

    restored_agent.load(
        training["model_path"]
    )

    original = snapshot_parameters(
        original_agent,
        algorithm,
    )

    restored = snapshot_parameters(
        restored_agent,
        algorithm,
    )

    # Epsilon is not required for deterministic replay.
    for name in original:

        if name == "epsilon":
            continue

        np.testing.assert_array_equal(
            original[name],
            restored[name],
        )

    # Compare deterministic actions at the start state.
    assert (
        original_agent.select_action(
            0,
            deterministic=True,
        )
        ==
        restored_agent.select_action(
            0,
            deterministic=True,
        )
    )


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_saved_model_evaluation_matches_original(
    algorithm,
    results_dir,
):

    training = train_agent(
        algorithm=algorithm,
        seed=42,
        episodes=10,
        results_dir=results_dir,
    )

    original_evaluation = evaluate_training_result(
        training,
        episodes=5,
        results_dir=results_dir,
    )

    restored_evaluation = evaluate_saved_model(
        model_path=training["model_path"],
        algorithm=algorithm,
        seed=42,
        hyperparameters=training[
            "configuration"
        ]["hyperparameters"],
        episodes=5,
        mode="validation",
        run_id=f"{training['run_id']}_reloaded",
        results_dir=results_dir,
        configuration_id=get_configuration_id(
            training["configuration"]
        ),
        training_time_seconds=training[
            "training_time_seconds"
        ],
    )

    fields = (
        "total_reward",
        "steps",
        "success",
        "batteries_collected",
        "hazard_encounters",
        "terminated",
        "truncated",
    )

    for original, restored in zip(
        original_evaluation["evaluation_logs"],
        restored_evaluation["evaluation_logs"],
        strict=True,
    ):

        for field in fields:

            assert original[field] == restored[field]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_real_training_reproducibility(
    algorithm,
    results_dir,
):

    first = train_agent(
        algorithm=algorithm,
        seed=42,
        episodes=10,
        results_dir=results_dir,
    )

    second = train_agent(
        algorithm=algorithm,
        seed=42,
        episodes=10,
        results_dir=results_dir,
    )

    assert first["run_id"] != second["run_id"]

    first_parameters = snapshot_parameters(
        first["agent"],
        algorithm,
    )

    second_parameters = snapshot_parameters(
        second["agent"],
        algorithm,
    )

    for name in first_parameters:

        np.testing.assert_array_equal(
            first_parameters[name],
            second_parameters[name],
        )

    first_logs = first["training_logs"]
    second_logs = second["training_logs"]

    assert len(first_logs) == len(second_logs)

    ignored_fields = {
        "run_id",
        "training_time_seconds",
    }

    for first_record, second_record in zip(
        first_logs,
        second_logs,
        strict=True,
    ):

        first_data = {
            key: value
            for key, value in first_record.items()
            if key not in ignored_fields
        }

        second_data = {
            key: value
            for key, value in second_record.items()
            if key not in ignored_fields
        }

        assert first_data == second_data


def test_real_multi_seed_experiment_and_plots(
    results_dir,
):

    result = run_experiments(
        algorithms=ALGORITHMS,
        seeds=(42, 43),
        training_episodes=10,
        evaluation_episodes=5,
        mode="validation",
        experiment_id="real_integration",
        results_dir=results_dir,
        verbose=False,
    )

    assert result["completed_runs"] == 6

    assert len(result["run_summaries"]) == 6
    assert len(result["aggregate_summaries"]) == 3
    assert len(result["run_artifacts"]) == 6

    for summary in result["aggregate_summaries"]:

        assert summary["run_count"] == 2

        metric = summary["metrics"][
            "mean_episode_reward"
        ]

        assert metric["n_runs"] == 2
        assert metric["sample_std"] is not None

        assert np.isfinite(metric["mean"])

    for artifact in result["run_artifacts"]:

        for key in (
            "model_path",
            "training_log_path",
            "config_path",
            "evaluation_log_path",
            "metrics_path",
        ):

            assert (
                results_dir / artifact[key]
            ).is_file()

        records = read_training_logs(
            results_dir / artifact["training_log_path"]
        )

        assert records[0]["algorithm"] == (
            artifact["algorithm"]
        )

        assert records[0]["seed"] == artifact["seed"]

        assert records[0]["run_id"] == (
            artifact["run_id"]
        )

    paths = generate_experiment_plots(
        result,
        results_dir=results_dir,
        window=3,
    )

    assert len(paths) == 12

    for path in paths:

        assert path.is_file()

        with path.open("rb") as file:

            assert file.read(8) == b"\x89PNG\r\n\x1a\n"

    with result["completion_path"].open(
        encoding="utf-8",
    ) as file:

        completion = json.load(file)

    assert completion["status"] == "completed"
    assert completion["completed_runs"] == 6


def run_cli(*arguments):
    """Execute the real command-line application."""

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            *map(str, arguments),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        result.stdout + "\n" + result.stderr
    )

    return result


def test_cli_help():

    result = run_cli("--help")

    for command in (
        "train",
        "evaluate",
        "experiment",
        "plot",
        "demo",
    ):

        assert command in result.stdout


def test_real_cli_training_and_evaluation(
    results_dir,
):

    run_cli(
        "train",
        "--algorithm", "policy_iteration",
        "--seed", "42",
        "--run-id", "cli_integration",
        "--results-dir", results_dir,
    )

    model_path = (
        results_dir
        / "models"
        / "validation"
        / "cli_integration"
        / "policy_iteration_seed42.npz"
    )

    config_path = (
        results_dir
        / "metrics"
        / "validation"
        / "cli_integration"
        / "config.json"
    )

    assert model_path.is_file()
    assert config_path.is_file()

    run_cli(
        "evaluate",
        "--algorithm", "policy_iteration",
        "--seed", "42",
        "--model", model_path,
        "--config", config_path,
        "--episodes", "5",
        "--results-dir", results_dir,
    )

    evaluation_path = (
        results_dir
        / "evaluation_logs"
        / "validation"
        / "cli_integration"
        / "policy_iteration_seed42_evaluation.csv"
    )

    assert evaluation_path.is_file()

    with evaluation_path.open(
        newline="",
        encoding="utf-8",
    ) as file:

        records = list(csv.DictReader(file))

    assert len(records) == 5


def test_demo_stops_when_window_closes(
    mock_agent,
    mock_env,
):

    mock_env.render.return_value = False

    with patch(
        "main.GridWorldEnv",
        return_value=mock_env,
    ):

        completed = run_demo(
            mock_agent,
            "q_learning",
            episodes=1,
            hold_seconds=0,
        )

    assert completed == []

    mock_env.step.assert_not_called()
    mock_agent.select_action.assert_not_called()
    mock_agent.train.assert_not_called()

    mock_env.close.assert_called_once()


def test_demo_uses_deterministic_policy(
    mock_agent,
    mock_env,
):

    with patch(
        "main.GridWorldEnv",
        return_value=mock_env,
    ):

        completed = run_demo(
            mock_agent,
            "q_learning",
            episodes=1,
            hold_seconds=0,
        )

    assert len(completed) == 1
    assert completed[0]["success"] is True

    mock_agent.select_action.assert_called_once_with(
        0,
        deterministic=True,
    )

    mock_agent.train.assert_not_called()

    mock_env.close.assert_called_once()


def test_demo_closes_environment_on_failure(
    mock_agent,
    mock_env,
):

    mock_agent.select_action.side_effect = RuntimeError(
        "Demo failed."
    )

    with patch(
        "main.GridWorldEnv",
        return_value=mock_env,
    ):

        with pytest.raises(
            RuntimeError,
            match="Demo failed",
        ):

            run_demo(
                mock_agent,
                "q_learning",
                episodes=1,
                hold_seconds=0,
            )

    mock_env.close.assert_called_once()

@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_environment_seeded_once_per_training_run(
    algorithm,
    results_dir,
):
    """Ensure each training run seeds its environment once."""

    from training.train import GridWorldEnv

    seed_calls = []

    class TrackingEnvironment(GridWorldEnv):

        def reset(self, *, seed=None, options=None):

            if seed is not None:
                seed_calls.append(seed)

            return super().reset(
                seed=seed,
                options=options,
            )

    with patch(
        "training.train.GridWorldEnv",
        TrackingEnvironment,
    ):

        train_agent(
            algorithm=algorithm,
            seed=42,
            episodes=10,
            mode="validation",
            results_dir=results_dir,
        )

    assert seed_calls == [42], (
        f"{algorithm} must seed the environment "
        f"exactly once. Received: {seed_calls}"
    )

@pytest.mark.parametrize(
    "command",
    ["evaluate", "demo"],
)
def test_cli_rejects_mismatched_model(
    command,
    results_dir,
):

    result = train_agent(
        algorithm="policy_iteration",
        seed=42,
        mode="validation",
        results_dir=results_dir,
    )

    # Modify the saved model after its hash is recorded.
    with result["model_path"].open("ab") as file:
        file.write(b"modified model content")

    arguments = [
        sys.executable,
        str(PROJECT_ROOT / "main.py"),
        command,
        "--algorithm",
        "policy_iteration",
        "--seed",
        "42",
        "--model",
        str(result["model_path"]),
        "--config",
        str(result["config_path"]),
    ]

    if command == "evaluate":
        arguments.extend([
            "--mode",
            "validation",
            "--episodes",
            "5",
            "--results-dir",
            str(results_dir),
        ])

    process = subprocess.run(
        arguments,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert process.returncode != 0

    assert "Model SHA-256 mismatch" in process.stderr

    assert not (
        results_dir / "evaluation_logs"
    ).exists()
