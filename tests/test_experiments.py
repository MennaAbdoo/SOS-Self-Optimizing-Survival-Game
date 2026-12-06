
"""Tests for multi-seed experiment automation."""

import csv
import json
from unittest.mock import patch

import pytest

from config import (
    EXPERIMENT_SEEDS,
    TRAIN_EPISODES,
    EVALUATION_EPISODES,
)

from training.train import resolve_hyperparameters

from experiments.run_experiments import (
    DEFAULT_ALGORITHMS,
    generate_experiment_id,
    validate_experiment_inputs,
    flatten_aggregate,
    run_experiments,
)


@pytest.fixture
def valid_inputs():

    return {
        "algorithms": DEFAULT_ALGORITHMS,
        "seeds": (42, 43),
        "mode": "validation",
        "training_episodes": 10,
        "evaluation_episodes": 5,
    }


@pytest.fixture
def frozen_parameters():

    return {
        algorithm: resolve_hyperparameters(algorithm)
        for algorithm in DEFAULT_ALGORITHMS
    }


def test_unique_experiment_ids():

    identifiers = {
        generate_experiment_id()
        for _ in range(100)
    }

    assert len(identifiers) == 100


def test_valid_experiment_inputs(valid_inputs):

    validate_experiment_inputs(**valid_inputs)


@pytest.mark.parametrize(
    "field, value",
    [
        ("algorithms", ()),
        ("algorithms", ("unknown",)),
        ("algorithms", ("q_learning", "q_learning")),
        ("seeds", ()),
        ("seeds", (42, 42)),
        ("seeds", (-1,)),
        ("seeds", (True,)),
        ("seeds", (1.5,)),
        ("mode", "invalid"),
        ("training_episodes", 0),
        ("training_episodes", -1),
        ("training_episodes", True),
        ("training_episodes", 1.5),
        ("evaluation_episodes", 0),
        ("evaluation_episodes", -1),
        ("evaluation_episodes", True),
        ("evaluation_episodes", 1.5),
    ],
)
def test_invalid_experiment_inputs(
    valid_inputs,
    field,
    value,
):

    valid_inputs[field] = value

    with pytest.raises(ValueError):
        validate_experiment_inputs(**valid_inputs)


def test_valid_final_protocol():

    validate_experiment_inputs(
        algorithms=DEFAULT_ALGORITHMS,
        seeds=EXPERIMENT_SEEDS,
        mode="final",
        training_episodes=TRAIN_EPISODES,
        evaluation_episodes=EVALUATION_EPISODES,
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("seeds", (42, 43)),
        ("training_episodes", 10),
        ("evaluation_episodes", 5),
    ],
)
def test_final_protocol_rejects_wrong_budget(
    field,
    value,
):

    inputs = {
        "algorithms": DEFAULT_ALGORITHMS,
        "seeds": EXPERIMENT_SEEDS,
        "mode": "final",
        "training_episodes": TRAIN_EPISODES,
        "evaluation_episodes": EVALUATION_EPISODES,
    }

    inputs[field] = value

    with pytest.raises(ValueError):
        validate_experiment_inputs(**inputs)


def test_final_requires_explicit_hyperparameters(
    results_dir,
):

    with pytest.raises(ValueError):

        run_experiments(
            mode="final",
            results_dir=results_dir,
            verbose=False,
        )


def test_final_rejects_incomplete_hyperparameters(
    results_dir,
    frozen_parameters,
):

    del frozen_parameters["q_learning"]["learning_rate"]

    with pytest.raises(ValueError):

        run_experiments(
            mode="final",
            hyperparameters=frozen_parameters,
            results_dir=results_dir,
            verbose=False,
        )


def test_unknown_hyperparameter_group(results_dir):

    with pytest.raises(ValueError):

        run_experiments(
            algorithms=("q_learning",),
            seeds=(42,),
            training_episodes=10,
            evaluation_episodes=5,
            hyperparameters={
                "unknown": {},
            },
            results_dir=results_dir,
            verbose=False,
        )


@pytest.mark.parametrize(
    "experiment_id",
    ["", "../invalid", "a/b", "a b"],
)
def test_invalid_experiment_id(
    results_dir,
    experiment_id,
):

    with pytest.raises(ValueError):

        run_experiments(
            seeds=(42,),
            training_episodes=10,
            evaluation_episodes=5,
            experiment_id=experiment_id,
            results_dir=results_dir,
            verbose=False,
        )


def test_flatten_aggregate():

    summary = {
        "algorithm": "q_learning",
        "mode": "validation",
        "configuration_id": "configuration",
        "run_count": 2,
        "metrics": {
            "mean_episode_reward": {
                "mean": 100.0,
                "sample_std": 5.0,
                "n_runs": 2,
            },
        },
    }

    row = flatten_aggregate(summary)

    assert row["algorithm"] == "q_learning"
    assert row["run_count"] == 2
    assert row["mean_episode_reward_mean"] == 100.0
    assert row["mean_episode_reward_sample_std"] == 5.0
    assert row["mean_episode_reward_n_runs"] == 2


@pytest.fixture
def mock_experiment_pipeline(results_dir):
    """Replace training and evaluation with predictable results."""

    def fake_train(
        algorithm,
        seed,
        episodes,
        hyperparameters,
        mode,
        run_id,
        results_dir,
    ):

        directory = (
            results_dir / "mock_artifacts" / run_id
        )

        directory.mkdir(parents=True)

        paths = {
            "model_path": directory / "model.npz",
            "training_log_path": directory / "training.csv",
            "config_path": directory / "config.json",
        }

        for path in paths.values():
            path.touch()

        return {
            "algorithm": algorithm,
            "seed": seed,
            "mode": mode,
            "run_id": run_id,
            **paths,
        }

    def fake_evaluate(
        training,
        episodes,
        results_dir,
    ):

        algorithm = training["algorithm"]
        seed = training["seed"]
        mode = training["mode"]
        run_id = training["run_id"]

        directory = (
            results_dir / "mock_artifacts" / run_id
        )

        evaluation_path = directory / "evaluation.csv"
        metrics_path = directory / "metrics.csv"

        evaluation_path.touch()
        metrics_path.touch()

        configuration_id = f"{algorithm}_configuration"

        reward = 100.0 if seed == 42 else 120.0

        metrics = {
            "algorithm": algorithm,
            "run_id": run_id,
            "seed": seed,
            "mode": mode,
            "configuration_id": configuration_id,
            "episode_count": episodes,
            "total_reward": reward * episodes,
            "mean_episode_reward": reward,
            "episode_reward_sample_std": 0.0,
            "successful_episodes": episodes,
            "success_rate_percent": 100.0,
            "mean_episode_steps": 12.0,
            "mean_successful_episode_steps": 12.0,
            "mean_batteries_collected": 2.0,
            "mean_hazard_encounters": 0.0,
            "terminated_episodes": episodes,
            "terminated_rate_percent": 100.0,
            "truncated_episodes": 0,
            "truncated_rate_percent": 0.0,
            "total_training_time_seconds": 1.0,
        }

        return {
            "metrics": metrics,
            "configuration_id": configuration_id,
            "evaluation_log_path": evaluation_path,
            "metrics_path": metrics_path,
        }

    with (
        patch(
            "experiments.run_experiments.train_agent",
            side_effect=fake_train,
        ) as training,
        patch(
            "experiments.run_experiments.evaluate_training_result",
            side_effect=fake_evaluate,
        ) as evaluation,
    ):

        yield training, evaluation


def test_mock_multi_seed_experiment(
    results_dir,
    mock_experiment_pipeline,
):

    training, evaluation = mock_experiment_pipeline

    result = run_experiments(
        seeds=(42, 43),
        training_episodes=10,
        evaluation_episodes=5,
        experiment_id="mock_experiment",
        results_dir=results_dir,
        verbose=False,
    )

    assert result["completed_runs"] == 6
    assert training.call_count == 6
    assert evaluation.call_count == 6

    assert len(result["run_summaries"]) == 6
    assert len(result["aggregate_summaries"]) == 3
    assert len(result["run_artifacts"]) == 6

    run_ids = {
        artifact["run_id"]
        for artifact in result["run_artifacts"]
    }

    assert len(run_ids) == 6

    for algorithm in DEFAULT_ALGORITHMS:

        seeds = {
            row["seed"]
            for row in result["run_summaries"]
            if row["algorithm"] == algorithm
        }

        assert seeds == {42, 43}

    for summary in result["aggregate_summaries"]:

        assert summary["run_count"] == 2

        reward = summary["metrics"]["mean_episode_reward"]

        assert reward["mean"] == pytest.approx(110.0)
        assert reward["sample_std"] == pytest.approx(
            14.1421356237
        )
        assert reward["n_runs"] == 2


def test_experiment_artifacts(
    results_dir,
    mock_experiment_pipeline,
):

    result = run_experiments(
        seeds=(42, 43),
        training_episodes=10,
        evaluation_episodes=5,
        results_dir=results_dir,
        verbose=False,
    )

    for key in (
        "manifest_path",
        "run_summaries_path",
        "comparative_path",
        "aggregate_path",
        "artifacts_path",
        "completion_path",
    ):

        assert result[key].is_file()

    with result["manifest_path"].open(
        encoding="utf-8",
    ) as file:

        manifest = json.load(file)

    assert manifest["mode"] == "validation"
    assert manifest["expected_runs"] == 6
    assert manifest["seeds"] == [42, 43]
    assert manifest["training_episodes"] == 10
    assert manifest["evaluation_episodes"] == 5

    with result["comparative_path"].open(
        newline="",
        encoding="utf-8",
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 3

    with result["completion_path"].open(
        encoding="utf-8",
    ) as file:

        completion = json.load(file)

    assert completion["status"] == "completed"
    assert completion["completed_runs"] == 6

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


def test_experiment_overwrite_protection(
    results_dir,
    mock_experiment_pipeline,
):

    training, _ = mock_experiment_pipeline

    arguments = {
        "seeds": (42,),
        "training_episodes": 10,
        "evaluation_episodes": 5,
        "experiment_id": "existing_experiment",
        "results_dir": results_dir,
        "verbose": False,
    }

    result = run_experiments(**arguments)

    original_manifest = (
        result["manifest_path"].read_bytes()
    )

    with pytest.raises(FileExistsError):

        run_experiments(**arguments)

    assert (
        result["manifest_path"].read_bytes()
        == original_manifest
    )

    assert training.call_count == 3


def test_incomplete_experiment_has_no_completion_marker(
    results_dir,
):

    with patch(
        "experiments.run_experiments.train_agent",
        side_effect=RuntimeError("Training failed."),
    ):

        with pytest.raises(
            RuntimeError,
            match="Training failed",
        ):

            run_experiments(
                seeds=(42,),
                training_episodes=10,
                evaluation_episodes=5,
                experiment_id="failed_experiment",
                results_dir=results_dir,
                verbose=False,
            )

    directory = (
        results_dir
        / "metrics"
        / "validation"
        / "failed_experiment"
    )

    assert (
        directory / "experiment_config.json"
    ).is_file()

    assert not (
        directory / "completion.json"
    ).exists()


def test_final_experiment_with_mock_pipeline(
    results_dir,
    mock_experiment_pipeline,
    frozen_parameters,
):

    training, evaluation = mock_experiment_pipeline

    result = run_experiments(
        mode="final",
        hyperparameters=frozen_parameters,
        experiment_id="mock_final",
        results_dir=results_dir,
        verbose=False,
    )

    expected_runs = (
        len(DEFAULT_ALGORITHMS)
        * len(EXPERIMENT_SEEDS)
    )

    assert result["completed_runs"] == expected_runs
    assert training.call_count == expected_runs
    assert evaluation.call_count == expected_runs

    for call in training.call_args_list:

        assert call.kwargs["mode"] == "final"

        assert (
            call.kwargs["episodes"]
            == TRAIN_EPISODES
        )

    for call in evaluation.call_args_list:

        assert (
            call.kwargs["episodes"]
            == EVALUATION_EPISODES
        )

    assert result["experiment_dir"] == (
        results_dir
        / "metrics"
        / "final"
        / "mock_final"
    )

    for summary in result["aggregate_summaries"]:

        assert summary["run_count"] == len(
            EXPERIMENT_SEEDS
        )
