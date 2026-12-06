
"""Tests for the unified training pipeline."""

import csv
import json
from unittest.mock import patch

import pytest

from config import NUM_STATES, NUM_ACTIONS, GAMMA
from training.train import (
    AGENT_CLASSES,
    TRAINING_LOG_FIELDS,
    create_agent,
    generate_run_id,
    get_result_paths,
    normalize_training_logs,
    resolve_hyperparameters,
    train_agent,
)


@pytest.mark.parametrize(
    "algorithm",
    tuple(AGENT_CLASSES),
)
def test_create_agent(algorithm):

    agent = create_agent(algorithm, seed=42)

    assert isinstance(agent, AGENT_CLASSES[algorithm])
    assert agent.n_states == NUM_STATES
    assert agent.n_actions == NUM_ACTIONS
    assert agent.gamma == GAMMA


def test_create_agent_returns_fresh_instances():

    first = create_agent("q_learning")
    second = create_agent("q_learning")

    assert first is not second


def test_unknown_algorithm():

    with pytest.raises(ValueError):
        create_agent("unknown")


@pytest.mark.parametrize("seed", [-1, True, 1.5])
def test_invalid_seed(seed):

    with pytest.raises(ValueError):
        create_agent("q_learning", seed=seed)


def test_hyperparameter_override():

    parameters = resolve_hyperparameters(
        "q_learning",
        {"learning_rate": 0.05},
    )

    assert parameters["learning_rate"] == 0.05
    assert "epsilon_decay" in parameters


def test_unknown_hyperparameter():

    with pytest.raises(ValueError):
        resolve_hyperparameters(
            "q_learning",
            {"unknown_parameter": 10},
        )


def test_unique_run_ids():

    identifiers = {
        generate_run_id()
        for _ in range(100)
    }

    assert len(identifiers) == 100


@pytest.mark.parametrize(
    "mode",
    ["validation", "final"],
)
def test_result_paths(results_dir, mode):

    paths = get_result_paths(
        "q_learning",
        42,
        mode,
        "test_run",
        results_dir,
    )

    assert paths["model"] == (
        results_dir
        / "models"
        / mode
        / "test_run"
        / "q_learning_seed42.npz"
    )

    assert paths["training_log"] == (
        results_dir
        / "training_logs"
        / mode
        / "test_run"
        / "q_learning_seed42_training.csv"
    )

    assert paths["config"] == (
        results_dir
        / "metrics"
        / mode
        / "test_run"
        / "config.json"
    )


@pytest.mark.parametrize(
    "run_id",
    ["", "../invalid", "a/b", "a b"],
)
def test_invalid_run_id(results_dir, run_id):

    with pytest.raises(ValueError):
        get_result_paths(
            "q_learning",
            42,
            "validation",
            run_id,
            results_dir,
        )


def test_invalid_mode(results_dir):

    with pytest.raises(ValueError):
        get_result_paths(
            "q_learning",
            42,
            "invalid",
            "test_run",
            results_dir,
        )


def test_normalize_training_logs(sample_training_records):

    records = normalize_training_logs(
        sample_training_records,
        "q_learning",
        42,
        "test_run",
    )

    assert len(records) == 5

    for record in records:
        assert set(record) == set(TRAINING_LOG_FIELDS)


def test_missing_optional_fields(sample_training_records):

    del sample_training_records[0]["policy_stable"]

    records = normalize_training_logs(
        sample_training_records,
        "q_learning",
        42,
        "test_run",
    )

    assert records[0]["policy_stable"] is None


def test_inconsistent_metadata(sample_training_records):

    sample_training_records[0]["seed"] = 99

    with pytest.raises(ValueError):
        normalize_training_logs(
            sample_training_records,
            "q_learning",
            42,
            "test_run",
        )


def test_invalid_progress_index(sample_training_records):

    sample_training_records[0]["progress_index"] = 5

    with pytest.raises(ValueError):
        normalize_training_logs(
            sample_training_records,
            "q_learning",
            42,
            "test_run",
        )


def test_empty_training_logs():

    with pytest.raises(ValueError):
        normalize_training_logs(
            [],
            "q_learning",
            42,
            "test_run",
        )


@pytest.mark.parametrize(
    "episodes",
    [0, -1, True, 1.5],
)
def test_invalid_training_budget(results_dir, episodes):

    with pytest.raises(ValueError):
        train_agent(
            "q_learning",
            episodes=episodes,
            results_dir=results_dir,
        )


def test_mock_training_pipeline(
    results_dir,
    mock_agent,
    mock_env,
):

    with (
        patch(
            "training.train.create_agent",
            return_value=mock_agent,
        ),
        patch(
            "training.train.GridWorldEnv",
            return_value=mock_env,
        ) as environment_class,
    ):

        result = train_agent(
            "q_learning",
            seed=42,
            episodes=3,
            run_id="mock_training",
            results_dir=results_dir,
        )

    environment_class.assert_called_once_with(
        render_mode=None
    )

    mock_agent.train.assert_called_once_with(
        mock_env,
        episodes=3,
        run_id="mock_training",
    )

    mock_env.close.assert_called_once()

    assert result["agent"] is mock_agent
    assert len(result["training_logs"]) == 3
    assert result["training_time_seconds"] >= 0

    assert result["model_path"].is_file()
    assert result["training_log_path"].is_file()
    assert result["config_path"].is_file()

    with result["training_log_path"].open(
        newline="",
        encoding="utf-8",
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 3
    assert set(rows[0]) == set(TRAINING_LOG_FIELDS)

    with result["config_path"].open(
        encoding="utf-8",
    ) as file:

        configuration = json.load(file)

    assert configuration["algorithm"] == "q_learning"
    assert configuration["seed"] == 42
    assert configuration["run_id"] == "mock_training"
    assert configuration["training_episodes"] == 3
    assert configuration["render_mode"] is None
    assert "source_version" in configuration
    assert "source_dirty" in configuration

    assert (
        configuration["source_dirty"] is None
        or isinstance(configuration["source_dirty"], bool)
    )

    assert "software_environment" in configuration


def test_environment_closed_on_training_failure(
    results_dir,
    mock_agent,
    mock_env,
):

    mock_agent.train.side_effect = RuntimeError(
        "Training failed."
    )

    with (
        patch(
            "training.train.create_agent",
            return_value=mock_agent,
        ),
        patch(
            "training.train.GridWorldEnv",
            return_value=mock_env,
        ),
    ):

        with pytest.raises(
            RuntimeError,
            match="Training failed",
        ):

            train_agent(
                "q_learning",
                episodes=3,
                results_dir=results_dir,
            )

    mock_env.close.assert_called_once()


def test_training_overwrite_protection(
    results_dir,
    mock_agent,
    mock_env,
):

    with (
        patch(
            "training.train.create_agent",
            return_value=mock_agent,
        ),
        patch(
            "training.train.GridWorldEnv",
            return_value=mock_env,
        ),
    ):

        result = train_agent(
            "q_learning",
            episodes=3,
            run_id="existing_run",
            results_dir=results_dir,
        )

        original_model = result["model_path"].read_bytes()

        with pytest.raises(FileExistsError):

            train_agent(
                "q_learning",
                episodes=3,
                run_id="existing_run",
                results_dir=results_dir,
            )

        assert (
            result["model_path"].read_bytes()
            == original_model
        )

        assert mock_agent.train.call_count == 1

@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": 99},
        {"episodes": 10},
        {"hyperparameters": None},
        {"hyperparameters": {"learning_rate": 0.05}},
    ],
    ids=[
        "invalid-final-seed",
        "invalid-final-budget",
        "missing-frozen-parameters",
        "incomplete-frozen-parameters",
    ],
)
def test_final_training_rejects_invalid_settings(
    overrides,
    results_dir,
):
    from config import TRAIN_EPISODES
    from training.train import resolve_hyperparameters

    settings = {
        "algorithm": "q_learning",
        "seed": 42,
        "episodes": TRAIN_EPISODES,
        "hyperparameters": resolve_hyperparameters(
            "q_learning"
        ),
        "mode": "final",
        "results_dir": results_dir,
    }

    settings.update(overrides)

    with pytest.raises(ValueError, match="Final training"):
        train_agent(**settings)

    assert not results_dir.exists()


@pytest.mark.parametrize(
    "git_status, expected",
    [
        ("", False),
        (" M training/train.py\n", True),
        ("?? new_file.py\n", True),
    ],
    ids=[
        "clean-working-tree",
        "modified-tracked-file",
        "untracked-file",
    ],
)
def test_source_dirty_status(git_status, expected):
    from training.train import get_source_dirty

    with patch(
        "training.train.subprocess.check_output",
        return_value=git_status,
    ):
        assert get_source_dirty() is expected


def test_source_dirty_git_unavailable():
    from training.train import get_source_dirty

    with patch(
        "training.train.subprocess.check_output",
        side_effect=OSError("Git unavailable"),
    ):
        assert get_source_dirty() is None
