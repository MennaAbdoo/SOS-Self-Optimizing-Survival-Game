
"""Tests for the unified evaluation pipeline."""

import csv
from unittest.mock import patch

import pytest

from config import (
    MAX_STEPS,
    VALIDATION_EPISODES,
    EVALUATION_EPISODES,
)

from evaluation.evaluate import (
    EVALUATION_LOG_FIELDS,
    evaluate_agent,
    evaluate_saved_model,
    evaluate_training_result,
    get_configuration_id,
    get_evaluation_paths,
)


@pytest.fixture
def sample_configuration():

    return {
        "algorithm": "q_learning",
        "run_id": "test_run",
        "seed": 42,
        "mode": "validation",
        "n_states": 392,
        "n_actions": 4,
        "gamma": 0.9,
        "max_steps": 100,
        "training_episodes": 5000,
        "hyperparameters": {
            "learning_rate": 0.1,
        },
    }


def test_configuration_id_is_reproducible(
    sample_configuration,
):

    first = get_configuration_id(
        sample_configuration
    )

    second = get_configuration_id(
        sample_configuration
    )

    assert first == second
    assert len(first) == 64


def test_configuration_id_independent_of_seed(
    sample_configuration,
):

    first = get_configuration_id(
        sample_configuration
    )

    sample_configuration["seed"] = 43
    sample_configuration["run_id"] = "another_run"

    second = get_configuration_id(
        sample_configuration
    )

    assert first == second


def test_configuration_id_changes_with_hyperparameters(
    sample_configuration,
):

    first = get_configuration_id(
        sample_configuration
    )

    sample_configuration["hyperparameters"][
        "learning_rate"
    ] = 0.05

    second = get_configuration_id(
        sample_configuration
    )

    assert first != second


@pytest.mark.parametrize(
    "mode",
    ["validation", "final"],
)
def test_evaluation_paths(results_dir, mode):

    paths = get_evaluation_paths(
        "q_learning",
        42,
        mode,
        "test_run",
        results_dir,
    )

    assert paths["evaluation_log"] == (
        results_dir
        / "evaluation_logs"
        / mode
        / "test_run"
        / "q_learning_seed42_evaluation.csv"
    )

    assert paths["metrics"] == (
        results_dir
        / "metrics"
        / mode
        / "test_run"
        / "q_learning_metrics.csv"
    )


@pytest.mark.parametrize(
    "episodes",
    [0, -1, True, 1.5],
)
def test_invalid_evaluation_budget(
    mock_agent,
    results_dir,
    episodes,
):

    with pytest.raises(ValueError):

        evaluate_agent(
            mock_agent,
            "q_learning",
            episodes=episodes,
            results_dir=results_dir,
        )


@pytest.mark.parametrize(
    "seed",
    [-1, True, 1.5],
)
def test_invalid_evaluation_seed(
    mock_agent,
    results_dir,
    seed,
):

    with pytest.raises(ValueError):

        evaluate_agent(
            mock_agent,
            "q_learning",
            seed=seed,
            episodes=3,
            results_dir=results_dir,
        )


def test_invalid_evaluation_mode(
    mock_agent,
    results_dir,
):

    with pytest.raises(ValueError):

        evaluate_agent(
            mock_agent,
            "q_learning",
            mode="invalid",
            results_dir=results_dir,
        )


def test_mock_evaluation_pipeline(
    mock_agent,
    mock_env,
    results_dir,
):

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ) as environment_class:

        result = evaluate_agent(
            mock_agent,
            "q_learning",
            seed=42,
            episodes=3,
            run_id="mock_evaluation",
            results_dir=results_dir,
            configuration_id="test_configuration",
        )

    environment_class.assert_called_once_with(
        render_mode=None
    )

    assert len(result["evaluation_logs"]) == 3

    assert mock_env.reset.call_count == 3
    assert mock_env.step.call_count == 3

    mock_env.close.assert_called_once()

    mock_agent.train.assert_not_called()
    mock_agent.save.assert_not_called()

    for call in mock_agent.select_action.call_args_list:

        assert call.kwargs["deterministic"] is True

    metrics = result["metrics"]

    assert metrics["mean_episode_reward"] == 100
    assert metrics["success_rate_percent"] == 100
    assert metrics["mean_episode_steps"] == 1
    assert metrics["successful_episodes"] == 3
    assert metrics["terminated_episodes"] == 3
    assert metrics["truncated_episodes"] == 0

    assert result["evaluation_log_path"].is_file()
    assert result["metrics_path"].is_file()

    with result["evaluation_log_path"].open(
        newline="",
        encoding="utf-8",
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 3
    assert set(rows[0]) == set(EVALUATION_LOG_FIELDS)

    assert [
        int(row["episode"])
        for row in rows
    ] == [1, 2, 3]


@pytest.mark.parametrize(
    "mode, expected_episodes",
    [
        ("validation", VALIDATION_EPISODES),
        ("final", EVALUATION_EPISODES),
    ],
)
def test_default_evaluation_budget(
    mock_agent,
    mock_env,
    results_dir,
    mode,
    expected_episodes,
):

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ):

        result = evaluate_agent(
            mock_agent,
            "q_learning",
            mode=mode,
            results_dir=results_dir,
        )

    assert (
        len(result["evaluation_logs"])
        == expected_episodes
    )

    assert (
        mock_env.reset.call_count
        == expected_episodes
    )


def test_evaluation_reset_seed(
    mock_agent,
    mock_env,
    results_dir,
):

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ):

        evaluate_agent(
            mock_agent,
            "q_learning",
            seed=42,
            episodes=3,
            results_dir=results_dir,
        )

    reset_calls = mock_env.reset.call_args_list

    assert reset_calls[0].kwargs["seed"] == 42
    assert reset_calls[1].kwargs["seed"] is None
    assert reset_calls[2].kwargs["seed"] is None


def test_truncated_episode(
    mock_agent,
    mock_env,
    results_dir,
):

    mock_env.step.side_effect = [
        (
            0,
            -1.0,
            False,
            step == MAX_STEPS,
            {
                "success": False,
                "batteries_collected": 0,
                "hazard_encounters": 0,
            },
        )
        for step in range(1, MAX_STEPS + 1)
    ]

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ):

        result = evaluate_agent(
            mock_agent,
            "q_learning",
            episodes=1,
            results_dir=results_dir,
        )

    record = result["evaluation_logs"][0]

    assert record["terminated"] is False
    assert record["truncated"] is True
    assert record["success"] is False
    assert record["steps"] == MAX_STEPS
    assert record["total_reward"] == -MAX_STEPS

    assert (
        result["metrics"]["success_rate_percent"]
        == 0
    )


def test_environment_closed_on_evaluation_failure(
    mock_agent,
    mock_env,
    results_dir,
):

    mock_agent.select_action.side_effect = RuntimeError(
        "Evaluation failed."
    )

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ):

        with pytest.raises(
            RuntimeError,
            match="Evaluation failed",
        ):

            evaluate_agent(
                mock_agent,
                "q_learning",
                episodes=3,
                results_dir=results_dir,
            )

    mock_env.close.assert_called_once()


def test_evaluation_overwrite_protection(
    mock_agent,
    mock_env,
    results_dir,
):

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ):

        result = evaluate_agent(
            mock_agent,
            "q_learning",
            episodes=3,
            run_id="existing_evaluation",
            results_dir=results_dir,
        )

        original_log = (
            result["evaluation_log_path"].read_bytes()
        )

        original_metrics = (
            result["metrics_path"].read_bytes()
        )

        with pytest.raises(FileExistsError):

            evaluate_agent(
                mock_agent,
                "q_learning",
                episodes=3,
                run_id="existing_evaluation",
                results_dir=results_dir,
            )

    assert (
        result["evaluation_log_path"].read_bytes()
        == original_log
    )

    assert (
        result["metrics_path"].read_bytes()
        == original_metrics
    )

    assert mock_env.step.call_count == 3


def test_external_training_time(
    mock_agent,
    mock_env,
    results_dir,
):

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ):

        result = evaluate_agent(
            mock_agent,
            "q_learning",
            episodes=3,
            training_time_seconds=2.5,
            results_dir=results_dir,
        )

    assert (
        result["metrics"]["total_training_time_seconds"]
        == 2.5
    )


def test_evaluate_training_result(
    mock_agent,
    mock_env,
    results_dir,
    sample_configuration,
    sample_training_records,
):

    training_result = {
        "agent": mock_agent,
        "algorithm": "q_learning",
        "seed": 42,
        "run_id": "test_run",
        "mode": "validation",
        "training_logs": sample_training_records,
        "training_time_seconds": 1.25,
        "configuration": sample_configuration,
    }

    with patch(
        "evaluation.evaluate.GridWorldEnv",
        return_value=mock_env,
    ):

        result = evaluate_training_result(
            training_result,
            episodes=3,
            results_dir=results_dir,
        )

    assert result["run_id"] == "test_run"

    assert result["configuration_id"] == (
        get_configuration_id(sample_configuration)
    )

    assert (
        result["metrics"]["total_training_time_seconds"]
        == 1.25
    )


def test_evaluate_saved_model(
    mock_agent,
    mock_env,
    results_dir,
    tmp_path,
):

    model_path = tmp_path / "model.npz"
    model_path.touch()

    with (
        patch(
            "evaluation.evaluate.create_agent",
            return_value=mock_agent,
        ),
        patch(
            "evaluation.evaluate.GridWorldEnv",
            return_value=mock_env,
        ),
    ):

        result = evaluate_saved_model(
            model_path=model_path,
            algorithm="q_learning",
            seed=42,
            episodes=3,
            results_dir=results_dir,
        )

    mock_agent.load.assert_called_once_with(
        model_path
    )

    mock_agent.train.assert_not_called()

    assert len(result["evaluation_logs"]) == 3
    assert result["metrics"]["success_rate_percent"] == 100


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": 99},
        {"episodes": 5},
        {"episodes": 101},
    ],
    ids=[
        "invalid-final-seed",
        "insufficient-final-episodes",
        "excess-final-episodes",
    ],
)
def test_final_evaluation_rejects_invalid_settings(
    overrides,
    mock_agent,
    results_dir,
):
    from config import EVALUATION_EPISODES

    settings = {
        "agent": mock_agent,
        "algorithm": "q_learning",
        "seed": 42,
        "episodes": EVALUATION_EPISODES,
        "mode": "final",
        "results_dir": results_dir,
    }

    settings.update(overrides)

    with pytest.raises(ValueError, match="Final evaluation"):
        evaluate_agent(**settings)

    mock_agent.select_action.assert_not_called()

    assert not results_dir.exists()

def test_model_integrity_matching_hash(tmp_path):
    from training.train import calculate_model_hash
    from evaluation.evaluate import verify_model_integrity

    model_path = tmp_path / "model.npz"
    model_path.write_bytes(b"original model")

    expected_hash = calculate_model_hash(model_path)

    assert verify_model_integrity(
        model_path,
        expected_hash,
    ) is True


def test_model_integrity_mismatched_hash(tmp_path):
    from training.train import calculate_model_hash
    from evaluation.evaluate import verify_model_integrity

    model_path = tmp_path / "model.npz"
    model_path.write_bytes(b"original model")

    expected_hash = calculate_model_hash(model_path)

    model_path.write_bytes(b"modified model")

    with pytest.raises(
        ValueError,
        match="Model SHA-256 mismatch",
    ):
        verify_model_integrity(
            model_path,
            expected_hash,
        )


def test_model_integrity_legacy_validation(tmp_path):
    from evaluation.evaluate import verify_model_integrity

    model_path = tmp_path / "legacy_model.npz"
    model_path.write_bytes(b"legacy model")

    assert verify_model_integrity(
        model_path,
        None,
        required=False,
    ) is False


def test_model_integrity_final_requires_hash(tmp_path):
    from evaluation.evaluate import verify_model_integrity

    model_path = tmp_path / "final_model.npz"
    model_path.write_bytes(b"final model")

    with pytest.raises(
        ValueError,
        match="Final models require",
    ):
        verify_model_integrity(
            model_path,
            None,
            required=True,
        )


def test_saved_model_rejects_mismatched_hash(
    tmp_path,
    results_dir,
):
    from unittest.mock import patch
    from evaluation.evaluate import evaluate_saved_model

    model_path = tmp_path / "model.npz"
    model_path.write_bytes(b"incorrect model")

    with patch(
        "evaluation.evaluate.create_agent"
    ) as agent_factory:

        with pytest.raises(
            ValueError,
            match="Model SHA-256 mismatch",
        ):
            evaluate_saved_model(
                model_path=model_path,
                algorithm="q_learning",
                seed=42,
                episodes=5,
                model_sha256="0" * 64,
                results_dir=results_dir,
            )

        agent_factory.assert_not_called()

    assert not results_dir.exists()
