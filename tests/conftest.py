
"""Shared fixtures for system integration and pipeline tests."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from config import NUM_STATES, NUM_ACTIONS, SEED


@pytest.fixture
def results_dir(tmp_path):
    """Provide an isolated directory for experimental artifacts."""

    return tmp_path / "results"


@pytest.fixture
def mock_env():
    """Provide a deterministic mock environment."""

    env = MagicMock()

    env.observation_space.n = NUM_STATES
    env.action_space.n = NUM_ACTIONS

    env.reset.return_value = (
        0,
        {
            "position": (0, 0),
            "battery_mask": 0,
            "batteries_collected": 0,
            "step_count": 0,
            "cumulative_reward": 0,
            "hazard_encounters": 0,
            "success": False,
        },
    )

    env.step.return_value = (
        NUM_STATES - 8,
        100.0,
        True,
        False,
        {
            "position": (6, 6),
            "battery_mask": 0,
            "batteries_collected": 0,
            "step_count": 1,
            "cumulative_reward": 100.0,
            "hazard_encounters": 0,
            "success": True,
        },
    )

    env.render.return_value = True

    return env


@pytest.fixture
def mock_agent():
    """Provide a mock agent without running a real RL algorithm."""

    agent = MagicMock()

    agent.n_states = NUM_STATES
    agent.n_actions = NUM_ACTIONS
    agent.seed = SEED

    agent.select_action.return_value = 2

    def train(env, episodes=3, run_id=None, **kwargs):

        return [
            {
                "algorithm": "q_learning",
                "run_id": run_id,
                "seed": SEED,
                "progress_unit": "episode",
                "progress_index": episode,
                "episode_reward": 100.0,
                "episode_steps": 1,
                "success": True,
                "convergence_delta": 0.1,
                "training_time_seconds": episode * 0.01,
                "epsilon": 0.5,
                "mean_abs_td_error": 0.1,
            }
            for episode in range(1, episodes + 1)
        ]

    def save(path):

        with open(path, "xb") as file:
            np.savez(
                file,
                q_table=np.zeros(
                    (NUM_STATES, NUM_ACTIONS)
                ),
            )

    agent.train.side_effect = train
    agent.save.side_effect = save

    return agent


@pytest.fixture
def sample_training_records():
    """Provide valid episode-based training records."""

    return [
        {
            "algorithm": "q_learning",
            "run_id": "test_run",
            "seed": SEED,
            "progress_unit": "episode",
            "progress_index": episode,
            "episode_reward": float(episode * 10),
            "episode_steps": 20,
            "success": True,
            "convergence_delta": 0.1,
            "training_time_seconds": episode * 0.01,
            "evaluation_sweeps": None,
            "policy_stable": None,
            "epsilon": 0.5,
            "mean_abs_td_error": 0.1,
            "policy_update_norm": None,
        }
        for episode in range(1, 6)
    ]
