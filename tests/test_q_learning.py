"""Unit and integration tests for the tabular Q-Learning agent."""

import numpy as np
import pytest

from agents.base_agent import BaseAgent
from agents.q_learning import QLearningAgent
from config import (
    DOWN,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    GOAL_POSITION,
    LEFT,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_STATES,
    Q_LEARNING_RATE,
    RIGHT,
    SEED,
    UP,
)
from environment.gridworld import GridWorldEnv
from environment.maps import WALLS
from environment.state_encoder import encode_state


def test_inherits_from_base_agent_and_defaults():
    agent = QLearningAgent()

    assert isinstance(agent, BaseAgent)
    assert agent.n_states == NUM_STATES
    assert agent.n_actions == NUM_ACTIONS
    assert agent.gamma == GAMMA
    assert agent.seed == SEED
    assert agent.learning_rate == Q_LEARNING_RATE
    assert agent.epsilon_start == EPSILON_START
    assert agent.epsilon_min == EPSILON_MIN
    assert agent.epsilon_decay == EPSILON_DECAY
    assert agent.epsilon == EPSILON_START
    assert agent.q_table.shape == (NUM_STATES, NUM_ACTIONS)
    assert np.all(agent.q_table == 0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_states": 0},
        {"n_states": -10},
        {"n_states": True},
        {"n_actions": 0},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"learning_rate": 0.0},
        {"learning_rate": 1.5},
        {"epsilon_start": -0.1},
        {"epsilon_start": 1.2},
        {"epsilon_min": -0.05},
        {"epsilon_start": 0.5, "epsilon_min": 0.6},
        {"epsilon_decay": 0.0},
        {"epsilon_decay": 1.01},
    ],
)
def test_invalid_hyperparameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        QLearningAgent(**kwargs)


def test_greedy_tie_breaking_uses_smallest_action_id():
    agent = QLearningAgent(seed=SEED)

    # All zeros -> smallest action ID (0 / LEFT)
    assert agent.select_action(0, deterministic=True) == LEFT

    # Tie between DOWN (1) and UP (3) -> DOWN (1)
    agent.q_table[5] = [1.0, 4.5, 2.0, 4.5]
    assert agent.select_action(5, deterministic=True) == DOWN

    # Unique maximum at RIGHT (2)
    agent.q_table[5] = [1.0, 4.5, 9.0, 4.5]
    assert agent.select_action(5, deterministic=True) == RIGHT


def test_select_action_does_not_mutate_parameters():
    agent = QLearningAgent(seed=SEED)
    agent.q_table[0] = [1.0, 2.0, 3.0, 4.0]
    original_q = agent.q_table.copy()
    original_eps = agent.epsilon

    for _ in range(25):
        a_det = agent.select_action(0, deterministic=True)
        a_exp = agent.select_action(0, deterministic=False)
        assert isinstance(a_det, int)
        assert isinstance(a_exp, int)
        assert a_det == UP
        assert 0 <= a_exp < NUM_ACTIONS

    assert np.array_equal(agent.q_table, original_q)
    assert agent.epsilon == original_eps


@pytest.mark.parametrize("bad_state", [-1, NUM_STATES, 1.5, "0", True])
def test_select_action_rejects_invalid_state(bad_state):
    agent = QLearningAgent()
    with pytest.raises(ValueError):
        agent.select_action(bad_state, deterministic=True)


def test_epsilon_greedy_exploration_and_exploitation():
    # Pure exploration when epsilon=1.0
    explorer = QLearningAgent(
        epsilon_start=1.0, epsilon_min=1.0, seed=SEED
    )
    explorer.q_table[0] = [0.0, 0.0, 100.0, 0.0]
    sampled = {
        explorer.select_action(0, deterministic=False) for _ in range(100)
    }
    assert sampled == {LEFT, DOWN, RIGHT, UP}

    # Pure exploitation when epsilon=0.0
    exploiter = QLearningAgent(
        epsilon_start=0.0, epsilon_min=0.0, seed=SEED
    )
    exploiter.q_table[0] = [0.0, 0.0, 100.0, 0.0]
    sampled_greedy = {
        exploiter.select_action(0, deterministic=False) for _ in range(30)
    }
    assert sampled_greedy == {RIGHT}


def test_td_update_bootstrapping_normal_vs_terminal_vs_truncated():
    agent = QLearningAgent(gamma=0.9, learning_rate=0.5, seed=SEED)
    state = 0
    next_state = 8
    agent.q_table[state, RIGHT] = 2.0
    agent.q_table[next_state] = [1.0, 10.0, 3.0, 4.0]

    # Non-terminal (also used for external time-limit truncation):
    # target = reward + gamma * max(Q[next_state]) = -1 + 0.9 * 10 = 8.0
    # td_error = 8.0 - 2.0 = 6.0; new_q = 2.0 + 0.5 * 6.0 = 5.0
    td_error, abs_delta = agent.update(
        state=state,
        action=RIGHT,
        reward=-1.0,
        next_state=next_state,
        terminated=False,
    )
    assert td_error == pytest.approx(6.0)
    assert abs_delta == pytest.approx(3.0)
    assert agent.q_table[state, RIGHT] == pytest.approx(5.0)

    # True terminal transition MUST NOT bootstrap future values:
    # Even if Q[terminal_state] were artificially non-zero, best_next_q = 0.0.
    terminal_state = encode_state(*GOAL_POSITION, 0)
    agent.q_table[terminal_state] = [50.0, 50.0, 50.0, 50.0]
    agent.q_table[16, DOWN] = 10.0

    td_error_term, abs_delta_term = agent.update(
        state=16,
        action=DOWN,
        reward=100.0,
        next_state=terminal_state,
        terminated=True,
    )
    # target = 100.0 + 0 = 100.0; td_error = 90.0; new_q = 10.0 + 45.0 = 55.0
    assert td_error_term == pytest.approx(90.0)
    assert abs_delta_term == pytest.approx(45.0)
    assert agent.q_table[16, DOWN] == pytest.approx(55.0)


def test_truncation_bootstraps_during_training():
    """Verify training bootstraps when an episode hits MAX_STEPS truncation."""
    env = GridWorldEnv(render_mode=None)
    agent = QLearningAgent(
        gamma=0.9,
        learning_rate=0.5,
        epsilon_start=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
        seed=SEED,
    )
    # Start at (0,0) with LEFT being greedy (hits boundary -> stays at state 0
    # with reward -5 every step until truncation at MAX_STEPS=100).
    # Pre-seed another action at state 0 so max_a Q(0, a) = 20.0.
    agent.q_table[0, LEFT] = 0.0
    agent.q_table[0, RIGHT] = -10.0
    agent.q_table[0, DOWN] = -10.0
    agent.q_table[0, UP] = -10.0

    # After 1 episode of 100 boundary collisions on LEFT, Q(0, LEFT) becomes
    # negative while other actions stay at -10; on the final truncated step
    # (terminated=False, truncated=True), bootstrapping uses max(Q[0]) > -10.
    logs = agent.train(env, episodes=1)
    assert len(logs) == 1
    assert logs[0]["episode_steps"] == MAX_STEPS
    assert logs[0]["success"] is False

    # Manually check a fresh single-step truncation mock to verify bootstrapping
    class SingleStepTruncatedEnv:
        def reset(self, seed=None):
            return 0, {}

        def step(self, action):
            return 8, -1.0, False, True, {}

    agent2 = QLearningAgent(
        gamma=0.9,
        learning_rate=0.5,
        epsilon_start=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
        seed=SEED,
    )
    agent2.q_table[8] = [0.0, 20.0, 0.0, 0.0]
    logs2 = agent2.train(SingleStepTruncatedEnv(), episodes=1)

    # Target must include gamma * 20.0 = 18.0 -> target = 17.0 -> Q = 8.5
    assert agent2.q_table[0, LEFT] == pytest.approx(8.5)
    assert logs2[0]["success"] is False
    env.close()


def test_epsilon_decay_once_per_episode_and_floor():
    env = GridWorldEnv(render_mode=None)
    agent = QLearningAgent(
        epsilon_start=1.0,
        epsilon_min=0.2,
        epsilon_decay=0.5,
        seed=SEED,
    )

    logs = agent.train(env, episodes=5)

    recorded_epsilons = [entry["epsilon"] for entry in logs]
    assert recorded_epsilons == pytest.approx([1.0, 0.5, 0.25, 0.2, 0.2])
    assert agent.epsilon == pytest.approx(0.2)
    env.close()


def test_training_log_schema_compliance():
    env = GridWorldEnv(render_mode=None)
    agent = QLearningAgent(seed=SEED)

    logs = agent.train(env, episodes=15, run_id="test_run_01")

    assert isinstance(logs, list)
    assert len(logs) == 15
    assert env._renderer is None  # No rendering during training

    expected_keys = {
        "algorithm",
        "run_id",
        "seed",
        "progress_unit",
        "progress_index",
        "episode_reward",
        "episode_steps",
        "success",
        "convergence_delta",
        "training_time_seconds",
        "evaluation_sweeps",
        "policy_stable",
        "epsilon",
        "mean_abs_td_error",
        "policy_update_norm",
    }

    prev_time = 0.0
    for idx, entry in enumerate(logs, start=1):
        assert set(entry.keys()) == expected_keys
        assert entry["algorithm"] == "q_learning"
        assert entry["run_id"] == "test_run_01"
        assert entry["seed"] == SEED
        assert entry["progress_unit"] == "episode"
        assert entry["progress_index"] == idx
        assert isinstance(entry["episode_reward"], float)
        assert isinstance(entry["episode_steps"], int)
        assert 1 <= entry["episode_steps"] <= MAX_STEPS
        assert isinstance(entry["success"], bool)
        assert entry["convergence_delta"] >= 0.0
        assert entry["training_time_seconds"] >= prev_time
        prev_time = entry["training_time_seconds"]

        # Q-Learning specific fields
        assert 0.0 <= entry["epsilon"] <= 1.0
        assert entry["mean_abs_td_error"] >= 0.0

        # Non-applicable algorithm fields must be None, never 0
        assert entry["evaluation_sweeps"] is None
        assert entry["policy_stable"] is None
        assert entry["policy_update_norm"] is None

    env.close()


def test_wall_and_terminal_states_remain_zero_after_training():
    env = GridWorldEnv(render_mode=None)
    agent = QLearningAgent(seed=SEED)
    agent.train(env, episodes=100)

    for wall_row, wall_col in WALLS:
        for mask in range(8):
            wall_state = encode_state(wall_row, wall_col, mask)
            assert np.all(agent.q_table[wall_state] == 0.0)

    for mask in range(8):
        goal_state = encode_state(*GOAL_POSITION, mask)
        assert np.all(agent.q_table[goal_state] == 0.0)

    env.close()


def test_seed_reproducibility():
    env1 = GridWorldEnv(render_mode=None)
    env2 = GridWorldEnv(render_mode=None)

    agent1 = QLearningAgent(seed=42)
    agent2 = QLearningAgent(seed=42)

    logs1 = agent1.train(env1, episodes=80)
    logs2 = agent2.train(env2, episodes=80)

    assert np.array_equal(agent1.q_table, agent2.q_table)
    assert agent1.epsilon == agent2.epsilon
    assert [r["episode_reward"] for r in logs1] == [
        r["episode_reward"] for r in logs2
    ]
    assert [r["episode_steps"] for r in logs1] == [
        r["episode_steps"] for r in logs2
    ]

    env1.close()
    env2.close()


def test_learns_effective_survival_policy():
    env = GridWorldEnv(render_mode=None)
    agent = QLearningAgent(
        learning_rate=0.1,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        seed=SEED,
    )

    agent.train(env, episodes=1200)

    # Evaluate deterministically without updating parameters
    q_snapshot = agent.q_table.copy()
    state, info = env.reset(seed=SEED)
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = agent.select_action(state, deterministic=True)
        state, _, terminated, truncated, info = env.step(action)

    assert np.array_equal(agent.q_table, q_snapshot)
    assert terminated is True
    assert truncated is False
    assert info["success"] is True
    assert info["hazard_encounters"] == 0
    assert info["cumulative_reward"] >= 100
    assert info["step_count"] <= 20

    env.close()


def test_save_and_load_restores_exact_behavior(tmp_path):
    env = GridWorldEnv(render_mode=None)
    agent = QLearningAgent(seed=SEED)
    agent.train(env, episodes=200)

    model_path = tmp_path / "models" / "q_learning_seed42.npz"
    agent.save(model_path)
    assert model_path.is_file()

    loaded = QLearningAgent(seed=99)
    loaded.load(model_path)

    assert np.array_equal(loaded.q_table, agent.q_table)
    for s in range(NUM_STATES):
        assert loaded.select_action(s, deterministic=True) == (
            agent.select_action(s, deterministic=True)
        )

    env.close()


def test_load_validates_missing_file_keys_shape_and_finiteness(tmp_path):
    agent = QLearningAgent()

    # Missing file
    with pytest.raises(FileNotFoundError):
        agent.load(tmp_path / "nonexistent.npz")

    # Missing q_table key
    no_key_path = tmp_path / "no_key.npz"
    np.savez(no_key_path, other=np.zeros((NUM_STATES, NUM_ACTIONS)))
    with pytest.raises(ValueError, match="q_table"):
        agent.load(no_key_path)

    # Wrong shape
    bad_shape_path = tmp_path / "bad_shape.npz"
    np.savez(bad_shape_path, q_table=np.zeros((10, NUM_ACTIONS)))
    with pytest.raises(ValueError, match="shape"):
        agent.load(bad_shape_path)

    # Non-finite values
    nan_path = tmp_path / "nan_q.npz"
    bad_q = np.zeros((NUM_STATES, NUM_ACTIONS))
    bad_q[0, 0] = np.nan
    np.savez(nan_path, q_table=bad_q)
    with pytest.raises(ValueError, match="non-finite"):
        agent.load(nan_path)
