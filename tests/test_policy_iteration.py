"""Unit and integration tests for the Policy Iteration agent."""

import numpy as np
import pytest

from agents.base_agent import BaseAgent
from agents.policy_iteration import PolicyIterationAgent
from config import (
    DOWN,
    GAMMA,
    LEFT,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_STATES,
    PI_MAX_EVAL_SWEEPS,
    PI_MAX_POLICY_ITERATIONS,
    PI_THETA,
    RIGHT,
    SEED,
    UP,
)
from environment.gridworld import GridWorldEnv
from environment.maps import WALLS
from environment.mdp import (
    build_mdp,
    get_reachable_states,
    get_terminal_states,
    get_valid_states,
)
from environment.state_encoder import decode_state, encode_state

TRAINING_FIELDS = {
    "algorithm", "run_id", "seed", "progress_unit", "progress_index",
    "episode_reward", "episode_steps", "success", "convergence_delta",
    "training_time_seconds", "evaluation_sweeps", "policy_stable",
    "epsilon", "mean_abs_td_error", "policy_update_norm",
}


@pytest.fixture(scope="module")
def trained():
    agent = PolicyIterationAgent()
    logs = agent.train(GridWorldEnv(), run_id="test_run")
    return agent, logs


def chain_model():
    """Three-state chain: 0 -> 1 -> 2 (goal); LEFT of state 0 is a wall."""
    P = {}
    for state in range(3):
        P[state] = {}
        for action in range(NUM_ACTIONS):
            if state == 2:
                P[state][action] = [(1.0, 2, 0.0, True)]
            elif action == RIGHT:
                done = state + 1 == 2
                P[state][action] = [(1.0, state + 1, 10.0 if done else -1.0, done)]
            else:
                P[state][action] = [(1.0, state, -5.0, False)]
    return P


# ---------------------------------------------------------------- setup
def test_inherits_from_base_agent_and_defaults():
    agent = PolicyIterationAgent()

    assert isinstance(agent, BaseAgent)
    assert agent.n_states == NUM_STATES
    assert agent.n_actions == NUM_ACTIONS
    assert agent.gamma == GAMMA
    assert agent.seed == SEED
    assert agent.theta == PI_THETA
    assert agent.max_eval_sweeps == PI_MAX_EVAL_SWEEPS
    assert agent.max_policy_iterations == PI_MAX_POLICY_ITERATIONS
    assert agent.policy.shape == (NUM_STATES, NUM_ACTIONS)
    assert np.allclose(agent.policy, 1.0 / NUM_ACTIONS)
    assert np.all(agent.values == 0.0)
    assert agent.converged is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_states": 0},
        {"n_states": True},
        {"n_actions": -1},
        {"gamma": -0.1},
        {"gamma": 1.0},
        {"theta": 0.0},
        {"theta": float("inf")},
        {"max_eval_sweeps": 0},
        {"max_policy_iterations": 0},
    ],
)
def test_invalid_hyperparameters_raise(kwargs):
    with pytest.raises(ValueError):
        PolicyIterationAgent(**kwargs)


# ------------------------------------------------- evaluation / improvement
def test_policy_evaluation_matches_closed_form_on_chain():
    agent = PolicyIterationAgent(n_states=3, gamma=0.9, theta=1e-12)
    model = agent.compile_model(chain_model())
    policy = np.zeros((3, NUM_ACTIONS))
    policy[:, RIGHT] = 1.0

    values, sweeps, residual = agent.evaluate_policy(model, policy)

    assert values[2] == 0.0
    assert values[1] == pytest.approx(10.0)
    assert values[0] == pytest.approx(-1.0 + 0.9 * 10.0)
    assert residual < 1e-12
    assert sweeps < agent.max_eval_sweeps


def test_policy_evaluation_of_random_policy_satisfies_bellman_equation():
    agent = PolicyIterationAgent(n_states=3, gamma=0.9, theta=1e-12)
    P = chain_model()
    model = agent.compile_model(P)
    policy = np.full((3, NUM_ACTIONS), 0.25)

    values, _, _ = agent.evaluate_policy(model, policy)

    for state in (0, 1):
        expected = sum(
            policy[state, a]
            * sum(p * (r + 0.9 * values[n] * (not d)) for p, n, r, d in P[state][a])
            for a in range(NUM_ACTIONS)
        )
        assert values[state] == pytest.approx(expected, abs=1e-9)


def test_policy_improvement_is_greedy_with_smallest_tie_break():
    agent = PolicyIterationAgent(n_states=3, gamma=0.9)
    model = agent.compile_model(chain_model())
    values = np.array([8.0, 10.0, 0.0])

    policy, q_values = agent.improve_policy(model, values)

    assert policy[0].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert policy[1].tolist() == [0.0, 0.0, 1.0, 0.0]
    # Terminal state: all actions tie at zero, so the smallest ID wins.
    assert policy[2].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert q_values[0, RIGHT] == pytest.approx(-1.0 + 0.9 * 10.0)


def test_terminal_transitions_do_not_bootstrap():
    agent = PolicyIterationAgent(n_states=3, gamma=0.9)
    model = agent.compile_model(chain_model())
    values = np.array([0.0, 0.0, 1000.0])

    _, q_values = agent.improve_policy(model, values)

    assert q_values[1, RIGHT] == pytest.approx(10.0)


def test_plan_solves_chain_and_reports_schema():
    agent = PolicyIterationAgent(n_states=3, gamma=0.9)

    logs = agent.plan(chain_model(), run_id="chain", start_state=0)

    assert agent.converged
    assert agent.get_greedy_policy().tolist()[:2] == [RIGHT, RIGHT]
    assert logs[-1]["policy_stable"] is True
    assert logs[-1]["success"] is True
    assert logs[-1]["episode_steps"] == 2
    assert logs[-1]["episode_reward"] == pytest.approx(9.0)


def test_compile_model_rejects_invalid_models():
    agent = PolicyIterationAgent(n_states=3)

    with pytest.raises(ValueError):
        agent.compile_model({})

    with pytest.raises(ValueError):
        agent.compile_model({5: {a: [(1.0, 5, 0.0, False)] for a in range(4)}})

    with pytest.raises(ValueError):
        agent.compile_model({0: {0: [(1.0, 0, 0.0, False)]}})

    with pytest.raises(ValueError):
        agent.compile_model(
            {0: {a: [(1.0, 1, 0.0, False)] for a in range(4)}}
        )


# -------------------------------------------------------- full S.O.S. MDP
def test_training_converges_with_stable_final_policy(trained):
    agent, logs = trained

    assert agent.converged
    assert agent.iterations == len(logs) <= PI_MAX_POLICY_ITERATIONS
    assert [row["policy_stable"] for row in logs[:-1]] == [False] * (len(logs) - 1)
    assert logs[-1]["policy_stable"] is True


def test_training_logs_follow_shared_schema(trained):
    _, logs = trained
    times = [row["training_time_seconds"] for row in logs]

    for index, row in enumerate(logs, start=1):
        assert set(row) == TRAINING_FIELDS
        assert row["algorithm"] == "policy_iteration"
        assert row["run_id"] == "test_run"
        assert row["seed"] == SEED
        assert row["progress_unit"] == "iteration"
        assert row["progress_index"] == index
        assert isinstance(row["success"], bool)
        assert row["episode_steps"] <= MAX_STEPS
        assert row["evaluation_sweeps"] >= 1
        assert row["epsilon"] is None
        assert row["mean_abs_td_error"] is None
        assert row["policy_update_norm"] is None

    assert times == sorted(times)


def test_convergence_delta_reaches_zero(trained):
    _, logs = trained
    deltas = [row["convergence_delta"] for row in logs]

    assert all(delta >= 0.0 for delta in deltas)
    assert deltas[-1] < 1e-6


def test_value_function_satisfies_bellman_optimality(trained):
    agent, _ = trained
    P = build_mdp()

    for state in get_valid_states():
        q = [
            sum(p * (r + GAMMA * agent.values[n] * (not d)) for p, n, r, d in P[state][a])
            for a in range(NUM_ACTIONS)
        ]
        assert agent.values[state] == pytest.approx(max(q), abs=1e-6)


def test_terminal_and_wall_values_are_zero(trained):
    agent, _ = trained

    for state in get_terminal_states():
        assert agent.values[state] == 0.0

    for state in range(NUM_STATES):
        if decode_state(state)[:2] in WALLS:
            assert agent.values[state] == 0.0
            assert agent.get_greedy_policy()[state] == -1


def test_optimal_policy_reaches_goal_in_twelve_steps(trained):
    agent, _ = trained
    env = GridWorldEnv()
    state, _ = env.reset(seed=SEED)
    terminated = truncated = False

    while not (terminated or truncated):
        state, _, terminated, truncated, info = env.step(
            agent.select_action(state)
        )

    assert terminated and not truncated
    assert info["step_count"] == 12
    assert info["cumulative_reward"] == 121
    assert info["batteries_collected"] == 2
    assert info["hazard_encounters"] == 0


def test_policy_is_optimal_on_all_reachable_states(trained):
    agent, _ = trained
    P = build_mdp()
    policy = agent.get_greedy_policy()

    for state in get_reachable_states(P):
        q = [
            sum(p * (r + GAMMA * agent.values[n] * (not d)) for p, n, r, d in P[state][a])
            for a in range(NUM_ACTIONS)
        ]
        assert q[policy[state]] >= max(q) - 1e-6


def test_training_is_deterministic():
    first = PolicyIterationAgent()
    second = PolicyIterationAgent(seed=7)

    first.train(GridWorldEnv())
    second.train(GridWorldEnv())

    assert np.array_equal(first.policy, second.policy)
    assert np.allclose(first.values, second.values)


def test_training_with_mismatched_environment_raises():
    with pytest.raises(ValueError):
        PolicyIterationAgent(n_states=10).train(GridWorldEnv())


def test_retraining_restarts_from_the_initial_policy():
    agent = PolicyIterationAgent()
    first = agent.train(GridWorldEnv())
    second = agent.train(GridWorldEnv())

    assert [row["evaluation_sweeps"] for row in first] == [
        row["evaluation_sweeps"] for row in second
    ]


def test_iteration_limit_stops_training_without_convergence():
    agent = PolicyIterationAgent(max_policy_iterations=2)

    logs = agent.train(GridWorldEnv())

    assert len(logs) == 2
    assert agent.converged is False
    assert logs[-1]["policy_stable"] is False


def test_sweep_limit_caps_evaluation():
    agent = PolicyIterationAgent(max_eval_sweeps=5)

    logs = agent.train(GridWorldEnv())

    assert all(row["evaluation_sweeps"] <= 5 for row in logs)


# ----------------------------------------------------------- action selection
def test_select_action_validates_states(trained):
    agent, _ = trained
    wall_state = encode_state(*next(iter(WALLS)), 0)

    for bad in (-1, NUM_STATES, 1.5, True, "0"):
        with pytest.raises(ValueError):
            agent.select_action(bad)

    with pytest.raises(ValueError):
        agent.select_action(wall_state)


def test_deterministic_selection_does_not_change_parameters(trained):
    agent, _ = trained
    policy, values = agent.get_policy(), agent.get_value_function()
    start = encode_state(0, 0, 0)

    actions = {agent.select_action(start) for _ in range(20)}

    assert len(actions) == 1
    assert np.array_equal(policy, agent.policy)
    assert np.array_equal(values, agent.values)


def test_stochastic_selection_samples_from_policy():
    agent = PolicyIterationAgent(seed=1)
    start = encode_state(0, 0, 0)

    actions = {agent.select_action(start, deterministic=False) for _ in range(100)}

    assert actions == {LEFT, DOWN, RIGHT, UP}


def test_stochastic_selection_is_reproducible_and_greedy_after_training(trained):
    agent, _ = trained
    start = encode_state(0, 0, 0)

    assert all(
        agent.select_action(start, deterministic=False)
        == agent.select_action(start)
        for _ in range(10)
    )


def test_accessors_return_copies(trained):
    agent, _ = trained

    agent.get_policy()[0, 0] = 99.0
    agent.get_value_function()[0] = 99.0
    agent.get_q_values()[0, 0] = 99.0

    assert agent.policy[0, 0] != 99.0
    assert agent.values[0] != 99.0
    assert agent.q_values[0, 0] != 99.0


# ---------------------------------------------------------------- persistence
def test_save_and_load_restore_behaviour(trained, tmp_path):
    agent, _ = trained
    path = tmp_path / "models" / "policy_iteration_seed42.npz"

    agent.save(path)
    restored = PolicyIterationAgent()
    restored.load(path)

    assert np.array_equal(restored.policy, agent.policy)
    assert np.allclose(restored.values, agent.values)
    assert np.array_equal(restored.valid_mask, agent.valid_mask)
    assert restored.converged is True

    for state in get_valid_states():
        assert restored.select_action(state) == agent.select_action(state)


def test_load_validates_files(trained, tmp_path):
    agent, _ = trained

    with pytest.raises(FileNotFoundError):
        PolicyIterationAgent().load(tmp_path / "missing.npz")

    np.savez(tmp_path / "keys.npz", other=np.zeros(3))
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(tmp_path / "keys.npz")

    np.savez(tmp_path / "shape.npz", policy=np.zeros((2, 2)), values=np.zeros(2))
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(tmp_path / "shape.npz")

    bad_policy = agent.get_policy()
    bad_policy[0, 0] = np.nan
    np.savez(tmp_path / "nan.npz", policy=bad_policy, values=agent.values)
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(tmp_path / "nan.npz")

    not_distribution = agent.get_policy()
    not_distribution[0] = 0.0
    np.savez(
        tmp_path / "dist.npz",
        policy=not_distribution,
        values=agent.values,
        valid_mask=agent.valid_mask,
    )
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(tmp_path / "dist.npz")


# ------------------------------------------------------- additional coverage
def stochastic_model():
    """State 0 reaches the goal (state 2) with probability 0.5, else stays."""
    P = {}
    for action in range(NUM_ACTIONS):
        if action == RIGHT:
            P.setdefault(0, {})[action] = [
                (0.5, 2, 10.0, True),
                (0.5, 0, -1.0, False),
            ]
        else:
            P.setdefault(0, {})[action] = [(1.0, 0, -1.0, False)]
        P.setdefault(2, {})[action] = [(1.0, 2, 0.0, True)]
    return P


def test_planning_handles_stochastic_transitions():
    agent = PolicyIterationAgent(n_states=3, gamma=0.9, theta=1e-12)

    agent.plan(stochastic_model(), start_state=0)

    # v = 0.5 * 10 + 0.5 * (-1 + 0.9 * v)  ->  v = 4.5 / 0.55
    assert agent.values[0] == pytest.approx(4.5 / 0.55)
    assert agent.get_greedy_policy()[0] == RIGHT
    assert agent.get_greedy_policy()[1] == -1


def test_plan_rejects_start_state_outside_model():
    agent = PolicyIterationAgent(n_states=3)

    with pytest.raises(ValueError):
        agent.plan(chain_model(), start_state=7)


def test_training_rejects_mismatched_action_space():
    with pytest.raises(ValueError):
        PolicyIterationAgent(n_actions=5).train(GridWorldEnv())


def test_untrained_agent_selects_valid_actions():
    agent = PolicyIterationAgent()

    assert agent.select_action(0) == 0
    assert agent.select_action(0, deterministic=False) in range(NUM_ACTIONS)


def test_policy_rows_of_valid_states_are_one_hot_after_training(trained):
    agent, _ = trained
    rows = agent.policy[agent.valid_mask]

    assert np.all(rows.sum(axis=1) == 1.0)
    assert np.all(rows.max(axis=1) == 1.0)
    assert np.all(agent.policy[~agent.valid_mask] == 0.0)


def test_greater_discount_still_converges_to_optimal_policy():
    agent = PolicyIterationAgent(gamma=0.99)

    agent.train(GridWorldEnv())

    assert agent.converged
    P = build_mdp()
    for state in get_reachable_states(P):
        q = [
            sum(p * (r + 0.99 * agent.values[n] * (not d)) for p, n, r, d in P[state][a])
            for a in range(NUM_ACTIONS)
        ]
        assert q[agent.get_greedy_policy()[state]] >= max(q) - 1e-5


def test_load_rejects_wrong_value_shape_and_mask(trained, tmp_path):
    agent, _ = trained

    np.savez(tmp_path / "v.npz", policy=agent.policy, values=np.zeros(3))
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(tmp_path / "v.npz")

    np.savez(
        tmp_path / "m.npz",
        policy=agent.policy,
        values=agent.values,
        valid_mask=np.ones(3, dtype=bool),
    )
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(tmp_path / "m.npz")


def test_loaded_agent_rejects_wall_states(trained, tmp_path):
    agent, _ = trained
    path = tmp_path / "pi.npz"
    agent.save(path)
    restored = PolicyIterationAgent()
    restored.load(path)

    with pytest.raises(ValueError):
        restored.select_action(encode_state(*next(iter(WALLS)), 0))
