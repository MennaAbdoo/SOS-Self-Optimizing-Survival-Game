"""Tests for the Policy Iteration agent (agents/policy_iteration.py).

The agent implements the Lecture 6 pseudocode, so several tests check claims
made in the lecture itself (exact linear-system solution, V(terminal) = 0,
policy improvement theorem, two-array versus in-place evaluation).
"""

import warnings

import numpy as np
import pytest

from agents.base_agent import BaseAgent
from agents.policy_iteration import PolicyIterationAgent
from config import (
    EXPERIMENT_SEEDS,
    GAMMA,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_STATES,
    PI_MAX_EVAL_SWEEPS,
    PI_MAX_POLICY_ITERATIONS,
    PI_THETA,
    SEED,
)
from environment.gridworld import GridWorldEnv
from environment.mdp import (
    build_mdp,
    expected_return,
    get_reachable_states,
    get_start_state,
    get_terminal_states,
    is_terminal_state,
)
from environment.state_encoder import encode_state

LOG_KEYS = {
    "algorithm", "run_id", "seed", "progress_unit", "progress_index",
    "episode_reward", "episode_steps", "success", "convergence_delta",
    "training_time_seconds", "evaluation_sweeps", "policy_stable",
    "epsilon", "mean_abs_td_error", "policy_update_norm",
}


@pytest.fixture(scope="module")
def P():
    return build_mdp()


@pytest.fixture(scope="module")
def trained(P):
    agent = PolicyIterationAgent(seed=SEED)
    logs = agent.train(GridWorldEnv(), mdp=P)
    return agent, logs


def q_value(P, values, state, action, gamma=GAMMA):
    """Independent one-step lookahead written with an explicit `done` factor.

    Deliberately uses a different formulation from the agent (which relies on
    V(terminal) = 0 as in the lecture) to prove that both are equivalent.
    """
    return sum(
        p * (r + gamma * (0.0 if term else values[s2]))
        for p, s2, r, term in P[state][action]
    )


def play(agent, seed=SEED):
    env = GridWorldEnv()
    state, _ = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        state, _, terminated, truncated, info = env.step(
            agent.select_action(state)
        )
        done = terminated or truncated
    env.close()
    return info, terminated, truncated


# ----------------------------------------------------------- construction
def test_inherits_base_agent_and_defaults():
    agent = PolicyIterationAgent()
    assert isinstance(agent, BaseAgent)
    assert agent.n_states == NUM_STATES
    assert agent.n_actions == NUM_ACTIONS
    assert agent.gamma == GAMMA
    assert agent.seed == SEED
    assert agent.theta == PI_THETA
    assert agent.max_eval_sweeps == PI_MAX_EVAL_SWEEPS
    assert agent.max_policy_iterations == PI_MAX_POLICY_ITERATIONS


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gamma": 1.0},
        {"gamma": -0.1},
        {"theta": 0},
        {"max_eval_sweeps": 0},
        {"max_policy_iterations": 0},
        {"n_states": 0},
        {"n_actions": 0},
        {"in_place": "yes"},
    ],
)
def test_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        PolicyIterationAgent(**kwargs)


def test_untrained_agent_cannot_act_or_save(tmp_path):
    agent = PolicyIterationAgent()
    with pytest.raises(RuntimeError):
        agent.select_action(0)
    with pytest.raises(RuntimeError):
        agent.save(tmp_path / "m.npz")


# ------------------------------------------------------------ training logs
def test_log_schema(trained):
    agent, logs = trained
    assert isinstance(logs, list) and len(logs) == agent.n_policy_iterations
    for i, entry in enumerate(logs, start=1):
        assert set(entry) == LOG_KEYS
        assert entry["algorithm"] == "policy_iteration"
        assert entry["seed"] == SEED
        assert entry["run_id"] is None  # assigned by the pipeline
        assert entry["progress_unit"] == "iteration"
        assert entry["progress_index"] == i
        assert entry["evaluation_sweeps"] >= 1
        # fields that do not apply to Policy Iteration are null, not zero
        assert entry["epsilon"] is None
        assert entry["mean_abs_td_error"] is None
        assert entry["policy_update_norm"] is None


def test_log_progress_and_stability(trained):
    _, logs = trained
    assert [e["policy_stable"] for e in logs[:-1]] == [False] * (len(logs) - 1)
    assert logs[-1]["policy_stable"] is True
    times = [e["training_time_seconds"] for e in logs]
    assert times == sorted(times) and times[0] >= 0
    # Bellman optimality residual: large at first, ~0 once policy is stable
    assert logs[0]["convergence_delta"] > 1.0
    assert logs[-1]["convergence_delta"] < 1e-5
    deltas = [e["convergence_delta"] for e in logs]
    assert all(d >= -1e-12 for d in deltas)


def test_logged_returns_improve_and_end_optimal(trained):
    _, logs = trained
    assert logs[-1]["success"] is True
    assert logs[-1]["episode_reward"] == 121.0
    assert logs[-1]["episode_steps"] == 12
    assert 1 <= logs[-1]["episode_steps"] <= MAX_STEPS
    assert logs[-1]["episode_reward"] >= logs[0]["episode_reward"]


# -------------------------------------------------------------- correctness
def test_converges_within_limits(trained):
    agent, _ = trained
    assert agent.converged
    assert agent.is_trained
    assert agent.n_policy_iterations <= PI_MAX_POLICY_ITERATIONS
    assert agent.total_eval_sweeps >= agent.n_policy_iterations


def test_satisfies_bellman_optimality(trained, P):
    """V is a fixed point of the Bellman optimality equation, pi is greedy."""
    agent, _ = trained
    for state in P:
        if is_terminal_state(state):
            continue
        q = [q_value(P, agent.values, state, a) for a in range(NUM_ACTIONS)]
        assert agent.values[state] == pytest.approx(max(q), abs=1e-5)
        assert q[agent.policy[state]] == pytest.approx(max(q), abs=1e-5)


def test_matches_independent_value_iteration(trained, P):
    """Cross-check against a separately written Value Iteration solver."""
    agent, _ = trained
    values = {s: 0.0 for s in P}
    while True:
        delta = 0.0
        for s in P:
            if is_terminal_state(s):
                continue
            new = max(q_value(P, values, s, a) for a in range(NUM_ACTIONS))
            delta = max(delta, abs(new - values[s]))
            values[s] = new
        if delta < 1e-12:
            break
    for s in P:
        assert agent.values[s] == pytest.approx(values[s], abs=1e-5)


def test_terminal_and_wall_states_carry_no_value(trained, P):
    agent, _ = trained
    for state in range(NUM_STATES):
        if state not in P or is_terminal_state(state):
            assert agent.values[state] == 0.0


def test_no_bootstrapping_from_terminal_transitions(trained):
    """Entering the goal is worth exactly the goal reward: V(terminal) = 0."""
    agent, _ = trained
    P = build_mdp()
    for mask in range(8):
        for state, action in (
            (encode_state(6, 5, mask), 2),  # RIGHT into the goal
            (encode_state(5, 6, mask), 1),  # DOWN into the goal
        ):
            assert expected_return(P, agent.values, state, action, GAMMA) == 100.0


def test_policy_evaluation_forces_zero_value_on_terminal_and_wall_states(P):
    """Lecture: V(terminal) = 0. Garbage in terminal/wall entries is reset."""
    agent = PolicyIterationAgent(seed=1)
    garbage = np.full(NUM_STATES, 77.0)
    policy = np.zeros(NUM_STATES, dtype=np.int64)
    V, sweeps, delta = agent.policy_evaluation(P, policy, garbage)
    for s in range(NUM_STATES):
        if s not in P or is_terminal_state(s):
            assert V[s] == 0.0
    assert sweeps >= 1 and delta < agent.theta


def test_policy_evaluation_matches_exact_linear_system(P):
    """Lecture slide 3: v_pi solves a linear system; iteration must agree."""
    rng = np.random.default_rng(0)
    nonterminal = [s for s in sorted(P) if not is_terminal_state(s)]
    index = {s: i for i, s in enumerate(nonterminal)}
    policy = rng.integers(0, NUM_ACTIONS, size=NUM_STATES).astype(np.int64)

    # (I - gamma * P_pi) v = r_pi, with V(terminal) = 0
    A = np.eye(len(nonterminal))
    b = np.zeros(len(nonterminal))
    for s in nonterminal:
        for prob, s2, r, _ in P[s][int(policy[s])]:
            b[index[s]] += prob * r
            if s2 in index:
                A[index[s], index[s2]] -= GAMMA * prob
    exact = np.linalg.solve(A, b)

    for in_place in (False, True):
        agent = PolicyIterationAgent(theta=1e-12, in_place=in_place, max_eval_sweeps=5000)
        V, _, _ = agent.policy_evaluation(P, policy, np.zeros(NUM_STATES))
        for s in nonterminal:
            assert V[s] == pytest.approx(exact[index[s]], abs=1e-8)


def test_in_place_and_two_array_evaluation_reach_the_same_solution(P, trained):
    """Slides 8/18 (two arrays) and slide 31 (in place) give the same result."""
    agent, _ = trained
    in_place = PolicyIterationAgent(seed=SEED, in_place=True)
    in_place.train(GridWorldEnv(), mdp=P)
    assert in_place.converged
    assert np.array_equal(in_place.policy, agent.policy)
    assert np.allclose(in_place.values, agent.values, atol=1e-5)
    assert in_place.total_eval_sweeps <= agent.total_eval_sweeps


def test_policy_improvement_theorem(P):
    """Lecture slide 28: the greedy policy is at least as good everywhere."""
    agent = PolicyIterationAgent(theta=1e-10)
    rng = np.random.default_rng(3)
    policy = rng.integers(0, NUM_ACTIONS, size=NUM_STATES).astype(np.int64)
    V, _, _ = agent.policy_evaluation(P, policy, np.zeros(NUM_STATES))
    new_policy, stable, changes = agent.policy_improvement(P, V, policy)
    assert not stable and changes > 0
    V_new, _, _ = agent.policy_evaluation(P, new_policy, V)
    assert np.all(V_new >= V - 1e-7)
    assert np.any(V_new > V + 1e-3)  # strictly better somewhere


def test_policy_improvement_reports_policy_stable_at_optimum(trained, P):
    """Lecture slide 31: policy-stable is true iff no action changes."""
    agent, _ = trained
    new_policy, stable, changes = agent.policy_improvement(P, agent.values, agent.policy)
    assert stable is True and changes == 0
    assert np.array_equal(new_policy, agent.policy)


def test_terminal_values_stay_zero_after_training(trained):
    agent, _ = trained
    for state in get_terminal_states():
        assert agent.values[state] == 0.0


def test_ties_broken_by_smallest_action_id(trained, P):
    agent, _ = trained
    for state in P:
        if is_terminal_state(state):
            continue
        q = [q_value(P, agent.values, state, a) for a in range(NUM_ACTIONS)]
        for smaller in range(agent.policy[state]):
            assert q[smaller] < max(q) - 1e-6


def test_discounted_return_matches_value_of_start_state(trained):
    agent, _ = trained
    env = GridWorldEnv()
    state, _ = env.reset(seed=SEED)
    assert state == get_start_state()
    discounted, t, done = 0.0, 0, False
    while not done:
        state, reward, terminated, truncated, _ = env.step(
            agent.select_action(state)
        )
        discounted += GAMMA ** t * reward
        t += 1
        done = terminated or truncated
    env.close()
    assert discounted == pytest.approx(agent.values[get_start_state()], abs=1e-5)


# --------------------------------------------------------------- game play
def test_policy_solves_the_game(trained):
    agent, _ = trained
    info, terminated, truncated = play(agent)
    assert terminated and not truncated
    assert info["success"] is True
    assert info["position"] == (6, 6)
    assert info["hazard_encounters"] == 0
    assert info["cumulative_reward"] == 121
    assert info["step_count"] == 12
    assert info["batteries_collected"] == 2


def test_policy_reaches_goal_from_every_reachable_state(trained, P):
    agent, _ = trained
    for start in get_reachable_states(P):
        state, steps = start, 0
        while not is_terminal_state(state) and steps < MAX_STEPS:
            state = P[state][agent.select_action(state)][0][1]
            steps += 1
        assert is_terminal_state(state), start


# ------------------------------------------------------ seeds & reproducibility
def test_same_seed_gives_identical_runs(P):
    runs = []
    for _ in range(2):
        agent = PolicyIterationAgent(seed=44)
        logs = agent.train(GridWorldEnv(), mdp=P)
        for entry in logs:
            entry.pop("training_time_seconds")
        runs.append((agent.policy.copy(), agent.values.copy(), logs))
    assert np.array_equal(runs[0][0], runs[1][0])
    assert np.array_equal(runs[0][1], runs[1][1])
    assert runs[0][2] == runs[1][2]


def test_all_experiment_seeds_reach_the_same_optimal_policy(P):
    policies = []
    for seed in EXPERIMENT_SEEDS:
        agent = PolicyIterationAgent(seed=seed)
        agent.train(GridWorldEnv(), mdp=P)
        assert agent.converged
        policies.append(agent.policy.copy())
    for policy in policies[1:]:
        assert np.array_equal(policies[0], policy)


def test_train_builds_model_when_none_given_and_ignores_extra_kwargs(trained):
    agent = PolicyIterationAgent(seed=SEED)
    logs = agent.train(GridWorldEnv(), episodes=5000, unused="x")
    assert agent.converged
    assert np.array_equal(agent.policy, trained[0].policy)
    assert logs[-1]["policy_stable"]


def test_train_does_not_modify_environment():
    env = GridWorldEnv()
    env.reset(seed=SEED)
    before = (env.state, env.step_count, env.cumulative_reward)
    PolicyIterationAgent().train(env)
    assert (env.state, env.step_count, env.cumulative_reward) == before


# ---------------------------------------------------------- action selection
def test_select_action_is_deterministic_and_side_effect_free(trained):
    agent, _ = trained
    policy_before, values_before = agent.policy.copy(), agent.values.copy()
    for state in (0, 8, 100, 300):
        first = agent.select_action(state, deterministic=True)
        assert isinstance(first, int) and 0 <= first < NUM_ACTIONS
        assert agent.select_action(state, deterministic=False) == first
        assert agent.select_action(state) == first
    assert np.array_equal(agent.policy, policy_before)
    assert np.array_equal(agent.values, values_before)


@pytest.mark.parametrize("bad", [-1, NUM_STATES, 1.5, "0", None])
def test_select_action_rejects_invalid_state(trained, bad):
    agent, _ = trained
    with pytest.raises(ValueError):
        agent.select_action(bad)


# ------------------------------------------------------------------ limits
def test_warns_when_iteration_limit_is_too_small(P):
    agent = PolicyIterationAgent(max_policy_iterations=1)
    with pytest.warns(RuntimeWarning):
        logs = agent.train(GridWorldEnv(), mdp=P)
    assert len(logs) == 1
    assert agent.converged is False


def test_warns_when_evaluation_limit_is_too_small(P):
    agent = PolicyIterationAgent(max_eval_sweeps=2)
    with pytest.warns(RuntimeWarning):
        agent.train(GridWorldEnv(), mdp=P)


def test_gamma_zero_is_myopic_but_converges(P):
    agent = PolicyIterationAgent(gamma=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agent.train(GridWorldEnv(), mdp=P)
    assert agent.converged


# ------------------------------------------------------------- persistence
def test_save_and_load_restore_behaviour(trained, tmp_path):
    agent, _ = trained
    path = tmp_path / "models" / "policy_iteration_seed42.npz"
    agent.save(path)
    assert path.exists()

    restored = PolicyIterationAgent(seed=1)
    restored.load(path)
    assert np.array_equal(restored.policy, agent.policy)
    assert np.allclose(restored.values, agent.values)
    for state in range(NUM_STATES):
        assert restored.select_action(state) == agent.select_action(state)
    info, terminated, _ = play(restored)
    assert terminated and info["cumulative_reward"] == 121


def test_save_uses_exact_path_without_extension(trained, tmp_path):
    agent, _ = trained
    path = tmp_path / "model_without_extension"
    agent.save(path)
    assert path.exists()
    assert not (tmp_path / "model_without_extension.npz").exists()


def test_load_validates_dimensions_and_content(trained, tmp_path):
    agent, _ = trained
    path = tmp_path / "m.npz"
    agent.save(path)

    with pytest.raises(ValueError):
        PolicyIterationAgent(n_states=NUM_STATES + 8).load(path)
    with pytest.raises(ValueError):
        PolicyIterationAgent(n_actions=5).load(path)

    missing = tmp_path / "missing.npz"
    np.savez(missing, policy=agent.policy)
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(missing)

    bad_policy = agent.policy.copy()
    bad_policy[0] = NUM_ACTIONS
    invalid = tmp_path / "invalid.npz"
    np.savez(
        invalid, policy=bad_policy, values=agent.values,
        n_states=NUM_STATES, n_actions=NUM_ACTIONS,
    )
    with pytest.raises(ValueError):
        PolicyIterationAgent().load(invalid)
