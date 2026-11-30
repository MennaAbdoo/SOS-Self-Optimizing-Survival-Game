"""Unit and smoke tests for the tabular REINFORCE agent."""

from fractions import Fraction
from inspect import signature
from math import log, sqrt
from zipfile import BadZipFile

import numpy as np
import pytest

from agents.base_agent import BaseAgent
from agents.reinforce import ReinforceAgent
from config import GAMMA, MAX_STEPS, NUM_ACTIONS, NUM_STATES, REINFORCE_LEARNING_RATE, SEED, TRAIN_EPISODES
from environment.gridworld import GridWorldEnv


def test_default_agent_implements_base_interface():
    agent = ReinforceAgent()
    assert isinstance(agent, BaseAgent)
    assert not ReinforceAgent.__abstractmethods__
    for method in BaseAgent.__abstractmethods__:
        assert callable(getattr(agent, method))
    assert (agent.n_states, agent.n_actions) == (NUM_STATES, NUM_ACTIONS) == (392, 4)
    assert (agent.gamma, agent.seed, agent.learning_rate) == (
        GAMMA, SEED, REINFORCE_LEARNING_RATE
    )
    assert signature(agent.train).parameters["episodes"].default == TRAIN_EPISODES
    assert agent.theta.shape == (392, 4)
    assert agent.theta.dtype == np.float64
    np.testing.assert_array_equal(agent.theta, np.zeros((392, 4)))


def test_custom_numpy_parameters_and_independent_policies():
    config = dict(
        n_states=np.int64(3), n_actions=np.int32(2), gamma=np.float32(0.5),
        seed=np.uint64(9), learning_rate=np.float64(0.125),
    )
    first, second = ReinforceAgent(**config), ReinforceAgent(**config)
    assert (first.n_states, first.n_actions, first.gamma, first.seed, first.learning_rate) == (
        3, 2, 0.5, 9, 0.125
    )
    assert first.theta.shape == (3, 2)
    first.theta[0, 0] = 1
    np.testing.assert_array_equal(second.theta, np.zeros((3, 2)))


def test_initialization_leaves_global_numpy_rng_unchanged():
    before = np.random.get_state()
    try:
        ReinforceAgent(seed=91)
        after = np.random.get_state()
        assert before[0] == after[0]
        np.testing.assert_array_equal(before[1], after[1])
        assert before[2:] == after[2:]
    finally:
        np.random.set_state(before)


@pytest.mark.parametrize("name", ["n_states", "n_actions", "seed", "gamma", "learning_rate"])
@pytest.mark.parametrize("value", [True, np.bool_(False), "1", np.nan, np.inf, -np.inf])
def test_constructor_rejects_invalid_parameter_types_and_nonfinite_values(name, value):
    with pytest.raises(ValueError, match=name):
        ReinforceAgent(**{name: value})


@pytest.mark.parametrize(
    "name, value",
    [
        ("n_states", 0), ("n_states", 1.5),
        ("n_actions", -1), ("n_actions", 2.0),
        ("seed", -1), ("seed", 1.0),
        ("gamma", -0.1), ("gamma", 1.01),
        ("learning_rate", 0), ("learning_rate", -0.1),
        pytest.param("learning_rate", Fraction(1, 10**400), id="learning-rate-underflow"),
        pytest.param("learning_rate", 10**400, id="learning-rate-overflow"),
    ],
)
def test_constructor_rejects_invalid_parameter_values(name, value):
    with pytest.raises(ValueError, match=name):
        ReinforceAgent(**{name: value})


@pytest.mark.parametrize("gamma", [0, 1])
def test_accepts_discount_boundary_and_zero_seed(gamma):
    agent = ReinforceAgent(n_states=1, n_actions=1, gamma=gamma, seed=0)
    assert agent.gamma == gamma
    assert agent.seed == 0
    assert agent.theta.shape == (1, 1)


@pytest.mark.parametrize(
    "logits, expected",
    [
        ([0, 0, 0, 0], [0.25] * 4),
        ([-5000], [1.0]),
        ([0, log(2), log(3)], [1 / 6, 2 / 6, 3 / 6]),
        ([10000, 10000, -10000], [0.5, 0.5, 0]),
        ([-10000, -10000, -10001], [0.4223187983, 0.4223187983, 0.1553624035]),
        ([np.finfo(np.float64).max, -np.finfo(np.float64).max, 0], [1, 0, 0]),
    ],
)
def test_softmax_produces_expected_finite_probabilities(logits, expected):
    probabilities = ReinforceAgent._softmax(logits)
    assert np.all(np.isfinite(probabilities)) and np.all(probabilities >= 0)
    assert probabilities.sum() == pytest.approx(1, abs=1e-14)
    np.testing.assert_allclose(probabilities, expected, rtol=1e-9, atol=1e-12)


def test_softmax_is_invariant_to_constant_shift_and_preserves_order():
    logits = np.array([-1.0, 0, 2])
    probabilities = ReinforceAgent._softmax(logits)
    assert np.all(np.diff(probabilities) > 0)
    for shift in (-10000, 10000):
        np.testing.assert_allclose(
            ReinforceAgent._softmax(logits + shift), probabilities, atol=1e-14
        )


@pytest.mark.parametrize(
    "logits", [[], [[1, 2]], ["1", "2"], [1 + 2j], [np.nan], [np.inf], [-np.inf]]
)
def test_softmax_rejects_invalid_logits(logits):
    with pytest.raises(ValueError):
        ReinforceAgent._softmax(logits)


@pytest.mark.parametrize("logits, expected", [([1, 0, 2], 2), ([0, 2, 2], 1), ([0, 0, 0], 0)])
def test_greedy_action_uses_first_maximum_without_mutating_policy_or_rng(logits, expected):
    agent = ReinforceAgent(n_states=1, n_actions=3)
    agent.theta[0] = logits
    rng_before = agent.rng.bit_generator.state
    action = agent.select_action(np.int64(0))
    assert type(action) is int
    assert action == expected
    assert agent.rng.bit_generator.state == rng_before
    np.testing.assert_array_equal(agent.theta[0], logits)


def test_seeded_stochastic_actions_follow_known_distribution():
    first, second = (ReinforceAgent(n_states=1, n_actions=3, seed=19) for _ in range(2))
    logits = np.array([[0.0, log(2), log(7)]])
    for agent in (first, second):
        agent.theta[:] = logits

    draws = 6000
    first_actions = [first.select_action(0, deterministic=False) for _ in range(draws)]
    second_actions = [second.select_action(0, deterministic=False) for _ in range(draws)]
    assert first_actions == second_actions
    assert all(type(action) is int and 0 <= action < 3 for action in first_actions)
    frequencies = np.bincount(first_actions, minlength=3) / draws
    np.testing.assert_allclose(frequencies, [0.1, 0.2, 0.7], atol=0.03, rtol=0)
    for agent in (first, second):
        np.testing.assert_array_equal(agent.theta, logits)


@pytest.mark.parametrize("state", [-1, NUM_STATES, True, np.bool_(False), 1.0, "1", np.nan])
def test_action_selection_rejects_invalid_state_ids(state):
    agent = ReinforceAgent()
    for deterministic in (True, False):
        with pytest.raises(ValueError, match="State ID"):
            agent.select_action(state, deterministic=deterministic)


@pytest.mark.parametrize(
    "gamma, rewards, expected",
    [
        (0.9, [-1, 15, -1], [11.69, 14.10, -1.00]),
        (0.5, [7], [7]),
        (0.5, [2, 4, 8], [6, 8, 8]),
        (0.5, [-2, -4, -8], [-6, -8, -8]),
        (0.5, [0, 0], [0, 0]),
        (0, [-2, 3, 1], [-2, 3, 1]),
        (1, [-2, 3, 1], [2, 4, 1]),
        (0.9, [], []),
    ],
)
def test_discounted_returns_match_hand_calculation(gamma, rewards, expected):
    returns = ReinforceAgent(gamma=gamma)._compute_returns(rewards)
    assert returns.dtype == np.float64
    np.testing.assert_allclose(returns, expected, atol=1e-12)


@pytest.mark.parametrize("rewards", [1, [[3]], ["1"], [1j], [np.nan], [np.inf], [-np.inf]])
def test_discounted_returns_reject_invalid_rewards(rewards):
    with pytest.raises(ValueError, match="Rewards"):
        ReinforceAgent()._compute_returns(rewards)


def test_discounted_returns_reject_overflow():
    largest = np.finfo(np.float64).max
    with pytest.raises(FloatingPointError):
        ReinforceAgent(gamma=1)._compute_returns([largest, largest])


@pytest.mark.parametrize(
    "reward, learning_rate, expected_delta",
    [
        (8, 0.2, [-0.4, -0.4, 1.2, -0.4]),
        (8, 0.1, [-0.2, -0.2, 0.6, -0.2]),
        (-8, 0.2, [0.4, 0.4, -1.2, 0.4]),
        (0, 0.2, [0, 0, 0, 0]),
    ],
)
def test_one_step_ascent_has_expected_direction_and_learning_rate_scaling(
    reward, learning_rate, expected_delta
):
    agent = ReinforceAgent(n_states=1, learning_rate=learning_rate)
    norm = agent._update_policy([0], [2], [reward])
    np.testing.assert_allclose(agent.theta[0], expected_delta, atol=1e-14)
    assert norm == pytest.approx(sqrt(sum(delta**2 for delta in expected_delta)))


def test_outer_discount_and_repeated_states_use_the_same_nonuniform_policy():
    agent = ReinforceAgent(n_states=3, n_actions=2, gamma=0.5, learning_rate=0.2)
    initial = np.array([[0, log(3)], [log(3), 0], [1, 2]])
    agent.theta[:] = initial

    norm = agent._update_policy([0, 1, 0], [0, 1, 1], [4, -2, 8])

    # The time weights are 4, -1, and 2. Row zero uses probabilities 1/4 and
    # 3/4 for both visits, with a different selected action on the second visit.
    expected_delta = np.array([[0.5, -0.5], [0.15, -0.15], [0, 0]])
    np.testing.assert_allclose(agent.theta, initial + expected_delta, atol=1e-14)
    np.testing.assert_array_equal(agent.theta[2], initial[2])
    assert norm == pytest.approx(sqrt(2 * 0.5**2 + 2 * 0.15**2))


def test_update_norm_uses_the_represented_change_after_rounding():
    agent = ReinforceAgent(n_states=1, n_actions=2, learning_rate=1)
    agent.theta[:] = 1e16
    assert agent._update_policy([0], [1], [1]) == 0.0
    np.testing.assert_array_equal(agent.theta, [[1e16, 1e16]])


@pytest.mark.parametrize(
    "states, actions, returns",
    [
        ([], [], []), ([0, 1], [0], [1, 1]), ([0], [0], []),
        ([0, -1], [0, 0], [1, 1]), ([0, 3], [0, 0], [1, 1]),
        ([0, True], [0, 0], [1, 1]),
        ([0, 1], [0, -1], [1, 1]), ([0, 1], [0, 2], [1, 1]),
        ([0, 1], [0, 1.0], [1, 1]),
        ([0, 1], [0, 1], [1, np.nan]), ([0, 1], [0, 1], [1, np.inf]),
        ([0], [0], [[1]]),
    ],
)
def test_invalid_trajectory_leaves_existing_policy_intact(states, actions, returns):
    agent = ReinforceAgent(n_states=3, n_actions=2)
    initial = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    agent.theta[:] = initial
    with pytest.raises(ValueError):
        agent._update_policy(states, actions, returns)
    np.testing.assert_array_equal(agent.theta, initial)


def test_nonfinite_update_is_rejected_without_committing_any_rows():
    largest = np.finfo(np.float64).max
    agent = ReinforceAgent(n_states=2, n_actions=2, learning_rate=largest, gamma=1)
    initial = np.array([[0.1, 0.2], [0.3, 0.4]])
    agent.theta[:] = initial
    with pytest.raises(FloatingPointError):
        agent._update_policy([0, 1], [0, 1], [1, largest])
    np.testing.assert_array_equal(agent.theta, initial)


class ScriptedEpisodes:
    """Environment that rejects resets during episodes and steps after either ending."""

    episodes = (
        (0, ((1, 2, False, False), (2, 4, True, False))),
        (1, ((0, -2, False, False), (2, -4, False, True))),
    )

    def __init__(self):
        self.reset_count = 0
        self.done = True
        self.actions = []

    def reset(self):
        assert self.done
        state, self.transitions = self.episodes[self.reset_count]
        self.reset_count += 1
        self.steps = 0
        self.done = False
        return state, {}

    def step(self, action):
        assert not self.done
        self.actions.append(action)
        state, reward, terminated, truncated = self.transitions[self.steps]
        self.steps += 1
        self.done = terminated or truncated
        return state, reward, terminated, truncated, {"success": terminated}


def test_training_collects_full_episodes_and_updates_once_at_each_end(monkeypatch):
    env = ScriptedEpisodes()
    agent = ReinforceAgent(n_states=3, n_actions=2, gamma=0.5, learning_rate=0.1)
    planned_actions = iter([0, 1, 0, 1])
    updates = []
    expected_theta = agent.theta.copy()
    first_policy = np.array([[0.2, -0.2], [-0.1, 0.1], [0.0, 0.0]])
    update_policy = agent._update_policy

    def select_action(state, deterministic=True):
        assert deterministic is False
        np.testing.assert_allclose(agent.theta, expected_theta, atol=1e-14)
        return next(planned_actions)

    def record_update(states, actions, returns):
        assert env.done
        np.testing.assert_allclose(agent.theta, expected_theta, atol=1e-14)
        updates.append((list(states), list(actions), returns.tolist()))
        norm = update_policy(states, actions, returns)
        expected_theta[:] = agent.theta
        if len(updates) == 1:
            np.testing.assert_allclose(agent.theta, first_policy, atol=1e-14)
        else:
            assert not np.array_equal(agent.theta, first_policy)
        return norm

    monkeypatch.setattr(agent, "select_action", select_action)
    monkeypatch.setattr(agent, "_update_policy", record_update)
    history = agent.train(env, episodes=np.int64(2))

    assert env.reset_count == len(history) == len(updates) == 2
    assert env.actions == [0, 1, 0, 1]
    # The final state in each episode never gets an action or a bootstrapped value.
    assert updates == [([0, 1], [0, 1], [4, 4]), ([1, 0], [0, 1], [-4, -4])]
    assert [row["success"] for row in history] == [True, False]
    np.testing.assert_array_equal(agent.theta[2], [0, 0])


@pytest.mark.parametrize("episodes", [0, -1, 1.5, True, np.bool_(False), "2", np.nan, np.inf])
def test_train_rejects_invalid_episode_count_before_reset(episodes):
    env = ScriptedEpisodes()
    agent = ReinforceAgent(n_states=3, n_actions=2)
    with pytest.raises(ValueError, match="episodes"):
        agent.train(env, episodes=episodes)
    assert env.reset_count == 0


@pytest.mark.parametrize("run_options, expected_run_id", [({}, None), ({"run_id": "test-run"}, "test-run")])
def test_training_history_follows_shared_schema(run_options, expected_run_id):
    agent = ReinforceAgent(n_states=3, n_actions=2, seed=73)
    history = agent.train(ScriptedEpisodes(), episodes=2, **run_options)
    assert isinstance(history, list)
    assert len(history) == 2
    for index, (row, reward, success) in enumerate(zip(history, (6, -6), (True, False)), start=1):
        assert isinstance(row, dict)
        assert set(row) == {
            "algorithm", "run_id", "seed", "progress_unit", "progress_index",
            "episode_reward", "episode_steps", "success", "convergence_delta",
            "training_time_seconds", "policy_update_norm",
        }
        assert row["algorithm"] == "reinforce"
        assert row["run_id"] == expected_run_id
        assert row["seed"] == 73
        assert row["progress_unit"] == "episode"
        assert row["progress_index"] == index
        assert row["episode_reward"] == reward
        assert row["episode_steps"] == 2
        assert row["success"] is success
        assert row["convergence_delta"] is None
        assert np.isfinite(row["policy_update_norm"]) and row["policy_update_norm"] > 0
    first_time, second_time = (row["training_time_seconds"] for row in history)
    assert np.isfinite(second_time) and 0 <= first_time <= second_time


class TwoActionBandit:
    """One-step episodes with a positive reward for action 1 and a penalty for action 0."""

    def __init__(self):
        self.actions = []

    def reset(self):
        return 0, {}

    def step(self, action):
        self.actions.append(action)
        success = action == 1
        return 0, (1.0 if success else -1.0), True, False, {"success": success}


def test_independent_seeded_training_runs_are_reproducible():
    agents = [ReinforceAgent(n_states=1, n_actions=2, seed=27) for _ in range(2)]
    environments = [TwoActionBandit(), TwoActionBandit()]
    histories = [agent.train(env, episodes=16) for agent, env in zip(agents, environments)]
    assert environments[0].actions == environments[1].actions
    np.testing.assert_array_equal(agents[0].theta, agents[1].theta)
    for key in ("episode_reward", "episode_steps", "success", "policy_update_norm"):
        assert [row[key] for row in histories[0]] == [row[key] for row in histories[1]]


def test_learns_to_favor_the_rewarding_action_in_a_small_environment():
    agent = ReinforceAgent(n_states=1, n_actions=2, seed=27, learning_rate=0.1)

    def beneficial_action_probability():
        left, right = agent.theta[0]
        return 1 / (1 + np.exp(left - right))

    initial_probability = beneficial_action_probability()
    agent.train(TwoActionBandit(), episodes=48)
    learned_probability = beneficial_action_probability()
    assert initial_probability == 0.5
    assert learned_probability > 0.75
    assert agent.select_action(0) == 1


def test_short_headless_gridworld_training_smoke(monkeypatch):
    env = GridWorldEnv(render_mode=None)
    agent = ReinforceAgent()

    def unexpected_render():
        pytest.fail("Training must not render GridWorld.")

    monkeypatch.setattr(env, "render", unexpected_render)
    try:
        rows = agent.train(env, episodes=3)
        last = rows[-1]
        assert env.terminated or env.truncated
        assert last["episode_reward"] == env.cumulative_reward
        assert last["episode_steps"] == env.step_count
        assert last["success"] is env.terminated
    finally:
        env.close()

    assert len(rows) == 3
    assert all(0 < row["episode_steps"] <= MAX_STEPS for row in rows)
    assert np.all(np.isfinite(agent.theta)) and np.any(agent.theta != 0)


def test_model_round_trip_preserves_logits_dimensions_and_all_greedy_actions(tmp_path):
    agent = ReinforceAgent()
    greedy_actions = np.arange(NUM_STATES) % NUM_ACTIONS
    agent.theta[np.arange(NUM_STATES), greedy_actions] = 2.5
    path = tmp_path / "policy.npz"

    agent.save(path)

    with np.load(path, allow_pickle=False) as archive:
        assert archive["n_states"].item() == NUM_STATES
        assert archive["n_actions"].item() == NUM_ACTIONS
        assert archive["theta"].shape == (NUM_STATES, NUM_ACTIONS)
        assert archive["theta"].dtype == np.float64
        np.testing.assert_array_equal(archive["theta"], agent.theta)
    restored = ReinforceAgent(seed=99)
    restored.load(str(path))
    np.testing.assert_array_equal(restored.theta, agent.theta)
    assert [restored.select_action(state) for state in range(NUM_STATES)] == greedy_actions.tolist()


@pytest.mark.parametrize("suffix", ["", ".npy", ".npz.bak"])
def test_model_requires_explicit_npz_path_for_saving_and_loading(tmp_path, suffix):
    agent = ReinforceAgent()
    path = tmp_path / f"policy{suffix}"
    with pytest.raises(ValueError, match=r"\.npz"):
        agent.save(path)
    with pytest.raises(ValueError, match=r"\.npz"):
        agent.load(path)
    assert not list(tmp_path.iterdir())


def test_save_protects_existing_model_file(tmp_path):
    agent = ReinforceAgent(n_states=1, n_actions=2)
    path = tmp_path / "policy.npz"
    agent.save(path)
    original = path.read_bytes()
    agent.theta[0, 1] = 3
    with pytest.raises(FileExistsError):
        agent.save(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "invalid_theta",
    [
        np.zeros((2, 1)), np.array([1, 2]),
        np.array([["1", "2"]]), np.array([[1 + 2j, 0]]),
        np.array([[True, False]]), np.array([[np.nan, 0]]),
        np.array([[0, np.inf]]), np.array([[-np.inf, 0]]),
        np.array([[2**53, 2**53 + 1]], dtype=np.uint64),
    ],
)
def test_save_rejects_invalid_policy_before_creating_the_file(tmp_path, invalid_theta):
    agent = ReinforceAgent(n_states=1, n_actions=2)
    agent.theta = invalid_theta
    with pytest.raises(ValueError, match="Model theta"):
        agent.save(tmp_path / "invalid.npz")
    assert not list(tmp_path.iterdir())


def test_save_accepts_real_logits_that_convert_exactly_to_float64(tmp_path):
    agent = ReinforceAgent(n_states=1, n_actions=2)
    agent.theta = np.array([[0.125, -0.5]], dtype=np.float32)
    path = tmp_path / "policy.npz"

    agent.save(path)

    with np.load(path, allow_pickle=False) as archive:
        assert archive["theta"].dtype == np.float64
        np.testing.assert_array_equal(archive["theta"], [[0.125, -0.5]])


def test_loading_missing_file_preserves_existing_policy(tmp_path):
    agent = ReinforceAgent(n_states=1, n_actions=2)
    agent.theta[0] = [1, 2]
    with pytest.raises(FileNotFoundError):
        agent.load(tmp_path / "missing.npz")
    np.testing.assert_array_equal(agent.theta, [[1, 2]])


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("theta", None), ("n_states", None), ("n_actions", None),
        ("theta", [[0], [0]]), ("n_states", 2), ("n_actions", 3),
        ("n_states", 1.0), ("n_actions", [2]),
        ("theta", [["0", "1"]]), ("theta", [[0, 1j]]),
        ("theta", np.array([[1, 2]], dtype=object)),
        ("theta", [[np.nan, 1]]), ("theta", [[0, np.inf]]),
    ],
)
def test_loading_rejects_invalid_archive_fields_without_changing_policy(tmp_path, field, replacement):
    agent = ReinforceAgent(n_states=1, n_actions=2)
    agent.theta[0] = [1, 2]
    path = tmp_path / "invalid.npz"
    fields = {"theta": np.zeros((1, 2)), "n_states": 1, "n_actions": 2}
    if replacement is None:
        del fields[field]
    else:
        fields[field] = replacement
    np.savez(path, **fields)

    with pytest.raises(ValueError):
        agent.load(path)

    np.testing.assert_array_equal(agent.theta, [[1, 2]])


@pytest.mark.parametrize(
    "contents, expected_error",
    [(b"invalid model", ValueError), (b"PK\x03\x04corrupt zip data", BadZipFile)],
)
def test_loading_rejects_corrupt_files_without_changing_policy(tmp_path, contents, expected_error):
    agent = ReinforceAgent(n_states=1, n_actions=2)
    agent.theta[0] = [1, 2]
    path = tmp_path / "corrupt.npz"
    path.write_bytes(contents)

    with pytest.raises(expected_error):
        agent.load(path)

    np.testing.assert_array_equal(agent.theta, [[1, 2]])


def test_loading_rejects_npy_content_with_npz_filename(tmp_path):
    agent = ReinforceAgent(n_states=1, n_actions=2)
    agent.theta[0] = [1, 2]
    path = tmp_path / "array.npz"
    with path.open("wb") as model_file:
        np.save(model_file, np.zeros((1, 2)))

    with pytest.raises(ValueError, match="archive"):
        agent.load(path)

    np.testing.assert_array_equal(agent.theta, [[1, 2]])
