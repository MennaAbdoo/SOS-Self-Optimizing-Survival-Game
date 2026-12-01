"""Tests for the MDP model (environment/mdp.py)."""

import copy

import numpy as np
import pytest

from config import (
    COLLISION_PENALTY,
    DOWN,
    GOAL_POSITION,
    GOAL_REWARD,
    HAZARD_PENALTY,
    NUM_ACTIONS,
    NUM_STATES,
    RIGHT,
    LEFT,
    UP,
    BATTERY_REWARD,
    STEP_REWARD,
)
from environment.gridworld import GridWorldEnv, transition
from environment.maps import WALLS, is_walkable
from environment.mdp import (
    build_mdp,
    get_reachable_states,
    get_start_state,
    get_terminal_states,
    expected_return,
    get_valid_states,
    is_terminal_state,
    validate_mdp,
)
from environment.state_encoder import decode_state, encode_state


@pytest.fixture(scope="module")
def P():
    return build_mdp()


# ---------------------------------------------------------------- structure
def test_state_counts(P):
    # (49 cells - 8 walls) * 8 battery masks
    assert len(get_valid_states()) == 328
    assert len(P) == 328
    assert set(P) == set(get_valid_states())


def test_every_state_defines_every_action(P):
    for state, actions in P.items():
        assert set(actions) == set(range(NUM_ACTIONS)), state


def test_transition_format_and_determinism(P):
    for actions in P.values():
        for outcomes in actions.values():
            assert len(outcomes) == 1
            prob, next_state, reward, terminated = outcomes[0]
            assert prob == 1.0
            assert isinstance(next_state, int)
            assert isinstance(terminated, bool)
            assert 0 <= next_state < NUM_STATES


def test_wall_states_are_excluded(P):
    for state in P:
        row, col, _ = decode_state(state)
        assert (row, col) not in WALLS
        assert is_walkable((row, col))

    wall_state_ids = [
        encode_state(r, c, m) for (r, c) in WALLS for m in range(8)
    ]
    assert len(wall_state_ids) == 64
    assert not set(wall_state_ids) & set(P)


def test_no_transition_enters_a_wall_state(P):
    for actions in P.values():
        for outcomes in actions.values():
            assert outcomes[0][1] in P


def test_validate_mdp_accepts_built_model(P):
    assert validate_mdp(P) is True


def test_validate_mdp_rejects_bad_models(P):
    bad = copy.deepcopy(P)
    state = get_start_state()
    bad[state][RIGHT] = [(0.5, state, -1, False)]  # probabilities sum != 1
    with pytest.raises(ValueError):
        validate_mdp(bad)

    bad = copy.deepcopy(P)
    del bad[state][UP]  # missing action
    with pytest.raises(ValueError):
        validate_mdp(bad)

    bad = copy.deepcopy(P)
    bad[state][RIGHT] = [(1.0, encode_state(0, 3, 0), -1, False)]  # wall
    with pytest.raises(ValueError):
        validate_mdp(bad)

    bad = copy.deepcopy(P)
    del bad[state]  # missing valid state
    with pytest.raises(ValueError):
        validate_mdp(bad)

    bad = copy.deepcopy(P)
    goal_state = get_terminal_states()[0]
    bad[goal_state][LEFT] = [(1.0, goal_state, -1, True)]  # reward != 0
    with pytest.raises(ValueError):
        validate_mdp(bad)


def test_build_is_repeatable():
    assert build_mdp() == build_mdp()


# ----------------------------------------------------------------- terminal
def test_terminal_states_are_absorbing_with_zero_reward(P):
    terminals = get_terminal_states()
    assert len(terminals) == 8  # one per battery mask
    for state in terminals:
        assert is_terminal_state(state)
        assert decode_state(state)[:2] == GOAL_POSITION
        for action in range(NUM_ACTIONS):
            assert P[state][action] == [(1.0, state, 0, True)]


def test_only_goal_transitions_terminate(P):
    for state, actions in P.items():
        for outcomes in actions.values():
            _, next_state, reward, terminated = outcomes[0]
            if terminated and not is_terminal_state(state):
                assert is_terminal_state(next_state)
                assert reward == GOAL_REWARD
            if not terminated:
                assert not is_terminal_state(next_state)


# ------------------------------------------------------------- game rules
def test_specific_rules_are_modelled(P):
    # Battery collection: (1,0) --DOWN--> (2,0) sets mask bit 0b010, +15
    s = encode_state(1, 0, 0)
    assert P[s][DOWN] == [(1.0, encode_state(2, 0, 0b010), BATTERY_REWARD, False)]

    # Already-collected battery behaves like a normal cell
    s = encode_state(1, 0, 0b010)
    assert P[s][DOWN] == [(1.0, encode_state(2, 0, 0b010), STEP_REWARD, False)]

    # Hazard: (1,4) --LEFT--> (1,3), -20, episode continues
    s = encode_state(1, 4, 0)
    assert P[s][LEFT] == [(1.0, encode_state(1, 3, 0), HAZARD_PENALTY, False)]

    # Boundary collision: stay in place, -5
    s = encode_state(0, 0, 0)
    assert P[s][UP] == [(1.0, s, COLLISION_PENALTY, False)]

    # Wall collision: (0,2) --RIGHT--> wall (0,3)
    s = encode_state(0, 2, 0)
    assert P[s][RIGHT] == [(1.0, s, COLLISION_PENALTY, False)]

    # Goal
    s = encode_state(6, 5, 0b001)
    assert P[s][RIGHT] == [(1.0, encode_state(6, 6, 0b001), GOAL_REWARD, True)]


def test_model_matches_environment_step(P):
    """Random play: the model must reproduce env.step() exactly."""
    rng = np.random.default_rng(0)
    env = GridWorldEnv()
    for _ in range(100):
        state, _ = env.reset()
        done = False
        while not done:
            action = int(rng.integers(NUM_ACTIONS))
            _, expected_next, expected_reward, expected_term = P[state][action][0]
            state, reward, terminated, truncated, _ = env.step(action)
            assert state == expected_next
            assert reward == expected_reward
            assert terminated == expected_term
            done = terminated or truncated
    env.close()


def test_model_matches_shared_transition_function(P):
    for state, actions in P.items():
        for action, outcomes in actions.items():
            _, next_state, reward, terminated = outcomes[0]
            assert (next_state, reward, terminated) == transition(state, action)


# -------------------------------------------------------------- reachability
def test_reachable_states(P):
    reachable = get_reachable_states(P)
    assert get_start_state() in reachable
    assert len(reachable) == 312
    assert len([s for s in reachable if is_terminal_state(s)]) == 8
    assert reachable <= set(P)
    # 16 valid states are modelled but unreachable from the start state
    assert len(set(P) - reachable) == 16


def test_reachable_requires_valid_start(P):
    with pytest.raises(ValueError):
        get_reachable_states(P, start_state=encode_state(0, 3, 0))  # wall


# --------------------------------------------------- one-step lookahead
def test_expected_return_matches_lecture_formula(P):
    """sum_{s',r} p(s',r|s,a) [r + gamma V(s')] with a deterministic p."""
    V = [0.0] * NUM_STATES
    # entering the goal: reward 100, and V(terminal) = 0 gives no future value
    s = encode_state(6, 5, 0b100)
    assert expected_return(P, V, s, RIGHT, 0.9) == GOAL_REWARD

    # ordinary step: r + gamma * V(s')
    s = encode_state(1, 0, 0b010)
    s_next = encode_state(2, 0, 0b010)
    V[s_next] = 10.0
    assert expected_return(P, V, s, DOWN, 0.9) == pytest.approx(STEP_REWARD + 0.9 * 10.0)


def test_expected_return_sums_over_stochastic_outcomes():
    """The helper must handle general p(s', r | s, a), not only one outcome."""
    toy = {0: {0: [(0.25, 1, 4.0, False), (0.75, 2, -2.0, False)]}}
    V = [0.0, 8.0, 4.0]
    expected = 0.25 * (4.0 + 0.5 * 8.0) + 0.75 * (-2.0 + 0.5 * 4.0)
    assert expected_return(toy, V, 0, 0, 0.5) == pytest.approx(expected)


def test_expected_return_with_zero_terminal_value_does_not_bootstrap(P):
    V = [123.0] * NUM_STATES          # garbage everywhere ...
    for s in get_terminal_states():
        V[s] = 0.0                      # ... except V(terminal) = 0
    for mask in range(8):
        into_goal = [(encode_state(6, 5, mask), RIGHT), (encode_state(5, 6, mask), DOWN)]
        for state, action in into_goal:
            assert expected_return(P, V, state, action, 0.9) == GOAL_REWARD
