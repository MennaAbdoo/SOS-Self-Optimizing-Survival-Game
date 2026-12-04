"""Unit tests for the explicit MDP model."""

import pytest

from config import (
    BATTERY_REWARD,
    COLLISION_PENALTY,
    DOWN,
    GOAL_POSITION,
    GOAL_REWARD,
    HAZARD_PENALTY,
    NUM_ACTIONS,
    NUM_STATES,
    RIGHT,
    STEP_REWARD,
    UP,
)
from environment.gridworld import transition
from environment.maps import HAZARDS, WALLS
from environment.mdp import (
    build_mdp,
    get_reachable_states,
    get_terminal_states,
    get_valid_states,
    is_terminal_state,
    validate_mdp,
)
from environment.state_encoder import decode_state, encode_state


@pytest.fixture(scope="module")
def P():
    return build_mdp()


def test_state_counts_match_environment_design(P):
    reachable = get_reachable_states(P)
    terminals = set(get_terminal_states())

    assert len(P) == 328
    assert NUM_STATES - len(P) == 64
    assert len(reachable) == 312
    assert len(reachable & terminals) == 8
    assert len(reachable - terminals) == 304
    assert len(set(P) - reachable) == 16


def test_wall_states_are_excluded(P):
    for state in range(NUM_STATES):
        row, col, _ = decode_state(state)
        assert (state in P) == ((row, col) not in WALLS)

    assert set(P) == set(get_valid_states())


def test_every_state_defines_all_actions_with_one_certain_outcome(P):
    assert validate_mdp(P)

    for actions in P.values():
        assert set(actions) == set(range(NUM_ACTIONS))

        for outcomes in actions.values():
            assert len(outcomes) == 1
            assert outcomes[0][0] == 1.0


def test_model_matches_shared_transition_function(P):
    for state, actions in P.items():
        for action, outcomes in actions.items():
            next_state, reward, terminated = transition(state, action)
            assert outcomes == [
                (1.0, next_state, float(reward), terminated)
            ]


def test_goal_states_are_absorbing_with_zero_reward(P):
    terminals = get_terminal_states()

    assert len(terminals) == 8

    for state in terminals:
        assert decode_state(state)[:2] == GOAL_POSITION
        assert is_terminal_state(P, state)

        for outcomes in P[state].values():
            assert outcomes == [(1.0, state, 0.0, True)]


def test_non_goal_states_are_not_terminal(P):
    terminals = set(get_terminal_states())

    for state in P:
        assert is_terminal_state(P, state) == (state in terminals)


def test_reward_structure(P):
    start = encode_state(0, 0, 0)

    assert P[start][RIGHT][0][2] == STEP_REWARD
    assert P[start][UP][0] == (1.0, start, float(COLLISION_PENALTY), False)

    before_goal = encode_state(6, 5, 0)
    assert P[before_goal][RIGHT][0][2] == GOAL_REWARD
    assert P[before_goal][RIGHT][0][3] is True

    above_battery = encode_state(4, 5, 0)
    _, next_state, reward, _ = P[above_battery][DOWN][0]
    assert reward == BATTERY_REWARD
    assert decode_state(next_state) == (5, 5, 1)

    already_collected = encode_state(4, 5, 1)
    assert P[already_collected][DOWN][0][2] == STEP_REWARD

    assert (6, 0) in HAZARDS
    before_hazard = encode_state(5, 0, 0)
    assert P[before_hazard][DOWN][0][2] == HAZARD_PENALTY
    assert P[before_hazard][DOWN][0][3] is False


def test_successors_are_valid_states(P):
    for actions in P.values():
        for outcomes in actions.values():
            for _, next_state, _, _ in outcomes:
                assert next_state in P


def test_reachability_rejects_invalid_start(P):
    wall_state = encode_state(*next(iter(WALLS)), 0)

    with pytest.raises(ValueError):
        get_reachable_states(P, start=wall_state)


def test_reachability_from_start_contains_start_only_with_empty_mask(P):
    reachable = get_reachable_states(P)

    assert encode_state(0, 0, 0) in reachable


def test_validate_mdp_detects_problems(P):
    with pytest.raises(ValueError):
        validate_mdp({})

    missing_action = {0: {0: [(1.0, 0, 0.0, False)]}}
    with pytest.raises(ValueError):
        validate_mdp(missing_action)

    bad_probability = {
        0: {a: [(0.5, 0, 0.0, False)] for a in range(NUM_ACTIONS)}
    }
    with pytest.raises(ValueError):
        validate_mdp(bad_probability)

    bad_successor = {
        0: {a: [(1.0, 5, 0.0, False)] for a in range(NUM_ACTIONS)}
    }
    with pytest.raises(ValueError):
        validate_mdp(bad_successor)
