"""Explicit MDP model of the S.O.S. GridWorld for dynamic programming.

The model is built from the shared deterministic ``transition`` function, so
planning algorithms and the interactive environment follow identical rules.

Model format::

    P[state][action] = [(probability, next_state, reward, terminated)]

* Only non-wall states are keys of ``P``. Wall states are invalid and are
  excluded from planning.
* Every valid state-action pair has exactly one outcome with probability 1.
* Goal states (the goal cell with any battery mask) are absorbing: every
  action keeps the state, pays zero reward and reports ``terminated=True``.
* The 100-step episode limit is an external constraint and is not part of
  the model.
"""

from collections import deque

from config import GOAL_POSITION, NUM_ACTIONS, NUM_STATES, START_POSITION
from environment.gridworld import transition
from environment.maps import is_walkable
from environment.state_encoder import decode_state, encode_state


def get_valid_states():
    """Return the sorted IDs of all non-wall states."""
    valid = []

    for state in range(NUM_STATES):
        row, col, _ = decode_state(state)

        if is_walkable((row, col)):
            valid.append(state)

    return valid


def get_terminal_states():
    """Return the sorted IDs of all goal (terminal) states."""
    return [
        state
        for state in get_valid_states()
        if decode_state(state)[:2] == GOAL_POSITION
    ]


def build_mdp():
    """Build the transition model of the S.O.S. MDP.

    Returns:
        Dictionary ``P`` where ``P[state][action]`` is a list containing the
        single tuple ``(probability, next_state, reward, terminated)``.
    """
    P = {}

    for state in get_valid_states():
        P[state] = {}

        for action in range(NUM_ACTIONS):
            next_state, reward, terminated = transition(state, action)
            P[state][action] = [
                (1.0, int(next_state), float(reward), bool(terminated))
            ]

    return P


def get_reachable_states(P=None, start=None):
    """Return the states reachable from the start state under any actions.

    Terminal states are reached but never expanded.

    Args:
        P: Transition model. Built with ``build_mdp()`` when omitted.
        start: Initial state ID. Defaults to the fixed start state with an
            empty battery mask.

    Returns:
        Set of reachable state IDs.
    """
    if P is None:
        P = build_mdp()

    if start is None:
        start = encode_state(*START_POSITION, 0)

    if start not in P:
        raise ValueError("Start state is not part of the MDP.")

    visited = {start}
    queue = deque([start])

    while queue:
        state = queue.popleft()

        if is_terminal_state(P, state):
            continue

        for outcomes in P[state].values():
            for probability, next_state, _, _ in outcomes:
                if probability > 0 and next_state not in visited:
                    visited.add(next_state)
                    queue.append(next_state)

    return visited


def is_terminal_state(P, state):
    """Return whether every action in ``state`` is an absorbing terminal."""
    return all(
        terminated and next_state == state and reward == 0
        for outcomes in P[state].values()
        for _, next_state, reward, terminated in outcomes
    )


def validate_mdp(P):
    """Check structural validity of a transition model.

    Raises:
        ValueError: If a state, action, probability or successor is invalid.

    Returns:
        ``True`` when the model is valid.
    """
    if not P:
        raise ValueError("The MDP model is empty.")

    for state, actions in P.items():
        if set(actions) != set(range(NUM_ACTIONS)):
            raise ValueError(f"State {state} must define every action.")

        for action, outcomes in actions.items():
            total = sum(probability for probability, _, _, _ in outcomes)

            if abs(total - 1.0) > 1e-9:
                raise ValueError(
                    f"Probabilities of ({state}, {action}) must sum to 1."
                )

            for _, next_state, _, _ in outcomes:
                if next_state not in P:
                    raise ValueError(
                        f"({state}, {action}) leads to an invalid state."
                    )

    return True
