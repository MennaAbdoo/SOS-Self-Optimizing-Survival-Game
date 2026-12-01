"""MDP model of the S.O.S. GridWorld, used by the planning (DP) agent.

Notation follows Lecture 6 (Dynamic Programming). The game is a finite,
deterministic, discounted MDP  M = (S, A, p, R, gamma):

    S      : encoded states  s = (row, col, battery_mask)  ->  integer ID
    A      : {LEFT, DOWN, RIGHT, UP} = {0, 1, 2, 3}
    p      : p(s', r | s, a), the probability of moving to s' and receiving r
             when action a is taken in state s. The game is deterministic, so
             exactly one (s', r) pair has probability 1 for every (s, a).
    gamma  : discount factor (config.GAMMA)

The model is *not* re-implemented here. It is obtained by calling the shared
`environment.gridworld.transition` function, so the model used for planning
and the game used for play/evaluation can never disagree.

Model format (see docs/interfaces.md, section 4). Every list entry is one
outcome (s', r) of p(s', r | s, a):

    P[state][action] = [(probability, next_state, reward, terminated)]

Conventions:
    * Wall states (robot standing on a wall cell) are invalid and are NOT keys
      of P. This is how they are excluded from planning.
    * Goal states (any battery mask at GOAL_POSITION) are terminal and
      absorbing: every action loops back to the same state with reward 0 and
      terminated=True. As in the lecture, V(terminal) = 0, so a transition
      into a goal state receives r + gamma * 0 and nothing is bootstrapped.
    * The 100-step time limit is an external truncation rule of the
      environment. It is not part of the MDP (P has no time component).
"""

from collections import deque

from config import (
    GOAL_POSITION,
    GRID_SIZE,
    NUM_ACTIONS,
    START_POSITION,
)
from environment.gridworld import transition
from environment.maps import is_walkable
from environment.state_encoder import NUM_MASKS, decode_state, encode_state

# Tolerance used when checking that outcome probabilities sum to 1.
_PROB_TOL = 1e-9


# --------------------------------------------------------------------------
# State-set helpers
# --------------------------------------------------------------------------
def get_valid_states():
    """Return the sorted list of valid state IDs (every non-wall cell x mask).

    Wall cells can never be occupied, so all 8 mask-variants of each wall
    cell are excluded. With the default map: (49 - 8 walls) * 8 = 328 states.
    """
    valid = []
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if not is_walkable((row, col)):
                continue
            for mask in range(NUM_MASKS):
                valid.append(encode_state(row, col, mask))
    return valid


def is_terminal_state(state):
    """True if `state` is a goal (terminal, absorbing) state."""
    row, col, _ = decode_state(state)
    return (row, col) == GOAL_POSITION


def get_terminal_states():
    """Return the sorted list of terminal (goal) state IDs, one per mask."""
    return [s for s in get_valid_states() if is_terminal_state(s)]


def get_start_state():
    """Encoded initial state: start cell with no battery collected."""
    return encode_state(*START_POSITION, 0)


# --------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------
def build_mdp():
    """Build the full transition model of the game.

    Returns:
        dict: P[state][action] = [(probability, next_state, reward, terminated)]
              for every valid (non-wall) state and every action.
              Probabilities are 1.0 because the game is deterministic.
    """
    P = {}
    for state in get_valid_states():
        P[state] = {}
        for action in range(NUM_ACTIONS):
            # Single source of truth for the game dynamics.
            next_state, reward, terminated = transition(state, action)
            P[state][action] = [
                (1.0, int(next_state), reward, bool(terminated))
            ]
    return P


def get_reachable_states(P, start_state=None):
    """States reachable from the start state when following the model P.

    Breadth-first search over P. Terminal states are included but not
    expanded (the episode ends there). Returns a set of state IDs.
    """
    if start_state is None:
        start_state = get_start_state()
    if start_state not in P:
        raise ValueError("Start state is not part of the model.")

    visited = {start_state}
    queue = deque([start_state])
    while queue:
        state = queue.popleft()
        if is_terminal_state(state):
            continue
        for action in range(NUM_ACTIONS):
            for _, next_state, _, _ in P[state][action]:
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append(next_state)
    return visited


# --------------------------------------------------------------------------
# One-step lookahead used by policy evaluation and policy improvement
# --------------------------------------------------------------------------
def expected_return(P, V, state, action, gamma):
    """Return  sum_{s', r} p(s', r | s, a) * [ r + gamma * V(s') ].

    This is the expression that appears in both Bellman updates of Lecture 6:
    policy evaluation uses it with a = pi(s), and policy improvement takes the
    argmax of it over all actions a. `V` may be a list or a NumPy array indexed
    by state ID. Terminal states must hold V = 0, which is what prevents any
    bootstrapping after the goal is reached.
    """
    total = 0.0
    for probability, next_state, reward, _terminated in P[state][action]:
        total += probability * (reward + gamma * V[next_state])
    return total


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def validate_mdp(P):
    """Check that P is a well-formed MDP model. Returns True or raises.

    Checks:
      * keys are exactly the valid (non-wall) states
      * every state defines every action
      * outcome probabilities are in [0, 1] and sum to 1 per (s, a)
      * every next state is itself a state of the model
      * terminated=True only ever leads to a goal state
      * goal states are absorbing with zero reward
    """
    expected_states = set(get_valid_states())
    if set(P.keys()) != expected_states:
        raise ValueError("Model states differ from the valid state set.")

    for state, actions in P.items():
        if set(actions.keys()) != set(range(NUM_ACTIONS)):
            raise ValueError(f"State {state} must define every action.")

        for action, outcomes in actions.items():
            if not outcomes:
                raise ValueError(f"No outcomes for ({state}, {action}).")

            total = sum(p for p, _, _, _ in outcomes)
            if abs(total - 1.0) > _PROB_TOL:
                raise ValueError(
                    f"Probabilities of ({state}, {action}) sum to {total}."
                )

            for p, s_next, _, term in outcomes:
                if not 0.0 <= p <= 1.0:
                    raise ValueError("Probability outside [0, 1].")
                if s_next not in P:
                    raise ValueError(
                        f"({state}, {action}) leads to invalid state {s_next}."
                    )
                if term and not is_terminal_state(s_next):
                    raise ValueError(
                        "terminated=True must lead to a goal state."
                    )

            if is_terminal_state(state):
                if outcomes != [(1.0, state, 0, True)]:
                    raise ValueError(
                        f"Terminal state {state} must be absorbing "
                        "with zero reward."
                    )

    return True
