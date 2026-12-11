
"""Stochastic transition dynamics for robustness evaluation."""

import numpy as np

from config import LEFT, DOWN, RIGHT, UP
from environment.gridworld import transition

from robustness.configs import (
    INTENDED_ACTION_PROBABILITY,
    PERPENDICULAR_ACTION_PROBABILITY,
)


PERPENDICULAR_ACTIONS = {
    LEFT: (UP, DOWN),
    RIGHT: (UP, DOWN),
    DOWN: (LEFT, RIGHT),
    UP: (LEFT, RIGHT),
}


def stochastic_transition(state, action, rng):
    """
    Execute an intended action under stochastic transition dynamics.

    The intended action is executed with probability 0.80.
    Each perpendicular action is executed with probability 0.10.

    Returns:
        next_state, reward, terminated, actual_action
    """

    if action not in PERPENDICULAR_ACTIONS:
        raise ValueError(f"Invalid action: {action}")

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    probabilities = [
        INTENDED_ACTION_PROBABILITY,
        PERPENDICULAR_ACTION_PROBABILITY,
        PERPENDICULAR_ACTION_PROBABILITY,
    ]

    if not np.isclose(sum(probabilities), 1.0):
        raise ValueError("Transition probabilities must sum to 1.")

    possible_actions = (
        action,
        *PERPENDICULAR_ACTIONS[action],
    )

    actual_action = int(
        rng.choice(possible_actions, p=probabilities)
    )

    next_state, reward, terminated = transition(
        state,
        actual_action,
    )

    return next_state, reward, terminated, actual_action
