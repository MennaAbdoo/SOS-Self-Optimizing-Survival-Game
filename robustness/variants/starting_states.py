
"""Alternative starting-state distribution for robustness evaluation."""

import numpy as np

from config import START_POSITION, GOAL_POSITION
from environment.maps import (
    WALLS,
    HAZARDS,
    BATTERIES,
    is_walkable,
)
from environment.state_encoder import encode_state


def get_valid_start_positions():
    """Return valid alternative starting positions."""

    excluded = (
        set(WALLS)
        | set(HAZARDS)
        | set(BATTERIES)
        | {START_POSITION, GOAL_POSITION}
    )

    positions = [
        (row, col)
        for row in range(7)
        for col in range(7)
        if is_walkable((row, col))
        and (row, col) not in excluded
    ]

    if not positions:
        raise ValueError("No valid alternative starting positions.")

    return tuple(sorted(positions))


def sample_start_state(seed=None):
    """Sample an encoded initial state using the alternative distribution."""

    rng = np.random.default_rng(seed)
    positions = get_valid_start_positions()

    index = int(rng.integers(len(positions)))
    position = positions[index]

    return encode_state(*position, 0)
