
"""Modified battery reward for robustness evaluation."""

from config import BATTERY_REWARD
from environment.gridworld import transition
from environment.maps import BATTERIES
from environment.state_encoder import decode_state

from robustness.configs import MODIFIED_BATTERY_REWARD


def modified_reward_transition(state, action):
    """
    Apply the original transition rules with a modified battery reward.

    Only the reward for collecting a new battery changes.
    All other rewards and termination behavior remain unchanged.
    """

    next_state, reward, terminated = transition(state, action)

    _, _, old_battery_mask = decode_state(state)
    _, _, new_battery_mask = decode_state(next_state)

    collected_new_battery = (
        new_battery_mask != old_battery_mask
    )

    if collected_new_battery:
        if reward != BATTERY_REWARD:
            raise RuntimeError(
                "Unexpected reward when collecting a battery."
            )

        reward = MODIFIED_BATTERY_REWARD

    return next_state, reward, terminated
