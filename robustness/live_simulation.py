"""Interactive frozen-policy episode for robustness variants.

This module deliberately does not modify GridWorldEnv. It mirrors the
transition and episode-accounting rules used by robustness.evaluator.
"""

import numpy as np

from config import (
    START_POSITION,
    BATTERY_REWARD,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_STATES,
    GAMMA,
)
from environment.maps import HAZARDS
from environment.gridworld import transition
from environment.state_encoder import encode_state, decode_state
from robustness.configs import (
    ALGORITHMS,
    CONDITIONS,
    EVALUATION_SEED_BASE,
    MODIFIED_BATTERY_REWARD,
)
from robustness.variants.starting_states import sample_start_state
from robustness.variants.stochastic_dynamics import stochastic_transition
from robustness.variants.modified_rewards import modified_reward_transition

from agents.policy_iteration import PolicyIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce import ReinforceAgent


AGENT_CLASSES = {
    "policy_iteration": PolicyIterationAgent,
    "q_learning": QLearningAgent,
    "reinforce": ReinforceAgent,
}

VARIANT_LABELS = {
    "original": "Original Environment",
    "starting_states": "Alternative Starting States",
    "stochastic_dynamics": "Stochastic Dynamics",
    "modified_rewards": "Modified Rewards",
}


def load_frozen_agent(algorithm, seed, model_path):
    """Load a saved agent. No training or parameter updates are performed."""
    if algorithm not in AGENT_CLASSES:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if not 0 <= int(seed):
        raise ValueError("Seed must be nonnegative.")

    agent = AGENT_CLASSES[algorithm](
        n_states=NUM_STATES,
        n_actions=NUM_ACTIONS,
        gamma=GAMMA,
        seed=int(seed),
    )
    agent.load(model_path)
    return agent


class LiveRobustnessEpisode:
    """One interactive episode driven by a deterministic frozen policy."""

    def __init__(
        self,
        agent,
        algorithm,
        training_seed,
        condition="original",
        render_fps=8,
    ):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        if condition not in CONDITIONS:
            raise ValueError(f"Unsupported condition: {condition}")
        if render_fps <= 0:
            raise ValueError("Render FPS must be positive.")

        self.agent = agent
        self.algorithm = algorithm
        self.training_seed = int(training_seed)
        self.condition = condition
        self.battery_reward = (MODIFIED_BATTERY_REWARD
                               if condition == "modified_rewards" else BATTERY_REWARD)
        self.variant_name = VARIANT_LABELS[condition]
        self.algorithm_name = algorithm.replace("_", " ").title()
        self.render_fps = int(render_fps)

        self.algorithm_index = ALGORITHMS.index(algorithm)
        self.condition_index = CONDITIONS.index(condition)
        self.reset()

    def _make_rng(self):
        sequence = np.random.SeedSequence([
            EVALUATION_SEED_BASE,
            self.algorithm_index,
            self.training_seed,
            self.condition_index,
            1,  # Interactive episode number.
        ])
        return np.random.default_rng(sequence)

    def reset(self):
        """Restart the same reproducible episode from its original seed."""
        self.rng = self._make_rng()

        if self.condition == "starting_states":
            self.state = sample_start_state(
                seed=int(self.rng.integers(0, 2**32))
            )
        else:
            self.state = encode_state(*START_POSITION, 0)

        row, col, _ = decode_state(self.state)
        self.start_position = (row, col)

        self.step_count = 0
        self.cumulative_reward = 0.0
        self.hazard_encounters = 0
        self.batteries_collected = 0
        self.terminated = False
        self.truncated = False
        self.last_reward = 0.0
        self.last_intended_action = None
        self.last_actual_action = None
        self.last_info = {}
        return self.state

    @property
    def done(self):
        return self.terminated or self.truncated

    def step(self):
        """Apply one frozen-policy action and one selected environment transition."""
        if self.done:
            return self.state, 0.0, self.terminated, self.truncated, self.last_info

        action = self.agent.select_action(
            self.state,
            deterministic=True,
        )
        if not isinstance(action, (int, np.integer)):
            raise TypeError(f"Invalid action type: {type(action)}")
        action = int(action)
        if not 0 <= action < NUM_ACTIONS:
            raise ValueError(f"Agent returned invalid action: {action}")

        old_state = self.state
        _, _, old_mask = decode_state(old_state)

        if self.condition == "stochastic_dynamics":
            next_state, reward, terminated, actual_action = (
                stochastic_transition(old_state, action, self.rng)
            )
        elif self.condition == "modified_rewards":
            next_state, reward, terminated = modified_reward_transition(
                old_state, action
            )
            actual_action = action
        else:
            next_state, reward, terminated = transition(old_state, action)
            actual_action = action

        old_row, old_col, _ = decode_state(old_state)
        new_row, new_col, new_mask = decode_state(next_state)

        self.batteries_collected += (
            int(new_mask).bit_count() - int(old_mask).bit_count()
        )

        old_position = (old_row, old_col)
        new_position = (new_row, new_col)
        if new_position != old_position and new_position in HAZARDS:
            self.hazard_encounters += 1

        self.state = next_state
        self.last_reward = float(reward)
        self.last_intended_action = action
        self.last_actual_action = int(actual_action)
        self.step_count += 1
        self.cumulative_reward += float(reward)
        self.terminated = bool(terminated)

        if not self.terminated and self.step_count >= MAX_STEPS:
            self.truncated = True

        self.last_info = {
            "position": new_position,
            "battery_mask": int(new_mask),
            "batteries_collected": self.batteries_collected,
            "step_count": self.step_count,
            "cumulative_reward": self.cumulative_reward,
            "hazard_encounters": self.hazard_encounters,
            "success": self.terminated,
            "intended_action": action,
            "actual_action": int(actual_action),
        }

        return (
            self.state,
            float(reward),
            self.terminated,
            self.truncated,
            self.last_info,
        )
