"""Tabular Monte Carlo REINFORCE for the shared GridWorld environment."""

from __future__ import annotations

from collections.abc import Sequence
from math import fsum, hypot, isfinite
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from agents.base_agent import BaseAgent
from config import GAMMA, NUM_ACTIONS, NUM_STATES, REINFORCE_LEARNING_RATE, SEED, TRAIN_EPISODES

if TYPE_CHECKING:
    from gymnasium import Env


class ReinforceAgent(BaseAgent):
    """Learn a softmax policy with one logit per encoded state and action."""

    def __init__(
        self,
        n_states: int = NUM_STATES,
        n_actions: int = NUM_ACTIONS,
        gamma: float = GAMMA,
        seed: int = SEED,
        learning_rate: float = REINFORCE_LEARNING_RATE,
    ) -> None:
        for name, value in (("n_states", n_states), ("n_actions", n_actions)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        if isinstance(gamma, bool) or not isinstance(gamma, Real) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be a real number between 0 and 1.")
        learning_rate_error = "learning_rate must be a finite positive float64 value."
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, Real):
            raise ValueError(learning_rate_error)
        try:
            rate = float(learning_rate)
        except OverflowError as error:
            raise ValueError(learning_rate_error) from error
        if rate <= 0 or not isfinite(rate):
            raise ValueError(learning_rate_error)

        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.seed = int(seed)
        self.learning_rate = rate
        self.rng = np.random.default_rng(self.seed)
        self.theta = np.zeros((self.n_states, self.n_actions), dtype=np.float64)

    @staticmethod
    def _finite_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
        """Convert a one-dimensional sequence of real numbers to float64."""
        array = np.asarray(values)
        if array.ndim != 1 or array.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a one-dimensional array of real numbers.")
        with np.errstate(over="ignore"):
            array = array.astype(np.float64, copy=False)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite float64 values.")
        return array

    @staticmethod
    def _softmax(logits: ArrayLike) -> NDArray[np.float64]:
        """Convert finite logits to action probabilities without overflow."""
        scores = ReinforceAgent._finite_vector(logits, "Logits")
        if scores.size == 0:
            raise ValueError("Softmax requires at least one logit.")
        # A gap beyond float64 range can safely map to zero probability.
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(scores - scores.max())
            return weights / weights.sum()

    @staticmethod
    def _validate_id(value: int, size: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < size:
            raise ValueError(f"{name} must be an integer in [0, {size - 1}].")

    def select_action(self, state: int, deterministic: bool = True) -> int:
        """Pick the first maximum logit or sample from the softmax policy."""
        self._validate_id(state, self.n_states, "State ID")
        logits = self.theta[state]
        if deterministic:
            return int(np.argmax(logits))
        probabilities = self._softmax(logits)
        return int(self.rng.choice(self.n_actions, p=probabilities))

    def _compute_returns(self, rewards: ArrayLike) -> NDArray[np.float64]:
        """Compute chronological reward-to-go values from observed rewards."""
        rewards = self._finite_vector(rewards, "Rewards")
        returns = np.empty_like(rewards)
        future_return = 0.0
        with np.errstate(over="raise", invalid="raise"):
            for index in range(len(rewards) - 1, -1, -1):
                future_return = rewards[index] + self.gamma * future_return
                returns[index] = future_return
        return returns

    def _update_policy(
        self, states: Sequence[int], actions: Sequence[int], returns: ArrayLike
    ) -> float:
        """Apply one episode gradient and return the norm of the actual change."""
        returns = self._finite_vector(returns, "Returns")
        if not (len(states) == len(actions) == len(returns)) or len(returns) == 0:
            raise ValueError("Trajectory states, actions, and returns must have equal nonzero lengths.")

        gradient = np.zeros_like(self.theta)
        with np.errstate(over="raise", invalid="raise"):
            for time_step, (state, action, episode_return) in enumerate(
                zip(states, actions, returns)
            ):
                self._validate_id(state, self.n_states, "State ID")
                self._validate_id(action, self.n_actions, "Action ID")
                log_policy_gradient = -self._softmax(self.theta[state])
                log_policy_gradient[action] += 1.0
                # The outer discount weights the return from the episode start.
                weight = self.gamma ** time_step * episode_return
                gradient[state] += weight * log_policy_gradient

            updated_theta = self.theta + self.learning_rate * gradient
            # Measure the represented change after rounding in the parameter table.
            update_norm = hypot(*(updated_theta - self.theta).flat)

        if not np.all(np.isfinite(updated_theta)) or not isfinite(update_norm):
            raise FloatingPointError("Policy update would create non-finite values.")
        self.theta[:] = updated_theta
        return update_norm

    def train(
        self, env: Env[int, int], episodes: int = TRAIN_EPISODES, **kwargs: object
    ) -> list[dict[str, object]]:
        """Train on complete headless episodes and return shared training rows."""
        if isinstance(episodes, bool) or not isinstance(episodes, Integral) or episodes < 1:
            raise ValueError("episodes must be a positive integer.")
        run_id = kwargs.get("run_id")
        history: list[dict[str, object]] = []
        started_at = perf_counter()

        for episode in range(1, episodes + 1):
            state, _ = env.reset()
            states: list[int] = []
            actions: list[int] = []
            rewards: list[float] = []

            while True:
                action = self.select_action(state, deterministic=False)
                next_state, reward, terminated, truncated, info = env.step(action)
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                state = next_state
                if terminated or truncated:
                    break

            returns = self._compute_returns(rewards)
            episode_reward = fsum(rewards)
            update_norm = self._update_policy(states, actions, returns)
            history.append(
                {
                    "algorithm": "reinforce",
                    "run_id": run_id,
                    "seed": self.seed,
                    "progress_unit": "episode",
                    "progress_index": episode,
                    "episode_reward": episode_reward,
                    "episode_steps": len(actions),
                    "success": bool(info.get("success", terminated)),
                    "convergence_delta": None,
                    "training_time_seconds": perf_counter() - started_at,
                    "policy_update_norm": update_norm,
                }
            )

        return history

    def save(self, path: str | Path) -> None:
        """Save the logits and dimensions to a new, explicit .npz file."""
        model_path = Path(path)
        if model_path.suffix != ".npz":
            raise ValueError("The model path must end in .npz.")
        logits = np.asarray(self.theta)
        if logits.shape != (self.n_states, self.n_actions):
            raise ValueError("Model theta must match the policy shape.")
        stored_logits = self._finite_vector(logits.ravel(), "Model theta").reshape(logits.shape)
        # A lossy conversion could change the greedy action after reloading.
        with np.errstate(over="ignore", invalid="ignore"):
            if not np.array_equal(stored_logits.astype(logits.dtype, copy=False), logits):
                raise ValueError("Model theta must be exactly representable in float64.")

        with model_path.open("xb") as model_file:
            np.savez(
                model_file, theta=stored_logits, n_states=self.n_states, n_actions=self.n_actions
            )

    def load(self, path: str | Path) -> None:
        """Restore a validated policy table from a NumPy .npz archive."""
        model_path = Path(path)
        if model_path.suffix != ".npz":
            raise ValueError("The model path must end in .npz.")
        archive = np.load(model_path, allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise ValueError("The model must be a NumPy .npz archive.")

        with archive:
            required_fields = {"theta", "n_states", "n_actions"}
            if not required_fields.issubset(archive.files):
                raise ValueError("The model must contain theta, n_states, and n_actions.")

            for name, expected in (("n_states", self.n_states), ("n_actions", self.n_actions)):
                value = archive[name]
                if value.shape != () or value.dtype.kind not in "iu" or value.item() != expected:
                    raise ValueError(f"Model {name} must be the integer {expected}.")

            logits = archive["theta"]
            if logits.shape != (self.n_states, self.n_actions) or logits.dtype.kind not in "iuf":
                raise ValueError("Model theta must be a real numeric array matching the policy shape.")
            logits = self._finite_vector(logits.ravel(), "Model theta").reshape(logits.shape)

        self.theta[:] = logits
