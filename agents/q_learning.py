"""Tabular Q-Learning agent implemented from scratch for the S.O.S. GridWorld."""

from numbers import Integral, Real
from pathlib import Path
import time

import numpy as np

from agents.base_agent import BaseAgent
from config import (
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    NUM_ACTIONS,
    NUM_STATES,
    Q_LEARNING_RATE,
    SEED,
    TRAIN_EPISODES,
)


class QLearningAgent(BaseAgent):
    """Off-policy Temporal-Difference (TD) Q-Learning agent.

    Learns an action-value table ``Q(s, a)`` through direct interaction with
    the shared ``GridWorldEnv`` using one-step TD updates and an
    epsilon-greedy exploration policy with per-episode exponential decay.
    """

    ALGORITHM_ID = "q_learning"

    def __init__(
        self,
        n_states=NUM_STATES,
        n_actions=NUM_ACTIONS,
        gamma=GAMMA,
        seed=SEED,
        learning_rate=Q_LEARNING_RATE,
        epsilon_start=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
    ):
        """Initialize the Q-Learning agent and its tabular Q-values.

        Args:
            n_states: Total number of discrete encoded states.
            n_actions: Total number of discrete actions.
            gamma: Discount factor in [0, 1].
            seed: Random seed used to initialize the agent RNG once per run.
            learning_rate: Step size alpha in (0, 1].
            epsilon_start: Initial exploration probability in [0, 1].
            epsilon_min: Minimum exploration probability in [0, epsilon_start].
            epsilon_decay: Multiplicative per-episode decay factor in (0, 1].
        """
        self._validate_hyperparameters(
            n_states=n_states,
            n_actions=n_actions,
            gamma=gamma,
            learning_rate=learning_rate,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
        )

        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.seed = seed

        self.learning_rate = float(learning_rate)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon = float(epsilon_start)

        self.rng = np.random.default_rng(self.seed)
        self.q_table = np.zeros(
            (self.n_states, self.n_actions), dtype=np.float64
        )

    @staticmethod
    def _validate_hyperparameters(
        *,
        n_states,
        n_actions,
        gamma,
        learning_rate,
        epsilon_start,
        epsilon_min,
        epsilon_decay,
    ):
        """Validate constructor arguments."""
        if (
            not isinstance(n_states, Integral)
            or isinstance(n_states, bool)
            or n_states <= 0
        ):
            raise ValueError("n_states must be a positive integer.")

        if (
            not isinstance(n_actions, Integral)
            or isinstance(n_actions, bool)
            or n_actions <= 0
        ):
            raise ValueError("n_actions must be a positive integer.")

        if (
            not isinstance(gamma, Real)
            or isinstance(gamma, bool)
            or not (0.0 <= float(gamma) <= 1.0)
        ):
            raise ValueError("gamma must be in [0, 1].")

        if (
            not isinstance(learning_rate, Real)
            or isinstance(learning_rate, bool)
            or not (0.0 < float(learning_rate) <= 1.0)
        ):
            raise ValueError("learning_rate must be in (0, 1].")

        if (
            not isinstance(epsilon_start, Real)
            or isinstance(epsilon_start, bool)
            or not (0.0 <= float(epsilon_start) <= 1.0)
        ):
            raise ValueError("epsilon_start must be in [0, 1].")

        if (
            not isinstance(epsilon_min, Real)
            or isinstance(epsilon_min, bool)
            or not (0.0 <= float(epsilon_min) <= float(epsilon_start))
        ):
            raise ValueError("epsilon_min must be in [0, epsilon_start].")

        if (
            not isinstance(epsilon_decay, Real)
            or isinstance(epsilon_decay, bool)
            or not (0.0 < float(epsilon_decay) <= 1.0)
        ):
            raise ValueError("epsilon_decay must be in (0, 1].")

    def _validate_state(self, state):
        """Validate that an encoded state ID is within bounds."""
        if (
            not isinstance(state, Integral)
            or isinstance(state, bool)
            or not (0 <= int(state) < self.n_states)
        ):
            raise ValueError(
                f"State must be an integer in [0, {self.n_states - 1}], "
                f"got {state!r}."
            )
        return int(state)

    def _validate_action(self, action):
        """Validate that an action ID is within bounds."""
        if (
            not isinstance(action, Integral)
            or isinstance(action, bool)
            or not (0 <= int(action) < self.n_actions)
        ):
            raise ValueError(
                f"Action must be an integer in [0, {self.n_actions - 1}], "
                f"got {action!r}."
            )
        return int(action)

    def select_action(self, state, deterministic=True):
        """Select an action using greedy or epsilon-greedy policy.

        Greedy ties are resolved deterministically using the smallest action
        ID (``np.argmax`` behavior). This method never updates learned
        parameters or epsilon.

        Args:
            state: Integer state ID in ``[0, n_states - 1]``.
            deterministic: If ``True``, select the greedy action; otherwise
                use epsilon-greedy exploration with the current ``epsilon``.

        Returns:
            Integer action ID in ``[0, n_actions - 1]``.
        """
        state_idx = self._validate_state(state)

        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))

        return int(np.argmax(self.q_table[state_idx]))

    def update(self, state, action, reward, next_state, terminated):
        """Apply a single off-policy Q-Learning TD(0) update.

        True terminal transitions (``terminated=True``) do not bootstrap
        future action values. External time-limit truncations
        (``terminated=False``) bootstrap using ``max_a' Q(s', a')``.

        Args:
            state: Current encoded state ID.
            action: Action ID taken in ``state``.
            reward: Immediate scalar reward observed.
            next_state: Resulting encoded state ID.
            terminated: Whether the transition reached a true terminal state.

        Returns:
            Tuple ``(td_error, abs_q_delta)`` as Python floats.
        """
        state_idx = self._validate_state(state)
        action_idx = self._validate_action(action)
        next_state_idx = self._validate_state(next_state)

        if terminated:
            best_next_q = 0.0
        else:
            best_next_q = float(np.max(self.q_table[next_state_idx]))

        td_target = float(reward) + self.gamma * best_next_q
        current_q = float(self.q_table[state_idx, action_idx])
        td_error = td_target - current_q
        q_delta = self.learning_rate * td_error

        self.q_table[state_idx, action_idx] = current_q + q_delta

        return float(td_error), float(abs(q_delta))

    def decay_epsilon(self):
        """Decay exploration rate once after a completed training episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def train(self, env, episodes=TRAIN_EPISODES, run_id=None, **kwargs):
        """Train the Q-Learning agent through interaction with ``env``.

        Args:
            env: Shared ``GridWorldEnv`` instance (must use
                ``render_mode=None`` during training).
            episodes: Number of training episodes to run.
            run_id: Optional experiment identifier recorded in training logs.
            **kwargs: Unused extra keyword arguments accepted for interface
                compatibility.

        Returns:
            List of dictionaries conforming to the shared training log schema.
        """
        if (
            not isinstance(episodes, Integral)
            or isinstance(episodes, bool)
            or episodes <= 0
        ):
            raise ValueError("episodes must be a positive integer.")

        if hasattr(env, "observation_space") and hasattr(
            env.observation_space, "n"
        ):
            if env.observation_space.n != self.n_states:
                raise ValueError(
                    "Environment observation space size does not match "
                    f"agent n_states ({env.observation_space.n} != "
                    f"{self.n_states})."
                )

        if hasattr(env, "action_space") and hasattr(env.action_space, "n"):
            if env.action_space.n != self.n_actions:
                raise ValueError(
                    "Environment action space size does not match "
                    f"agent n_actions ({env.action_space.n} != "
                    f"{self.n_actions})."
                )

        training_logs = []
        start_time = time.perf_counter()

        for episode_idx in range(1, int(episodes) + 1):
            reset_seed = self.seed if episode_idx == 1 else None
            state, _ = env.reset(seed=reset_seed)

            episode_epsilon = float(self.epsilon)
            episode_reward = 0.0
            episode_steps = 0
            sum_abs_td_error = 0.0
            max_abs_q_delta = 0.0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = self.select_action(state, deterministic=False)
                next_state, reward, terminated, truncated, _ = env.step(action)

                td_error, abs_q_delta = self.update(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    terminated=terminated,
                )

                state = next_state
                episode_reward += float(reward)
                episode_steps += 1
                sum_abs_td_error += abs(td_error)
                if abs_q_delta > max_abs_q_delta:
                    max_abs_q_delta = abs_q_delta

            # Decay epsilon once after each training episode.
            self.decay_epsilon()

            mean_abs_td_error = (
                sum_abs_td_error / episode_steps if episode_steps > 0 else 0.0
            )
            elapsed_seconds = time.perf_counter() - start_time

            training_logs.append(
                {
                    "algorithm": self.ALGORITHM_ID,
                    "run_id": run_id,
                    "seed": self.seed,
                    "progress_unit": "episode",
                    "progress_index": episode_idx,
                    "episode_reward": episode_reward,
                    "episode_steps": episode_steps,
                    "success": bool(terminated),
                    "convergence_delta": float(max_abs_q_delta),
                    "training_time_seconds": float(elapsed_seconds),
                    "evaluation_sweeps": None,
                    "policy_stable": None,
                    "epsilon": episode_epsilon,
                    "mean_abs_td_error": float(mean_abs_td_error),
                    "policy_update_norm": None,
                }
            )

        return training_logs

    def get_value_function(self):
        """Return the greedy state-value estimate ``V(s) = max_a Q(s, a)``."""
        return np.max(self.q_table, axis=1)

    def get_greedy_policy(self):
        """Return the greedy action ID for every encoded state."""
        return np.argmax(self.q_table, axis=1).astype(np.int64)

    def save(self, path):
        """Save the learned Q-table and scalar metadata in ``.npz`` format.

        Args:
            path: Target file path (typically ending in ``.npz``).
        """
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            target_path,
            q_table=self.q_table,
            n_states=np.int64(self.n_states),
            n_actions=np.int64(self.n_actions),
            gamma=np.float64(self.gamma),
            learning_rate=np.float64(self.learning_rate),
            epsilon_start=np.float64(self.epsilon_start),
            epsilon_min=np.float64(self.epsilon_min),
            epsilon_decay=np.float64(self.epsilon_decay),
            epsilon=np.float64(self.epsilon),
        )

    def load(self, path):
        """Load a saved Q-table from ``.npz`` format after validating shape.

        Args:
            path: Path to an existing ``.npz`` model file.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the archive is missing ``q_table``, has mismatched
                dimensions, or contains non-finite values.
        """
        source_path = Path(path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Model file not found: {source_path}")

        with np.load(source_path, allow_pickle=False) as data:
            if "q_table" not in data.files:
                raise ValueError(
                    "Invalid Q-Learning model file: missing 'q_table' array."
                )

            q_table = np.asarray(data["q_table"], dtype=np.float64)

            expected_shape = (self.n_states, self.n_actions)
            if q_table.ndim != 2 or q_table.shape != expected_shape:
                raise ValueError(
                    "Q-table shape mismatch: expected "
                    f"{expected_shape}, got {q_table.shape}."
                )

            if not np.all(np.isfinite(q_table)):
                raise ValueError(
                    "Invalid Q-Learning model file: Q-table contains "
                    "non-finite values."
                )

            self.q_table = q_table.copy()

            if "epsilon" in data.files:
                loaded_epsilon = float(np.asarray(data["epsilon"]).item())
                if 0.0 <= loaded_epsilon <= 1.0:
                    self.epsilon = loaded_epsilon
