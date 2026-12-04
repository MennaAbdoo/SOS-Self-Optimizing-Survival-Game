"""Policy Iteration agent (dynamic programming) for the S.O.S. GridWorld.

Policy Iteration is model-based: it plans on the explicit MDP model returned
by ``environment.mdp.build_mdp`` instead of learning from interaction.

Each policy iteration has two phases.

1. Policy evaluation, repeated synchronous sweeps of the Bellman expectation
   update until the largest value change drops below ``theta``::

       V'(s) = sum_a pi(a|s) sum_{s',r} p(s',r|s,a) [r + gamma * V(s')]
       delta = max_s |V'(s) - V(s)|

2. Policy improvement, a greedy policy with respect to the evaluated values::

       pi'(s) = argmax_a sum_{s',r} p(s',r|s,a) [r + gamma * V(s')]

The algorithm stops when the improved policy equals the evaluated policy.
Terminal (goal) states have value zero and never bootstrap future value.
"""

from collections import namedtuple
from numbers import Integral, Real
from pathlib import Path
import time

import numpy as np

from agents.base_agent import BaseAgent
from config import (
    GAMMA,
    MAX_STEPS,
    NUM_ACTIONS,
    NUM_STATES,
    PI_MAX_EVAL_SWEEPS,
    PI_MAX_POLICY_ITERATIONS,
    PI_THETA,
    SEED,
    START_POSITION,
)
from environment.mdp import build_mdp, validate_mdp
from environment.state_encoder import encode_state

# Action values closer than this are treated as equal when improving the
# policy. It is far above the evaluation error (about theta * gamma /
# (1 - gamma)) and far below any real difference between action values, so
# numerical noise cannot make the policy oscillate between tied actions.
TIE_TOLERANCE = 1e-6

CompiledModel = namedtuple(
    "CompiledModel",
    ["flat_index", "probability", "next_state", "reward", "not_done",
     "valid_mask"],
)


class PolicyIterationAgent(BaseAgent):
    """Dynamic-programming agent that computes an optimal policy by planning."""

    ALGORITHM_ID = "policy_iteration"

    def __init__(
        self,
        n_states=NUM_STATES,
        n_actions=NUM_ACTIONS,
        gamma=GAMMA,
        seed=SEED,
        theta=PI_THETA,
        max_eval_sweeps=PI_MAX_EVAL_SWEEPS,
        max_policy_iterations=PI_MAX_POLICY_ITERATIONS,
    ):
        """Initialize the agent with a uniform random policy.

        Args:
            n_states: Total number of discrete encoded states.
            n_actions: Total number of discrete actions.
            gamma: Discount factor in [0, 1).
            seed: Seed of the agent RNG (used for stochastic action sampling).
            theta: Convergence tolerance of policy evaluation (> 0).
            max_eval_sweeps: Maximum evaluation sweeps per iteration.
            max_policy_iterations: Maximum number of policy iterations.
        """
        self._validate_hyperparameters(
            n_states=n_states,
            n_actions=n_actions,
            gamma=gamma,
            theta=theta,
            max_eval_sweeps=max_eval_sweeps,
            max_policy_iterations=max_policy_iterations,
        )

        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.seed = seed
        self.theta = float(theta)
        self.max_eval_sweeps = int(max_eval_sweeps)
        self.max_policy_iterations = int(max_policy_iterations)

        self.rng = np.random.default_rng(self.seed)
        self._reset_parameters()

    @staticmethod
    def _validate_hyperparameters(
        *,
        n_states,
        n_actions,
        gamma,
        theta,
        max_eval_sweeps,
        max_policy_iterations,
    ):
        """Validate constructor arguments."""
        for name, value in (
            ("n_states", n_states),
            ("n_actions", n_actions),
            ("max_eval_sweeps", max_eval_sweeps),
            ("max_policy_iterations", max_policy_iterations),
        ):
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if (
            not isinstance(gamma, Real)
            or isinstance(gamma, bool)
            or not (0.0 <= float(gamma) < 1.0)
        ):
            raise ValueError("gamma must be in [0, 1).")

        if (
            not isinstance(theta, Real)
            or isinstance(theta, bool)
            or not float(theta) > 0.0
            or not np.isfinite(float(theta))
        ):
            raise ValueError("theta must be a positive finite number.")

    def _reset_parameters(self):
        """Restore the initial uniform policy and zero value estimates."""
        self.policy = np.full(
            (self.n_states, self.n_actions),
            1.0 / self.n_actions,
            dtype=np.float64,
        )
        self.values = np.zeros(self.n_states, dtype=np.float64)
        self.q_values = np.zeros(
            (self.n_states, self.n_actions), dtype=np.float64
        )
        self.valid_mask = np.ones(self.n_states, dtype=bool)
        self.converged = False
        self.iterations = 0
        self.total_sweeps = 0

    def _validate_state(self, state):
        """Validate an encoded state ID and reject invalid (wall) states."""
        if (
            not isinstance(state, Integral)
            or isinstance(state, bool)
            or not (0 <= int(state) < self.n_states)
        ):
            raise ValueError(
                f"State must be an integer in [0, {self.n_states - 1}], "
                f"got {state!r}."
            )

        if not self.valid_mask[int(state)]:
            raise ValueError(f"State {int(state)} is invalid (wall state).")

        return int(state)

    # ------------------------------------------------------------------
    # Model compilation
    # ------------------------------------------------------------------
    def compile_model(self, P):
        """Convert a transition dictionary into flat arrays for fast sweeps.

        Args:
            P: Mapping ``P[state][action] = [(prob, next_state, reward,
                terminated), ...]`` as returned by ``build_mdp``.

        Returns:
            ``CompiledModel`` holding one array entry per transition outcome.

        Raises:
            ValueError: If the model is empty or contains out-of-range states,
                actions, successors or non-positive-sum probabilities.
        """
        if not P:
            raise ValueError("The MDP model is empty.")

        flat_index, probability = [], []
        next_state, reward, not_done = [], [], []
        valid_mask = np.zeros(self.n_states, dtype=bool)

        for state, actions in P.items():
            if not (0 <= state < self.n_states):
                raise ValueError(f"State {state} is outside the state space.")

            valid_mask[state] = True

            if set(actions) != set(range(self.n_actions)):
                raise ValueError(f"State {state} must define every action.")

            for action, outcomes in actions.items():
                total = sum(outcome[0] for outcome in outcomes)

                if abs(total - 1.0) > 1e-9:
                    raise ValueError(
                        f"Probabilities of ({state}, {action}) must sum to 1."
                    )

                for prob, successor, r, done in outcomes:
                    if successor not in P:
                        raise ValueError(
                            f"({state}, {action}) leads to an invalid state."
                        )

                    flat_index.append(state * self.n_actions + action)
                    probability.append(prob)
                    next_state.append(successor)
                    reward.append(r)
                    not_done.append(0.0 if done else 1.0)

        return CompiledModel(
            flat_index=np.asarray(flat_index, dtype=np.int64),
            probability=np.asarray(probability, dtype=np.float64),
            next_state=np.asarray(next_state, dtype=np.int64),
            reward=np.asarray(reward, dtype=np.float64),
            not_done=np.asarray(not_done, dtype=np.float64),
            valid_mask=valid_mask,
        )

    def _action_values(self, model, values):
        """One-step lookahead ``q(s, a)`` for every state-action pair."""
        contributions = model.probability * (
            model.reward
            + self.gamma * model.not_done * values[model.next_state]
        )
        flat_q = np.bincount(
            model.flat_index,
            weights=contributions,
            minlength=self.n_states * self.n_actions,
        )

        return flat_q.reshape(self.n_states, self.n_actions)

    # ------------------------------------------------------------------
    # Policy evaluation and improvement
    # ------------------------------------------------------------------
    def evaluate_policy(self, model, policy, values=None):
        """Iterative policy evaluation with synchronous sweeps.

        Args:
            model: Output of ``compile_model``.
            policy: Array ``(n_states, n_actions)`` of action probabilities.
            values: Optional initial value estimates (zeros by default).

        Returns:
            Tuple ``(values, sweeps, residual)`` with the evaluated values,
            the number of sweeps performed and the largest value change of
            the final sweep.
        """
        if values is None:
            values = np.zeros(self.n_states, dtype=np.float64)

        values = np.array(values, dtype=np.float64)
        values[~model.valid_mask] = 0.0
        residual = np.inf
        sweeps = 0

        while sweeps < self.max_eval_sweeps:
            q_values = self._action_values(model, values)
            new_values = np.sum(policy * q_values, axis=1)
            new_values[~model.valid_mask] = 0.0

            residual = float(np.max(np.abs(new_values - values)))
            values = new_values
            sweeps += 1

            if residual < self.theta:
                break

        return values, sweeps, residual

    def improve_policy(self, model, values):
        """Greedy policy improvement with deterministic tie-breaking.

        Among actions whose value is within ``TIE_TOLERANCE`` of the best, the
        smallest action ID is selected.

        Returns:
            Tuple ``(policy, q_values)`` where ``policy`` is one-hot for valid
            states and all zeros for invalid (wall) states.
        """
        q_values = self._action_values(model, values)
        best = np.max(q_values, axis=1, keepdims=True)
        near_best = q_values >= best - TIE_TOLERANCE
        chosen = np.argmax(near_best, axis=1)

        policy = np.zeros_like(self.policy)
        rows = np.flatnonzero(model.valid_mask)
        policy[rows, chosen[rows]] = 1.0
        q_values = np.where(model.valid_mask[:, None], q_values, 0.0)

        return policy, q_values

    # ------------------------------------------------------------------
    # Planning loop
    # ------------------------------------------------------------------
    def _rollout(self, P, start_state):
        """Follow the current greedy policy through the model.

        Returns:
            Tuple ``(total_reward, steps, reached_terminal)`` obtained within
            ``MAX_STEPS`` attempted actions.
        """
        state = start_state
        total_reward = 0.0
        steps = 0
        terminated = False

        while steps < MAX_STEPS and not terminated:
            action = int(np.argmax(self.policy[state]))
            outcome = max(P[state][action], key=lambda item: item[0])
            _, state, reward, terminated = outcome
            total_reward += float(reward)
            steps += 1

        return total_reward, steps, bool(terminated)

    def plan(self, P, run_id=None, start_state=None):
        """Run Policy Iteration on a transition model.

        Starts from the uniform random policy and zero values, then alternates
        evaluation and improvement until the policy is stable.

        Args:
            P: Transition model in ``build_mdp`` format.
            run_id: Optional experiment identifier recorded in the logs.
            start_state: State used to report the quality of each improved
                policy. Defaults to the fixed start with an empty mask.

        Returns:
            One training-log dictionary per policy iteration.
        """
        model = self.compile_model(P)

        if start_state is None:
            start_state = encode_state(*START_POSITION, 0)

        if start_state not in P:
            raise ValueError("Start state is not part of the MDP.")

        self._reset_parameters()
        self.valid_mask = model.valid_mask.copy()

        logs = []
        start_time = time.perf_counter()

        for iteration in range(1, self.max_policy_iterations + 1):
            self.values, sweeps, _ = self.evaluate_policy(
                model, self.policy, self.values
            )
            improved, self.q_values = self.improve_policy(model, self.values)

            policy_stable = bool(
                np.array_equal(improved[model.valid_mask],
                               self.policy[model.valid_mask])
            )
            self.policy = improved
            self.iterations = iteration
            self.total_sweeps += sweeps

            # Largest amount by which a greedy one-step lookahead beats the
            # evaluated value; it reaches zero at the optimal value function.
            improvement_gap = float(
                np.max(
                    (np.max(self.q_values, axis=1) - self.values)[
                        model.valid_mask
                    ]
                )
            )
            reward, steps, success = self._rollout(P, start_state)

            logs.append(
                {
                    "algorithm": self.ALGORITHM_ID,
                    "run_id": run_id,
                    "seed": self.seed,
                    "progress_unit": "iteration",
                    "progress_index": iteration,
                    "episode_reward": float(reward),
                    "episode_steps": int(steps),
                    "success": success,
                    "convergence_delta": improvement_gap,
                    "training_time_seconds": float(
                        time.perf_counter() - start_time
                    ),
                    "evaluation_sweeps": int(sweeps),
                    "policy_stable": policy_stable,
                    "epsilon": None,
                    "mean_abs_td_error": None,
                    "policy_update_norm": None,
                }
            )

            if policy_stable:
                self.converged = True
                break

        return logs

    def train(self, env, run_id=None, **kwargs):
        """Plan an optimal policy on the shared S.O.S. MDP.

        No environment interaction is needed; ``env`` is only used to confirm
        that the state and action spaces match the agent.

        Args:
            env: Shared ``GridWorldEnv`` instance.
            run_id: Optional experiment identifier recorded in the logs.
            **kwargs: Unused extra keyword arguments accepted for interface
                compatibility.

        Returns:
            List of dictionaries following the shared training-log schema,
            one per policy iteration.
        """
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

        if self.n_states != NUM_STATES or self.n_actions != NUM_ACTIONS:
            raise ValueError(
                "The shared MDP requires "
                f"n_states={NUM_STATES} and n_actions={NUM_ACTIONS}."
            )

        P = build_mdp()
        validate_mdp(P)

        return self.plan(P, run_id=run_id)

    # ------------------------------------------------------------------
    # Action selection and accessors
    # ------------------------------------------------------------------
    def select_action(self, state, deterministic=True):
        """Return the action prescribed by the current policy.

        Deterministic selection takes the most probable action (smallest ID on
        ties). Otherwise an action is sampled from the policy row using the
        agent RNG. Learned parameters are never modified.
        """
        state_idx = self._validate_state(state)
        row = self.policy[state_idx]

        if deterministic:
            return int(np.argmax(row))

        return int(self.rng.choice(self.n_actions, p=row))

    def get_value_function(self):
        """Return a copy of the state-value estimates ``V(s)``."""
        return self.values.copy()

    def get_q_values(self):
        """Return a copy of the action values ``q(s, a)``."""
        return self.q_values.copy()

    def get_policy(self):
        """Return a copy of the action-probability matrix."""
        return self.policy.copy()

    def get_greedy_policy(self):
        """Return the action ID of every state, ``-1`` for invalid states."""
        actions = np.argmax(self.policy, axis=1).astype(np.int64)
        actions[~self.valid_mask] = -1

        return actions

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path):
        """Save the policy and value function in ``.npz`` format."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            target_path,
            policy=self.policy,
            values=self.values,
            q_values=self.q_values,
            valid_mask=self.valid_mask,
            n_states=np.int64(self.n_states),
            n_actions=np.int64(self.n_actions),
            gamma=np.float64(self.gamma),
            theta=np.float64(self.theta),
            converged=np.bool_(self.converged),
        )

    def load(self, path):
        """Load a saved policy after validating its structure.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If keys, shapes or values are invalid.
        """
        source_path = Path(path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Model file not found: {source_path}")

        with np.load(source_path, allow_pickle=False) as data:
            for key in ("policy", "values"):
                if key not in data.files:
                    raise ValueError(
                        f"Invalid Policy Iteration model file: missing "
                        f"'{key}' array."
                    )

            policy = np.asarray(data["policy"], dtype=np.float64)
            values = np.asarray(data["values"], dtype=np.float64)

            if policy.shape != (self.n_states, self.n_actions):
                raise ValueError(
                    "Policy shape mismatch: expected "
                    f"{(self.n_states, self.n_actions)}, got {policy.shape}."
                )

            if values.shape != (self.n_states,):
                raise ValueError(
                    f"Value shape mismatch: expected {(self.n_states,)}, "
                    f"got {values.shape}."
                )

            if not (np.all(np.isfinite(policy)) and np.all(np.isfinite(values))):
                raise ValueError(
                    "Invalid Policy Iteration model file: non-finite values."
                )

            if "valid_mask" in data.files:
                valid_mask = np.asarray(data["valid_mask"], dtype=bool)
                if valid_mask.shape != (self.n_states,):
                    raise ValueError("Valid-state mask shape mismatch.")
            else:
                valid_mask = np.ones(self.n_states, dtype=bool)

            row_sums = policy[valid_mask].sum(axis=1)
            if np.any(policy < 0) or not np.allclose(row_sums, 1.0):
                raise ValueError(
                    "Invalid Policy Iteration model file: policy rows of "
                    "valid states must be probability distributions."
                )

            q_values = np.zeros((self.n_states, self.n_actions))
            if "q_values" in data.files:
                loaded_q = np.asarray(data["q_values"], dtype=np.float64)
                if loaded_q.shape == q_values.shape and np.all(
                    np.isfinite(loaded_q)
                ):
                    q_values = loaded_q

            self.policy = policy.copy()
            self.values = values.copy()
            self.q_values = q_values.copy()
            self.valid_mask = valid_mask.copy()

            if "converged" in data.files:
                self.converged = bool(np.asarray(data["converged"]).item())
