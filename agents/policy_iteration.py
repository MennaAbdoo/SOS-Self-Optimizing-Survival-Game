"""Policy Iteration (dynamic programming) agent for the S.O.S. GridWorld.

This module follows Lecture 6 (Dynamic Programming) step by step: the
Iterative Policy Evaluation pseudocode (slides 18 and 31) and the Policy
Iteration pseudocode (slide 31). Policy Iteration is *model-based planning*:
it uses the model p(s', r | s, a) from environment/mdp.py and never interacts
with the game while learning.

Lecture pseudocode and where it appears below
---------------------------------------------
1. Initialization        V(s) in R and pi(s) in A(s) arbitrarily, V(terminal)=0
                         -> `train`
2. Policy Evaluation     Loop: Delta <- 0; for each s:
                             V'(s) <- sum_{s',r} p(s',r | s, pi(s)) [r + gamma V(s')]
                             Delta <- max(Delta, |V'(s) - V(s)|)
                         V <- V';  until Delta < theta
                         -> `policy_evaluation`
3. Policy Improvement    policy-stable <- true; for each s:
                             old-action <- pi(s)
                             pi(s) <- argmax_a sum_{s',r} p(s',r | s,a) [r + gamma V(s')]
                             if old-action != pi(s): policy-stable <- false
                         if policy-stable: stop and return V ~ v*, pi ~ pi*
                         else go to 2
                         -> `policy_improvement`

Implementation notes
--------------------
* Two arrays V and V' are used for a sweep (slides 8 and 18), so every state of
  a sweep is computed from the *old* values. The in-place variant of slide 31
  (`v <- V(s); V(s) <- ...`) is available with `in_place=True`; both converge
  to the same v_pi.
* Terminal (goal) states hold V = 0 and are never updated (lecture convention
  V(terminal) = 0), so a transition into the goal yields r + gamma * 0.
  No extra "done" factor is needed.
* Wall states are not part of the model, so they are never updated.
* argmax ties are resolved with the smallest action ID (shared contract).
  Actions whose values are equal up to a tiny tolerance count as tied, so that
  rounding error from the stopping threshold theta cannot make the policy flip
  between equally good actions.
* The 100-step time limit is NOT modelled: the MDP is the infinite-horizon
  discounted problem. Truncation only matters at play/evaluation time.
"""

import time
import warnings
from pathlib import Path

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
)
from environment.mdp import (
    build_mdp,
    expected_return,
    get_start_state,
    is_terminal_state,
    validate_mdp,
)

ALGORITHM_ID = "policy_iteration"


class PolicyIterationAgent(BaseAgent):
    """Tabular Policy Iteration with a deterministic policy pi(s)."""

    def __init__(
        self,
        n_states=NUM_STATES,
        n_actions=NUM_ACTIONS,
        gamma=GAMMA,
        seed=SEED,
        theta=PI_THETA,
        max_eval_sweeps=PI_MAX_EVAL_SWEEPS,
        max_policy_iterations=PI_MAX_POLICY_ITERATIONS,
        in_place=False,
    ):
        if n_states <= 0 or n_actions <= 0:
            raise ValueError("n_states and n_actions must be positive.")
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must be in [0, 1).")
        if theta <= 0:
            raise ValueError("theta must be positive.")
        if max_eval_sweeps < 1 or max_policy_iterations < 1:
            raise ValueError("Iteration limits must be at least 1.")
        if not isinstance(in_place, (bool, np.bool_)):
            raise ValueError("in_place must be a bool.")

        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.seed = seed
        self.theta = float(theta)
        self.max_eval_sweeps = int(max_eval_sweeps)
        self.max_policy_iterations = int(max_policy_iterations)
        self.in_place = bool(in_place)

        # RNG is initialised once per independent run. It is used only to draw
        # the arbitrary initial policy that Policy Iteration starts from.
        self.rng = np.random.default_rng(seed)

        # Learned parameters: policy pi(s) and value function V(s).
        self.policy = np.zeros(self.n_states, dtype=np.int64)
        self.values = np.zeros(self.n_states, dtype=np.float64)

        # Training summary (filled by train()).
        self.is_trained = False
        self.converged = False
        self.n_policy_iterations = 0
        self.total_eval_sweeps = 0
        self.training_time_seconds = 0.0
        self.policy_changes_history = []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _nonterminal_states(P):
        """Valid states of the model that are not terminal, in ID order."""
        return [s for s in sorted(P) if not is_terminal_state(s)]

    def _tie_tolerance(self):
        """Values closer than this are treated as tied (see module notes).

        Bounds the evaluation error left by the stopping rule Delta < theta,
        so that argmax is stable.
        """
        return 1e-9 + 2.0 * self.gamma ** 2 * self.theta / (1.0 - self.gamma)

    # ------------------------------------------------------------------
    # Step 2 of the lecture pseudocode: iterative policy evaluation
    # ------------------------------------------------------------------
    def policy_evaluation(self, P, policy, V):
        """Iterative policy evaluation of the deterministic policy `policy`.

        Implements   V'(s) <- sum_{s',r} p(s',r | s, pi(s)) [r + gamma V(s')]
        for every non-terminal state, repeated until Delta < theta
        (or `max_eval_sweeps` is reached). Starts from the given V
        (warm start), as in the Policy Iteration pseudocode.

        Returns:
            (V, sweeps, Delta): the new value function, the number of sweeps
            performed and the largest value change of the last sweep.
        """
        states = self._nonterminal_states(P)
        active = set(states)

        # V(terminal) = 0 and invalid (wall) states carry no value.
        V = [float(V[s]) if s in active else 0.0 for s in range(self.n_states)]
        pi = [int(a) for a in policy]

        sweeps = 0
        delta = float("inf")
        while sweeps < self.max_eval_sweeps:
            delta = 0.0  # Delta <- 0
            if self.in_place:
                # Slide 31: v <- V(s); V(s) <- sum ...; Delta <- max(Delta, |v - V(s)|)
                for s in states:
                    v = V[s]
                    V[s] = expected_return(P, V, s, pi[s], self.gamma)
                    delta = max(delta, abs(v - V[s]))
            else:
                # Slides 8 and 18: new values go into a second array V'.
                V_prime = list(V)
                for s in states:
                    V_prime[s] = expected_return(P, V, s, pi[s], self.gamma)
                    delta = max(delta, abs(V_prime[s] - V[s]))
                V = V_prime  # V <- V'
            sweeps += 1
            if delta < self.theta:  # until Delta < theta
                break

        return np.asarray(V, dtype=np.float64), sweeps, float(delta)

    # ------------------------------------------------------------------
    # Step 3 of the lecture pseudocode: policy improvement
    # ------------------------------------------------------------------
    def policy_improvement(self, P, V, policy):
        """Greedy policy improvement with respect to V.

        Implements   pi(s) <- argmax_a sum_{s',r} p(s',r | s,a) [r + gamma V(s')]
        and the policy-stable test  old-action != pi(s).

        Returns:
            (new_policy, policy_stable, n_changes)
        """
        states = self._nonterminal_states(P)
        V = [float(x) for x in V]
        tol = self._tie_tolerance()

        new_policy = np.array(policy, dtype=np.int64)
        policy_stable = True  # policy-stable <- true
        n_changes = 0
        for s in states:
            old_action = int(policy[s])  # old-action <- pi(s)
            q = [
                expected_return(P, V, s, a, self.gamma)
                for a in range(self.n_actions)
            ]
            best = max(q)
            # argmax_a, ties -> smallest action ID
            new_action = next(a for a, value in enumerate(q) if value >= best - tol)
            new_policy[s] = new_action
            if old_action != new_action:  # old-action != pi(s)
                policy_stable = False
                n_changes += 1
        return new_policy, policy_stable, n_changes

    def bellman_optimality_residual(self, P, V):
        """max_s ( max_a sum p(s',r|s,a)[r + gamma V(s')] - V(s) ).

        Non-negative for an evaluated policy and exactly 0 when the policy is
        greedy with respect to its own value function, i.e. when V satisfies
        the Bellman optimality equation and the policy is optimal. Used as the
        `convergence_delta` of Policy Iteration.
        """
        V = [float(x) for x in V]
        residual = 0.0
        for s in self._nonterminal_states(P):
            best = max(
                expected_return(P, V, s, a, self.gamma)
                for a in range(self.n_actions)
            )
            residual = max(residual, best - V[s])
        return float(residual)

    def _rollout_on_model(self, P, policy):
        """Follow `policy` from the start state inside the model (no learning).

        Used only to report an undiscounted return for the log of each policy
        iteration. Mirrors the game rules: at most MAX_STEPS attempted actions.
        """
        state = get_start_state()
        total_reward, steps, success = 0.0, 0, False
        while steps < MAX_STEPS:
            _, next_state, reward, terminated = P[state][int(policy[state])][0]
            total_reward += reward
            steps += 1
            state = next_state
            if terminated:
                success = True
                break
        return total_reward, steps, success

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------
    def train(self, env=None, mdp=None, **kwargs):
        """Run Policy Iteration on the MDP model of the game.

        Args:
            env: Shared GridWorld environment. Accepted for interface
                compatibility; Policy Iteration plans on the model and does not
                step the environment.
            mdp: Optional pre-built model P (see environment.mdp.build_mdp).
                If omitted it is built here, and that time is included in
                `training_time_seconds`.
            **kwargs: Ignored (the shared training pipeline may pass extras).

        Returns:
            list[dict]: one entry per policy iteration, following the shared
            training-log schema. Non-applicable fields are None.
        """
        start_time = time.perf_counter()

        if mdp is not None:
            validate_mdp(mdp)
        P = mdp if mdp is not None else build_mdp()
        if max(P) >= self.n_states:
            raise ValueError("Model contains state IDs outside n_states.")
        states = self._nonterminal_states(P)

        # 1. Initialization: V(s) = 0 (V(terminal) = 0) and an arbitrary,
        #    seeded pi(s). States without a decision keep action 0.
        policy = self.rng.integers(
            0, self.n_actions, size=self.n_states
        ).astype(np.int64)
        decision = np.zeros(self.n_states, dtype=bool)
        decision[states] = True
        policy[~decision] = 0
        values = np.zeros(self.n_states, dtype=np.float64)

        logs = []
        self.policy_changes_history = []
        self.total_eval_sweeps = 0
        self.converged = False
        eval_limit_hit = False

        for iteration in range(1, self.max_policy_iterations + 1):
            # 2. Policy evaluation of the current policy.
            values, sweeps, last_delta = self.policy_evaluation(P, policy, values)
            if last_delta >= self.theta:
                eval_limit_hit = True
            self.total_eval_sweeps += sweeps

            # Undiscounted return of the policy that was just evaluated.
            ep_reward, ep_steps, ep_success = self._rollout_on_model(P, policy)

            # 3. Policy improvement.
            new_policy, policy_stable, n_changes = self.policy_improvement(
                P, values, policy
            )
            self.policy_changes_history.append(n_changes)

            logs.append({
                "algorithm": ALGORITHM_ID,
                "run_id": None,  # assigned by the training pipeline
                "seed": self.seed,
                "progress_unit": "iteration",
                "progress_index": iteration,
                "episode_reward": float(ep_reward),
                "episode_steps": int(ep_steps),
                "success": bool(ep_success),
                # Bellman optimality residual of the evaluated policy:
                # shrinks to ~0 once the policy is optimal.
                "convergence_delta": self.bellman_optimality_residual(P, values),
                "training_time_seconds": time.perf_counter() - start_time,
                "evaluation_sweeps": int(sweeps),
                "policy_stable": bool(policy_stable),
                "epsilon": None,
                "mean_abs_td_error": None,
                "policy_update_norm": None,
            })

            policy = new_policy
            if policy_stable:  # if policy-stable: stop and return V, pi
                self.converged = True
                break

        self.policy = policy
        self.values = values
        self.n_policy_iterations = len(logs)
        self.training_time_seconds = time.perf_counter() - start_time
        self.is_trained = True

        if not self.converged:
            warnings.warn(
                "Policy Iteration stopped at max_policy_iterations "
                "before the policy became stable.",
                RuntimeWarning,
            )
        if eval_limit_hit:
            warnings.warn(
                "Policy evaluation hit max_eval_sweeps before reaching "
                "theta; the value estimates may be inexact.",
                RuntimeWarning,
            )
        return logs

    def select_action(self, state, deterministic=True):
        """Return the action pi(s) prescribed by the learned policy.

        The policy is deterministic, so `deterministic` does not change the
        result. Calling this method never modifies learned parameters.
        """
        if not self.is_trained:
            raise RuntimeError("Train or load the agent first.")
        if not isinstance(state, (int, np.integer)) or isinstance(state, bool):
            raise ValueError("State ID must be an integer.")
        if not 0 <= state < self.n_states:
            raise ValueError("Invalid state ID.")
        return int(self.policy[state])

    def save(self, path):
        """Save the policy and value function to an .npz file at `path`."""
        if not self.is_trained:
            raise RuntimeError("Nothing to save: agent is not trained.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # File handle => numpy does not silently append another extension.
        with open(path, "wb") as file:
            np.savez(
                file,
                policy=self.policy,
                values=self.values,
                gamma=np.float64(self.gamma),
                n_states=np.int64(self.n_states),
                n_actions=np.int64(self.n_actions),
            )

    def load(self, path):
        """Restore the policy and value function saved by `save`."""
        with np.load(path, allow_pickle=False) as data:
            for key in ("policy", "values", "n_states", "n_actions"):
                if key not in data:
                    raise ValueError(f"Model file is missing '{key}'.")

            if (
                int(data["n_states"]) != self.n_states
                or int(data["n_actions"]) != self.n_actions
            ):
                raise ValueError("Model dimensions do not match the agent.")

            policy = np.asarray(data["policy"], dtype=np.int64)
            values = np.asarray(data["values"], dtype=np.float64)

        if policy.shape != (self.n_states,) or values.shape != (self.n_states,):
            raise ValueError("Stored arrays have the wrong shape.")
        if policy.min() < 0 or policy.max() >= self.n_actions:
            raise ValueError("Stored policy contains invalid actions.")

        self.policy = policy
        self.values = values
        self.is_trained = True
