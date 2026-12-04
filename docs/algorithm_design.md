# S.O.S. — Algorithm Design: Policy Iteration

> This document specifies the design of the Policy Iteration (dynamic programming) agent implemented for the S.O.S. (Self-Optimizing Survival) 7×7 GridWorld environment.

---

## MDP Modeling and Dynamic Programming (Policy Iteration)

**Responsible Member:** Catherine (S05)  
**Implementation Modules:** `environment/mdp.py` (`build_mdp`), `agents/policy_iteration.py` (`PolicyIterationAgent`)  
**Algorithm Identifier:** `policy_iteration`  
**Learning Paradigm:** Model-based dynamic programming (planning; no environment interaction)

### 1. Problem Formulation (Explicit MDP Model)

Policy Iteration plans on an explicit model of the S.O.S. MDP $M=(S,A,P,R,\gamma)$. `build_mdp()` enumerates every non-wall state and every action and calls the shared `transition(state, action)` function, so the planner and the environment follow identical rules. The model has the form:

```text
P[state][action] = [(probability, next_state, reward, terminated)]
```

| Property | Value |
|---|---|
| Allocated state identifiers | 392 |
| Wall states (excluded from the model) | 64 |
| States in the model (non-wall) | 328 |
| Actions per state | 4 (`LEFT`, `DOWN`, `RIGHT`, `UP`) |
| State-action pairs | 1,312 |
| Outcomes per state-action pair | 1 (probability 1.0, deterministic) |
| Terminal goal states (absorbing) | 8 |
| States reachable from the start state | 312 |
| Unreachable non-wall states | 16 |

Modeling rules:

- Wall states are invalid: they have no model entry, no value and no policy row. Collisions keep the robot in its current (valid) state, so every successor is a valid state.
- Goal states are absorbing: every action keeps the state, pays reward `0` and reports `terminated=True`. Their value is fixed at `0`.
- A transition into the goal carries the `+100` reward and `terminated=True`; terminal transitions never bootstrap.
- The 100-step episode limit is external and is not part of the model.
- The 16 unreachable non-wall states stay in the model but never appear in gameplay or evaluation statistics.

`validate_mdp(P)` checks that every state defines all actions, probabilities sum to 1 and all successors belong to the model.

### 2. Mathematical Formulation

Let $p(s',r\mid s,a)$ be the probability of reaching state $s'$ with reward $r$ after taking action $a$ in state $s$. In the S.O.S. MDP it equals 1 for the single outcome $(f(s,a),R(s,a))$ and 0 otherwise.

**Bellman expectation equation and action values.**

$$v_\pi(s)=\sum_{a}\pi(a\mid s)\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_\pi(s')\bigr]$$

$$q_\pi(s,a)=\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_\pi(s')\bigr]$$

With $d(s,a)=1$ for goal-terminating transitions, the deterministic S.O.S. model reduces to

$$q_\pi(s,a)=R(s,a)+\gamma\,\bigl(1-d(s,a)\bigr)\,v_\pi\bigl(f(s,a)\bigr)$$

Terminal (goal) states have value 0 and terminal transitions never bootstrap.

**Policy evaluation (iterative update rule).** The Bellman expectation equation is used directly as an update. One sweep applies it to every valid state, reading the old values from the array $V$ and writing the new values into a second array $V'$ so that old values are not changed during the sweep:

$$v_{k+1}(s)\leftarrow\sum_{a}\pi(a\mid s)\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_k(s')\bigr]$$

$$\Delta\leftarrow\max\bigl(\Delta,\;|v_{k+1}(s)-v_k(s)|\bigr),\qquad\text{stop when }\Delta<\theta$$

Evaluation also stops after `max_eval_sweeps`. Each evaluation is warm-started from the previous iteration's values.

**Policy improvement (greedy).** By the policy improvement theorem the greedy policy is at least as good as $\pi$ in every state and strictly better unless $\pi$ is already optimal:

$$\pi'(s)=\arg\max_{a}\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_\pi(s')\bigr]\quad\text{for all valid } s$$

Actions whose value is within `TIE_TOLERANCE` ($10^{-6}$) of the maximum are treated as tied and the **smallest action ID** is chosen, so the improved policy is deterministic and consistent with the shared tie-breaking rule. The tolerance is far above the evaluation error ($\approx\theta\gamma/(1-\gamma)$) and far below real differences between action values, which prevents numerical noise from making the policy oscillate between tied actions.

**Termination.** The algorithm stops when the improved policy equals the evaluated policy (policy-stable). The Bellman optimality equation then holds:

$$v_{*}(s)=\max_{a}\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_{*}(s')\bigr]$$

For $\gamma<1$ convergence is guaranteed because each improvement never lowers any state value and the number of deterministic policies is finite.

### 3. Initialization

- Initial policy: uniform random, `policy[s][a] = 1 / n_actions` for every state.
- Initial values: zero for every state; wall and terminal values stay zero.
- `train()` always restarts from this initialization, so repeated calls give identical results.

### 4. Convergence Metrics and Training Logs

`train(env, run_id=None)` returns one log dictionary per **policy iteration** (`progress_unit="iteration"`, `progress_index` starting at 1):

| Field | Meaning for Policy Iteration |
|---|---|
| `algorithm` | `policy_iteration` |
| `run_id`, `seed` | Experiment identifier and agent seed |
| `evaluation_sweeps` | Sweeps used by policy evaluation in this iteration |
| `policy_stable` | `True` when the improved policy equals the evaluated policy |
| `convergence_delta` | Policy improvement gap $\Delta_k=\max_s[\max_a q_{\pi_k}(s,a)-v_{\pi_k}(s)]$; zero at the optimal value function |
| `episode_reward`, `episode_steps`, `success` | Improved greedy policy followed from the start state through the model within `MAX_STEPS` attempted actions (undiscounted reward, steps, goal reached) |
| `training_time_seconds` | Cumulative planning time |
| `epsilon`, `mean_abs_td_error`, `policy_update_norm` | `None` (not applicable) |

`convergence_delta` is algorithm-specific and not comparable with the measures of other algorithms. Policy Iteration progress is measured in iterations and sweeps, so its convergence plots are kept separate from episode-based learning curves.

### 5. Pseudocode

```text
Policy Iteration (using iterative policy evaluation) for estimating pi ~ pi*

1. Initialization
     V(s) <- 0 and pi(a | s) <- 1/4 for all valid states s

2. Policy Evaluation
     Loop (at most max_sweeps times):
         Delta <- 0
         Loop for each valid state s:
             V'(s) <- SUM_a pi(a | s) SUM_{s',r} p(s', r | s, a) [ r + gamma V(s') ]
             Delta <- max( Delta, | V'(s) - V(s) | )
         V <- V'
     until Delta < theta

3. Policy Improvement
     policy-stable <- true
     For each valid state s:
         old-action <- pi(s)
         pi(s) <- argmax_a SUM_{s',r} p(s', r | s, a) [ r + gamma V(s') ]
                  (ties within TIE_TOLERANCE: smallest action ID)
         If old-action != pi(s), then policy-stable <- false
     Log iteration, sweeps, policy-stable, improvement gap, greedy rollout
     If policy-stable, then stop and return V ~ v* and pi ~ pi*;
     else go to 2        (at most max_iterations times)
```

The values of goal states stay at 0 and the initial uniform policy always counts as changed in the first improvement step.

### 6. Complexity Analysis

- One evaluation sweep performs one backup per transition outcome, i.e. $O(|S|\cdot|A|)$ operations for the deterministic model (1,312 backups), implemented as vectorized NumPy operations on a flat transition array.
- Total cost is $O(K\cdot L\cdot|S|\cdot|A|)$ for $K$ policy iterations with $L$ sweeps each.
- Memory is $O(|S|\cdot|A|)$ for the policy, action values and compiled model.
- Limitations: the full transition and reward model must be known, and the tabular size doubles with every additional battery.

### 7. Hyperparameter Configuration and Model Persistence

| Parameter | Default (`config.py`) |
|---|---|
| `gamma` | `0.9` (shared) |
| `theta` (`PI_THETA`) | `1e-8` |
| `max_eval_sweeps` (`PI_MAX_EVAL_SWEEPS`) | `1000` |
| `max_policy_iterations` (`PI_MAX_POLICY_ITERATIONS`) | `100` |
| `seed` | `42` (only used to sample from a stochastic policy) |

- `select_action(state, deterministic=True)` returns the most probable action (smallest ID on ties) and never modifies parameters. Wall states and out-of-range or non-integer states raise `ValueError`. `deterministic=False` samples from the policy row with the seeded generator.
- Accessors return copies: `get_value_function()`, `get_q_values()`, `get_policy()`, `get_greedy_policy()` (`-1` for wall states).
- `save(path)` writes `policy`, `values`, `q_values`, `valid_mask` and metadata to `.npz`; `load(path)` validates shapes, finiteness and that the policy rows of valid states are probability distributions.

### 8. Verified Result

Policy Iteration is deterministic and converges in 6 policy iterations and 382 evaluation sweeps. The optimal policy reaches the goal in 12 steps with return 121 (2 batteries, 0 hazards) and $v^{*}(\text{start})=45.12$.

The result was cross-checked against an independent value iteration, an exact linear-system solution for the final policy, the Bellman optimality equation on all 328 states, and a replay in `GridWorldEnv`.

### 9. Testing

- `tests/test_mdp.py` (11 tests): state counts, wall exclusion, absorbing goal states, agreement with `transition`, reward structure, reachability, `validate_mdp` errors.
- `tests/test_policy_iteration.py` (43 tests): hyperparameter validation, evaluation against closed-form values, tie-breaking, terminal handling, stochastic models, convergence, log schema, Bellman optimality, optimal 12-step replay, determinism, iteration and sweep limits, action selection, copies, and save/load validation.
