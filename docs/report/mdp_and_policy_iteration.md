# S.O.S. Report Section — MDP Modeling & Dynamic Programming (Policy Iteration)

**Author:** Catherine (S05)  
**Scope:** Explicit MDP Model (`environment/mdp.py`), Policy Iteration Agent (`agents/policy_iteration.py`), Automated Testing (`tests/test_mdp.py`, `tests/test_policy_iteration.py`), and Verification of the Optimal Policy.

---

## 1. Explicit MDP Model

The MDP of the environment design is converted into an explicit transition table by enumerating every non-wall state and every action and querying the shared deterministic `transition(state, action)` function. Using the same function guarantees that the planner and the game follow identical rules. `build_mdp()` returns

```text
P[state][action] = [(probability, next_state, reward, terminated)]
```

| Property | Value |
|---|---:|
| Allocated state identifiers | 392 |
| Wall states (excluded from the model) | 64 |
| States in the model (non-wall) | 328 |
| Actions per state | 4 |
| State-action pairs | 1,312 |
| Outcomes per state-action pair | 1 (probability 1) |
| Terminal goal states (absorbing) | 8 |
| States reachable from the start state | 312 |
| Unreachable non-wall states | 16 |

Modeling decisions:

1. **Walls are excluded.** Wall states have no entries, no value, and no policy. Collisions keep the robot in its current state, so every successor is a valid state.
2. **Goal states are absorbing.** Every action keeps the state, pays zero reward, and reports `terminated=True`. Their value is fixed at $0$.
3. **Terminal transitions do not bootstrap.** A transition into the goal carries $+100$ and a termination flag, so no future value is added after it.
4. **The 100-step limit is external.** It is not part of the model and only matters when the resulting policy is executed.

The 16 unreachable non-wall states remain in the model, as the shared interface allows, but never occur in gameplay and are excluded from performance statistics.

---

## 2. Policy Iteration Algorithm

Let $p(s',r\mid s,a)$ be the probability of reaching $s'$ with reward $r$ after taking action $a$ in state $s$. In the S.O.S. MDP it is $1$ for the single outcome $(f(s,a),R(s,a))$ and $0$ otherwise.

**Bellman expectation equation and action values**

$$v_\pi(s)=\sum_{a}\pi(a\mid s)\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_\pi(s')\bigr]$$

$$q_\pi(s,a)=\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_\pi(s')\bigr]=R(s,a)+\gamma\,\bigl(1-d(s,a)\bigr)\,v_\pi\bigl(f(s,a)\bigr)$$

where $d(s,a)=1$ for goal-terminating transitions.

**Policy evaluation (iterative update rule).** One sweep applies the Bellman expectation equation to every valid state, reading old values from $V$ and writing new values into a second array $V'$:

$$v_{k+1}(s)\leftarrow\sum_{a}\pi(a\mid s)\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_k(s')\bigr],\qquad \Delta\leftarrow\max\bigl(\Delta,\,|v_{k+1}(s)-v_k(s)|\bigr)$$

Sweeps stop when $\Delta<\theta$ (or after `max_eval_sweeps`). Each evaluation starts from the previous iteration's values.

**Policy improvement (greedy)**

$$\pi'(s)=\arg\max_{a}\sum_{s'}\sum_{r}p(s',r\mid s,a)\bigl[r+\gamma\,v_\pi(s')\bigr]$$

Actions within `TIE_TOLERANCE` ($10^{-6}$) of the maximum are treated as tied and the smallest action ID is chosen, so the policy is deterministic and consistent with the shared tie-breaking rule. The algorithm stops when the improved policy equals the evaluated policy, at which point the Bellman optimality equation holds.

**Policy improvement gap** (logged as `convergence_delta`)

$$g_k=\max_{s}\Bigl[\max_{a}q_{\pi_k}(s,a)-v_{\pi_k}(s)\Bigr]$$

It is zero only at the optimal value function and is not comparable with the convergence measures of the other algorithms.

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
         If old-action != pi(s), then policy-stable <- false
     If policy-stable, then stop and return V ~ v* and pi ~ pi*; else go to 2
```

---

## 3. Implementation and Configuration

`PolicyIterationAgent` inherits from `BaseAgent`, uses only NumPy, and evaluates all backups on a flat transition array, so one sweep covers the 1,312 state-action backups with vectorized operations. Defaults come from `config.py`.

| Parameter | Value | Role |
|---|---:|---|
| `gamma` | 0.9 | Shared discount factor |
| `theta` (`PI_THETA`) | $10^{-8}$ | Stops policy evaluation |
| `max_eval_sweeps` (`PI_MAX_EVAL_SWEEPS`) | 1000 | Safety limit per iteration |
| `max_policy_iterations` (`PI_MAX_POLICY_ITERATIONS`) | 100 | Safety limit |
| Initial policy / values | Uniform random / 0 | Probability 0.25 per action |
| `TIE_TOLERANCE` | $10^{-6}$ | Action values closer than this are tied |
| `seed` | 42 | Only used to sample from a stochastic policy |

Interface behavior:

1. `train(env)` builds the model and returns one log dictionary per **policy iteration** (`progress_unit="iteration"`) with `evaluation_sweeps`, `policy_stable`, the improvement gap in `convergence_delta`, and the reward, steps, and success of the greedy policy followed from the start state within the 100-step limit. `epsilon`, `mean_abs_td_error`, and `policy_update_norm` are `None`.
2. `select_action(state, deterministic=True)` returns the policy action (smallest ID on ties), never modifies parameters, and rejects wall states.
3. `save(path)` / `load(path)` use `.npz` files holding the policy, value function, action values, and valid-state mask; loading validates shapes, finiteness, and probability rows.

Cost: one sweep is $O(|S|\cdot|A|)$, so the total is proportional to the number of iterations times the sweeps per iteration times $|S|\cdot|A|$.

---

## 4. Convergence Results

Policy Iteration is deterministic, so its result does not depend on the seed. It converged after **6 policy iterations and 382 evaluation sweeps**.

| Iteration | Evaluation Sweeps | Actions Changed* | Improvement Gap $g_k$ | Return from Start | Steps | Goal Reached |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 183 | – | 67.92 | −84 | 100 | No |
| 2 | 185 | 78 | 68.96 | −84 | 100 | No |
| 3 | 3 | 28 | 62.06 | 121 | 12 | Yes |
| 4 | 7 | 12 | 19.00 | 121 | 12 | Yes |
| 5 | 2 | 4 | 7.31 | 121 | 12 | Yes |
| 6 | 2 | 0 | 0.00 | 121 | 12 | Yes |

\* Reachable non-terminal states whose action differs from the previous iteration. Return and steps describe the improved policy followed from the start state with the 100-step limit.

The first two greedy policies are computed from the values of a random or nearly random policy and do not reach the goal within 100 steps. From the third iteration the greedy policy reaches the goal in 12 steps with return 121, and later iterations correct the remaining states until no action changes. Warm-started evaluation needs only 2 to 7 sweeps once consecutive policies differ in few states.

![Policy Iteration Convergence](../diagrams/pi_convergence.png)

Policy Iteration progresses in iterations and sweeps rather than episodes, so these curves are kept separate from the episode-based learning curves of Q-Learning and REINFORCE.

**How the value function and policy change.** The figure below shows the value function for battery mask 000 at the start, in the middle, and at the end of the algorithm.

![Value Function Evolution](../diagrams/pi_value_evolution.png)

- The uniform random policy has negative values everywhere ($v(s_0)\approx-27$) because it wanders and rarely reaches the goal.
- The first greedy policy walks down to the battery at $(2,0)$ and then oscillates between $(1,0)$ and $(2,0)$. The second one collects the same battery and oscillates between $(3,0)$ and $(3,1)$. Their start values are only $4.4$ because the battery reward is obtained but the goal reward is never reached, which explains the return of $-84$ over 100 steps.
- The third policy is already the 12-step route, and the remaining iterations correct actions in states away from this route until the values reach $v^*$ ($v^*(s_0)=45.12$).

---

## 5. Hyperparameter Validation and Final Settings

Validation used the shared environment with $\gamma=0.9$ and 50 deterministic evaluation episodes. Policy Iteration is deterministic, so every seed gives the same result and one run per setting is representative. The same configurations can be reproduced through `main.py experiment` with the JSON files in `experiments/policy_iteration/`.

**Convergence tolerance $\theta$**

| $\theta$ | Iterations | Total Sweeps | Policy = Reference* | $|v(s_0)-v^*(s_0)|$ | Eval. Reward | Success | Steps | Planning Time (ms)† |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| $10^{-2}$ | 6 | 124 | Yes | 0.0 | 121.0 | 100% | 12 | 10.9 |
| $10^{-4}$ | 6 | 209 | Yes | 0.0 | 121.0 | 100% | 12 | 12.6 |
| $10^{-6}$ | 6 | 296 | Yes | 0.0 | 121.0 | 100% | 12 | 15.0 |
| **$10^{-8}$ (selected)** | **6** | **382** | **Yes** | **0.0** | **121.0** | **100%** | **12** | **17.1** |
| $10^{-10}$ | 6 | 467 | Yes | 0.0 | 121.0 | 100% | 12 | 19.3 |

\* Same greedy action as a reference run with $\theta=10^{-12}$ in all 304 reachable non-terminal states. † Median of 15 runs including model construction, measured on the verification machine.

All tolerances reach the same optimal policy, 2 batteries, 0 hazards, and the same value $v^*(s_0)=45.1179$; $\theta$ only changes the number of sweeps, by about 85 per factor of $100$ in tolerance. The value of a state whose policy path reaches the goal is exact after as many sweeps as the path is long, so $\theta$ mainly affects the evaluation of the early policies that do not reach the goal.

**Selected setting: $\theta=10^{-8}$** (`PI_THETA`, also the shared default). Since the evaluation error is bounded by $\theta\gamma/(1-\gamma)$, which equals $9\times10^{-8}$ for $\theta=10^{-8}$ but $9\times10^{-6}$ for $\theta=10^{-6}$, only the selected value keeps the evaluation error below the tie tolerance ($10^{-6}$) used to identify equally good actions. The extra cost relative to $10^{-6}$ is 86 sweeps (about 2 ms). `max_eval_sweeps=1000` and `max_policy_iterations=100` are never reached (6 iterations are needed).

**Discount factor $\gamma$ (sensitivity only; the final comparison uses $\gamma=0.9$)**

| $\gamma$ | Iterations | Total Sweeps | $v^*(s_0)$ | Eval. Reward | Steps | Batteries |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 8 | 90 | 6.08 | 121.0 | 12 | 2 |
| 0.7 | 7 | 143 | 10.56 | 121.0 | 12 | 2 |
| 0.8 | 6 | 196 | 18.97 | 121.0 | 12 | 2 |
| **0.9 (shared)** | **6** | **382** | **45.12** | **121.0** | **12** | **2** |
| 0.95 | 6 | 756 | 73.54 | 121.0 | 12 | 2 |
| 0.99 | 8 | 1462‡ | 109.52 | 121.0 | 12 | 2 |

‡ With the default limit of 1000 sweeps per evaluation, one evaluation stops at the limit (1053 sweeps in total) but the resulting policy is identical to the one obtained with a limit of 10000 sweeps.

The optimal route is the same for every tested $\gamma$; an exhaustive search over routes confirms that collecting the third battery at $(0,6)$ is still worse at $\gamma=0.99$ (discounted return 106.16 compared with 109.52). Only the number of sweeps grows with $\gamma$, because evaluation converges at a rate of about $\gamma$ per sweep, so $\gamma$ close to 1 requires a larger sweep limit.

![Policy Iteration Sensitivity](../diagrams/pi_sensitivity.png)

---

## 6. Final Experiment Results (Shared Pipeline)

The frozen configuration ($\theta=10^{-8}$, 1000 evaluation sweeps, 100 policy iterations, $\gamma=0.9$) was run through the shared experiment pipeline as `pi_final_v1` with seeds 42 to 46. Each seed trained one model and was evaluated on 100 deterministic episodes, which gives five models and 500 evaluation episodes. All five runs completed (`completion.json`: 5 of 5). The 5000-episode training budget applies to episode-based agents and does not change Policy Iteration, which runs until the policy is stable.

| Metric (mean over 5 seeds) | Value | Sample Std. |
|---|---:|---:|
| Mean episode reward | 121.0 | 0.0 |
| Success rate | 100% | 0.0 |
| Mean episode steps | 12.0 | 0.0 |
| Mean batteries collected | 2.0 | 0.0 |
| Mean hazard encounters | 0.0 | 0.0 |
| Terminated / truncated episodes | 100% / 0% | 0.0 |
| Total training time (seconds) | 0.0187 | 0.0008 |

All seeds give the same result because Policy Iteration is deterministic, so the zero variability across seeds is expected and the only varying quantity is the training time. The evaluation results agree with the direct validation measurements in Section 5 (reward 121, 12 steps, 2 batteries, no hazards), and the planning time of about 0.02 seconds matches the earlier measurement.

---

## 7. Optimal Policy and Value Function

![Optimal State Values and Policy](../diagrams/pi_value_policy.png)

The value function and policy also change with the battery mask. After the battery at $(2,0)$ is collected, the robot no longer returns to it, and after both batteries are collected the policy heads straight for the goal; the battery cells themselves are unreachable states for masks that lack their own bit.

![Value Function and Policy for Selected Battery Masks](../diagrams/pi_value_policy_masks.png)

![Optimal Trajectory](../diagrams/pi_optimal_path.png)

The optimal policy reaches the goal in **12 steps** with return **121**, which is the goal reward, two battery rewards, and nine ordinary movements:

$$G=100+2(15)-9=121$$

It collects the batteries at $(2,0)$ and $(5,5)$, enters no hazard, and never collides with a wall. The discounted value of the start state is $v^*(0,0,000)=45.1179$.

The policy skips the battery at $(0,6)$. A search over all routes (up to 60 steps) shows that the best route collecting all three batteries needs 22 steps and has a discounted return of 25.93, compared with 45.12 for the chosen route, because every extra step delays the $+100$ goal reward by a factor of $0.9$.

---

## 8. Verification Summary

| Check | Result |
|---|---|
| Bellman optimality, $v(s)=\max_a q(s,a)$, on all 328 states | Holds (deviation below $10^{-12}$) |
| Independent value iteration run to a tolerance of $10^{-13}$ | Same values (difference below $10^{-12}$) |
| Exact solution of the linear system for the final policy | Same values (difference $1.4\times10^{-14}$) |
| Greedy action optimal in the 304 reachable non-terminal states | 304 of 304 |
| Replay of the policy in `GridWorldEnv` | 12 steps, return 121, goal reached, 0 hazards, 2 batteries |
| Automated tests | 54 new tests (11 model, 43 agent) pass; the full project suite of 523 tests passes |

The learned value $\hat V(s_0)=45.1179$ reported for Q-Learning equals the exact value $v^*(s_0)$ computed here, so Policy Iteration serves as the optimal reference for the learning algorithms.

**Limitations.** Policy Iteration needs the complete transition and reward model, which is available only because the environment is designed by the team. The tabular representation also doubles in size with every additional battery. For the 328-state S.O.S. environment, exact planning is instantaneous.

**Reference.** R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.
