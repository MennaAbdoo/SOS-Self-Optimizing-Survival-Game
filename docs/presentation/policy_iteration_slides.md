# S.O.S. Presentation Slides — MDP Modeling & Policy Iteration

**Presenter:** Catherine (Issue #2)  
**Assigned Topics:** Explicit MDP model, Dynamic Programming (Policy Iteration), validation and optimal-policy analysis

---

## Slide 1 — From the Environment to an Explicit MDP

**Key Points:**
- `build_mdp()` (`environment/mdp.py`) enumerates every non-wall state and action using the **same** shared `transition` function as the game.
- Model format: `P[state][action] = [(probability, next_state, reward, terminated)]`, probability always 1 (deterministic).

| Property | Value |
|---|---:|
| Allocated state IDs / wall states | 392 / 64 |
| States in the model | 328 |
| State-action pairs | 1,312 |
| Absorbing goal states | 8 |
| Reachable / unreachable non-wall states | 312 / 16 |

- Walls are excluded; goal states are absorbing with value 0; terminal transitions never bootstrap; the 100-step limit is external to the MDP.

**Speaker Notes:**  
Stress that using the shared transition function makes the planner and the game identical by construction, which is why the optimal policy found here is a valid reference for the learning agents.

---

## Slide 2 — Policy Iteration: Equations

**Key Points:**
- **Evaluation** (Bellman expectation as an update rule, two arrays $V$ and $V'$):
  $$v_{k+1}(s)\leftarrow\sum_a\pi(a\mid s)\sum_{s'}\sum_r p(s',r\mid s,a)\,[\,r+\gamma\,v_k(s')\,]$$
  repeated until $\Delta=\max_s|v_{k+1}(s)-v_k(s)|<\theta$.
- **Improvement** (greedy):
  $$\pi'(s)=\arg\max_a\sum_{s'}\sum_r p(s',r\mid s,a)\,[\,r+\gamma\,v_\pi(s')\,]$$
- **Stop** when the policy is stable; then $v=v_*$ and $\pi=\pi_*$.
- Ties go to the smallest action ID (within $10^{-6}$), so the policy is deterministic.

**Speaker Notes:**  
Each improvement is a strict improvement unless the policy is already optimal, so the finite number of deterministic policies guarantees termination for $\gamma<1$.

---

## Slide 3 — Implementation and Configuration

**Key Points:**
- `PolicyIterationAgent(BaseAgent)` in `agents/policy_iteration.py`, NumPy only, vectorized sweeps over the 1,312 transitions.
- Log: one entry per **policy iteration** (`evaluation_sweeps`, `policy_stable`, `convergence_delta` = improvement gap).
- `.npz` model with policy and value function; `select_action` never changes parameters and rejects wall states.

| Parameter | Value |
|---|---:|
| $\gamma$ | 0.9 |
| $\theta$ | $10^{-8}$ |
| `max_eval_sweeps` / `max_policy_iterations` | 1000 / 100 |
| Initial policy / values | Uniform / 0 |

**Speaker Notes:**  
Mention the 54 dedicated tests and that the full project suite of 523 tests passes.

---

## Slide 4 — Convergence

**Visual:** `docs/diagrams/pi_convergence.png`

| Iteration | Sweeps | Gap $g_k$ | Return from start | Steps |
|---:|---:|---:|---:|---:|
| 1 | 183 | 67.92 | −84 | 100 |
| 2 | 185 | 68.96 | −84 | 100 |
| 3 | 3 | 62.06 | 121 | 12 |
| 4 | 7 | 19.00 | 121 | 12 |
| 5 | 2 | 7.31 | 121 | 12 |
| 6 | 2 | 0.00 | 121 | 12 |

**Speaker Notes:**  
Total: 6 iterations and 382 sweeps. The first two greedy policies fail to reach the goal; from iteration 3 the policy is already the 12-step solution and the rest only corrects other states. Keep this iteration-based plot separate from episode-based learning curves.

---

## Slide 5 — Optimal Policy and Value Function

**Visual:** `docs/diagrams/pi_value_policy_masks.png`, `docs/diagrams/pi_optimal_path.png`

**Key Points:**
- Optimal path: 12 steps, return $121=100+2(15)-9$, batteries $(2,0)$ and $(5,5)$, no hazards.
- $v^*(s_0)=45.1179$, equal to the value learned by Q-Learning.
- The battery at $(0,6)$ is skipped: the best 3-battery route needs 22 steps and has discounted return 25.93 versus 45.12.

**Speaker Notes:**  
Explain how the maps change with the battery mask: once a battery is collected the robot no longer goes back for it.

---

## Slide 6 — Validation: $\theta$ and $\gamma$ Sensitivity

**Visual:** `docs/diagrams/pi_sensitivity.png`

**Key Points:**
- $\theta\in\{10^{-2},\dots,10^{-10}\}$: identical policy and values; sweeps 124 → 467.
- Selected $\theta=10^{-8}$: keeps the evaluation error ($\theta\gamma/(1-\gamma)=9\times10^{-8}$) below the tie tolerance $10^{-6}$ for 86 extra sweeps.
- $\gamma\in\{0.5,\dots,0.99\}$ (separate from the final comparison): same 12-step route; sweeps grow from 90 to 1462.

**Speaker Notes:**  
For $\gamma$ near 1 the sweep limit must be raised, since evaluation converges at a rate of about $\gamma$ per sweep.

---

## Slide 7 — Verification and Limitations

**Key Points:**
- Matches independent value iteration and an exact linear solve (difference below $10^{-12}$); Bellman optimality holds on all 328 states; 304 of 304 reachable non-terminal actions are optimal.
- **Limitations:** needs the full transition and reward model; the tabular size doubles with every extra battery; it does not learn from interaction.
- Role in the project: exact reference optimum for Q-Learning and REINFORCE.

**Speaker Notes:**  
Close by connecting to the comparison: both learning algorithms are judged on how closely and how fast they reach this policy.
