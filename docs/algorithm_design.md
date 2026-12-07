# S.O.S. — Algorithm Design

> This document specifies the design of the Reinforcement Learning algorithms implemented from scratch for the S.O.S. (Self-Optimizing Survival) 7×7 GridWorld environment.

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
| `convergence_delta` | Policy improvement gap $g_k=\max_s[\max_a q_{\pi_k}(s,a)-v_{\pi_k}(s)]$; zero at the optimal value function |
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

### 10. Validation Experiments and Final Settings

Validation (shared environment, $\gamma=0.9$, 50 deterministic evaluation episodes) varied the convergence tolerance $\theta\in\{10^{-2},10^{-4},10^{-6},10^{-8},10^{-10}\}$. Every value gave the same 6 policy iterations, the same optimal policy (return 121, 12 steps, 2 batteries, 0 hazards) and the same $v^*(s_0)=45.1179$; only the total number of sweeps changed (124, 209, 296, 382, 467).

**Selected: `theta = 1e-8`, `max_eval_sweeps = 1000`, `max_policy_iterations = 100`.** The evaluation error is bounded by $\theta\gamma/(1-\gamma)$ ($9\times10^{-8}$ for $\theta=10^{-8}$), which stays below `TIE_TOLERANCE` ($10^{-6}$); $\theta=10^{-6}$ would not guarantee this. The additional cost over $10^{-6}$ is 86 sweeps.

Discount-factor sensitivity ($\gamma\in\{0.5,0.7,0.8,0.9,0.95,0.99\}$) is kept separate from the final comparison. The optimal route stays the same, and the number of sweeps grows from 90 to 1462 as $\gamma$ increases, so values of $\gamma$ near 1 need a larger `max_eval_sweeps`.

Candidate and final settings are stored in `experiments/policy_iteration/` (`pi_theta_1e4.json`, `pi_theta_1e6.json`, `pi_theta_1e8.json`, `pi_final.json`). Policy Iteration runs until the policy is stable or its limits are reached; the shared episode budget (5000) applies to episode-based agents only and does not change its training.

---

## Q-Learning (Temporal-Difference Reinforcement Learning)

**Responsible Member:** Mennatullah (S03)  
**Implementation Module:** `agents/q_learning.py` (`QLearningAgent`)  
**Algorithm Identifier:** `q_learning`  
**Learning Paradigm:** Model-free, value-based, off-policy Temporal-Difference (TD) control

### 1. Problem Formulation

Q-Learning learns an optimal action-value function $Q^*(s, a)$ directly from environment interactions without requiring access to the explicit MDP transition dictionary $P(s' \mid s, a)$. Using the shared state and action spaces defined in `config.py` and `docs/environment_design.md`:

- **State Space ($\mathcal{S}$):** $|\mathcal{S}| = 392$ encoded integer IDs where $s = (\text{row} \times 7 + \text{col}) \times 8 + \text{battery\_mask}$, with 312 reachable states (304 non-terminal, 8 terminal goal states), 64 invalid wall states, and 16 unreachable non-wall states.
- **Action Space ($\mathcal{A}$):** $|\mathcal{A}| = 4$ discrete actions (`0: LEFT`, `1: DOWN`, `2: RIGHT`, `3: UP`).
- **Discount Factor ($\gamma$):** Fixed at $\gamma = 0.9$ across all algorithms.
- **Parameter Table:** A tabular array $Q \in \mathbb{R}^{392 \times 4}$ initialized to zeros. Wall states and unreachable states are never visited during environment interaction and therefore remain zero without separate state renumbering.

### 2. Mathematical Update Rule

At each step $t$ of a training episode, given observed transition $(s_t, a_t, r_{t+1}, s_{t+1}, \text{terminated}, \text{truncated})$, the agent computes the one-step off-policy TD(0) target:

$$
y_t =
\begin{cases}
r_{t+1} & \text{if } \text{terminated} = \text{True} \\
r_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q(s_{t+1}, a') & \text{if } \text{terminated} = \text{False}
\end{cases}
$$

The temporal-difference error and Q-table update are:

$$
\delta_t = y_t - Q(s_t, a_t)
$$

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \, \delta_t
$$

where $\alpha \in (0, 1]$ is the learning rate.

#### Termination vs. Truncation Handling

Following `docs/interfaces.md`, true terminal transitions and external time-limit truncations are strictly distinguished:

- **True Termination (`terminated = True`):** The robot has reached the Safe Exit `(6, 6)`. No future rewards are possible, so the bootstrap value is strictly $0$ ($y_t = r_{t+1}$).
- **External Time-Limit Truncation (`truncated = True, terminated = False`):** The episode stopped because `step_count == MAX_STEPS (100)` rather than entering an absorbing MDP state. The TD update still bootstraps $\gamma \max_{a'} Q(s_{t+1}, a')$ so the learned value function reflects the true infinite-horizon MDP without boundary bias at step 100.

### 3. Action Selection and Exploration Strategy

- **Deterministic Evaluation (`deterministic = True`):** Purely greedy selection:
  $$a_t = \arg\max_{a \in \mathcal{A}} Q(s_t, a)$$
  Ties are resolved deterministically by choosing the smallest action ID (matching `np.argmax`). Learned parameters and $\varepsilon$ are never modified during action selection.
- **Training Exploration (`deterministic = False`):** $\varepsilon$-greedy policy using a per-agent NumPy RNG initialized once from `seed`:
  $$
  a_t =
  \begin{cases}
  \text{Uniform}(\mathcal{A}) & \text{with probability } \varepsilon \\
  \arg\max_{a \in \mathcal{A}} Q(s_t, a) & \text{with probability } 1 - \varepsilon
  \end{cases}
  $$
- **Per-Episode Exploration Decay:** Applied once after each completed training episode:
  $$\varepsilon \leftarrow \max(\varepsilon_{\min}, \; \varepsilon \cdot \varepsilon_{\text{decay}})$$

### 4. Convergence Metrics & Training Logs

Each training episode produces one dictionary following the shared logging schema in `docs/interfaces.md`:

- **`mean_abs_td_error`:** Episode mean of $|\delta_t| = |y_t - Q(s_t, a_t)|$ over all attempted steps.
- **`convergence_delta`:** Maximum single-step parameter update $\max_t |\alpha \delta_t|$ observed within the episode (L-infinity Q-table change).
- **`epsilon`:** Exploration probability active during the episode.
- **Non-applicable algorithm fields** (`evaluation_sweeps`, `policy_stable`, `policy_update_norm`) are explicitly recorded as `None` (null).

### 5. Pseudocode

```text
ALGORITHM Q_LEARNING(env, n_states, n_actions, gamma, alpha, eps_start, eps_min, eps_decay, episodes, seed):
    INITIALIZE rng ← Generator(seed)
    INITIALIZE Q[0..n_states-1, 0..n_actions-1] ← 0.0
    INITIALIZE epsilon ← eps_start
    INITIALIZE logs ← []
    start_time ← CLOCK()

    FOR episode ← 1 TO episodes DO
        state, info ← env.reset(seed = seed IF episode == 1 ELSE None)
        episode_epsilon ← epsilon
        episode_reward ← 0.0
        episode_steps ← 0
        sum_abs_td ← 0.0
        max_abs_delta ← 0.0
        terminated ← False
        truncated ← False

        WHILE NOT terminated AND NOT truncated DO
            IF rng.random() < epsilon THEN
                action ← rng.integers(0, n_actions)
            ELSE
                action ← ARGMAX_SMALLEST_TIE(Q[state])
            END IF

            next_state, reward, terminated, truncated, info ← env.step(action)

            IF terminated THEN
                best_next_q ← 0.0
            ELSE
                best_next_q ← MAX_a Q[next_state, a]
            END IF

            td_target ← reward + gamma * best_next_q
            td_error ← td_target - Q[state, action]
            q_delta ← alpha * td_error
            Q[state, action] ← Q[state, action] + q_delta

            state ← next_state
            episode_reward ← episode_reward + reward
            episode_steps ← episode_steps + 1
            sum_abs_td ← sum_abs_td + |td_error|
            max_abs_delta ← MAX(max_abs_delta, |q_delta|)
        END WHILE

        epsilon ← MAX(eps_min, epsilon * eps_decay)
        APPEND log entry for episode to logs
    END FOR

    RETURN logs
```

### 6. Complexity Analysis

- **Space Complexity:** $\mathcal{O}(|\mathcal{S}| \cdot |\mathcal{A}|) = 392 \times 4 = 1{,}568$ float64 entries ($\approx 12.5\text{ KB}$ in memory).
- **Per-Step Time Complexity:** $\mathcal{O}(|\mathcal{A}|)$ for computing $\max_{a'} Q(s', a')$ and $\arg\max_a Q(s, a)$.
- **Total Training Time:** $\mathcal{O}(E \cdot T_{\max} \cdot |\mathcal{A}|)$ worst-case, and in practice $\approx 1.79 \pm 0.18$ seconds for $E = 5{,}000$ episodes once episodes shorten toward the 12-step optimal path.

### 7. Hyperparameter Configuration & Model Persistence

| Parameter | Default (`config.py`) | Frozen Final Value | Selection Basis |
|---|---|---|---|
| `gamma` | `0.9` | `0.9` | Fixed shared MDP parameter |
| `episodes` | `5000` | `5000` | Fixed shared training budget |
| `learning_rate` ($\alpha$) | `0.1` | `0.05` | Highest late-training stability & lowest seed variance in 5-config validation sweep |
| `epsilon_start` | `1.0` | `1.0` | Full initial exploration |
| `epsilon_min` | `0.01` | `0.01` | Preserves minimal exploration tail |
| `epsilon_decay` | `0.995` | `0.995` | Smooth exploration-exploitation balance (~920 episodes to reach $\varepsilon_{\min}$) |

Trained models are saved in NumPy `.npz` format (`q_table` plus scalar metadata) and validated upon `load(path)` for file existence, key presence, exact shape `(392, 4)`, and finite numerical entries.

---

## REINFORCE

- **Responsible Member** Menna Osama (S04)
- **Implementation Module** `agents/reinforce.py` (`ReinforceAgent`)
- **Algorithm Identifier** `reinforce`
- **Learning Paradigm** Model-free, on-policy Monte Carlo policy gradient

### 1. Problem Formulation and Policy

REINFORCE improves a parameterized policy by estimating the gradient of its expected return from episodes sampled under that policy. The agent learns directly from GridWorld interactions. The discrete state and action spaces allow one row of action logits per state. The shared state encoder assigns $s=(7\,\mathrm{row}+\mathrm{col})\times 8+\mathrm{battery\_mask}$, where the three-bit mask records collected batteries. The zero-initialized `float64` table $\theta$ has shape $392\times4$ with the shared defaults. It retains every allocated state ID, including IDs for walls and unreachable states. Action IDs 0, 1, 2, and 3 represent left, down, right, and up. [Agent implementation](../agents/reinforce.py) · [Environment design](environment_design.md)

For a state $s$, the policy uses max-shifted softmax with $m_s=\max_b\theta_{s,b}$.

$$
\pi_\theta(a\mid s)=
\frac{\exp(\theta_{s,a}-m_s)}{\sum_b\exp(\theta_{s,b}-m_s)}.
$$

The shift preserves the distribution and prevents positive exponential overflow. Initially each action has probability $1/4$. During training, `select_action(state, deterministic=False)` samples from the state row using a NumPy generator initialized with the agent seed. Deterministic evaluation chooses the maximum logit and resolves ties to the smallest action ID, without consuming a random draw.

### 2. Episode Returns and Policy Gradient

Each episode starts with `env.reset()`. At step $t$, the agent samples $a_t$, calls `env.step(a_t)`, and records the pre-action state $s_t$, sampled action $a_t$, and observed reward $r_{t+1}$. It advances to the returned state and stops on goal termination or time-limit truncation. GridWorld allows 100 attempted actions by default, including collisions. The final observed reward contributes in either case.

For a trajectory of length $T$, the discounted objective and reward-to-go are

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}
\left[\sum_{t=0}^{T-1}\gamma^t r_{t+1}\right],
\qquad
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1}.
$$

The implementation computes $G_t=r_{t+1}+\gamma G_{t+1}$ backward from $G_T=0$ for either ending. The update uses the observed return without bootstrapping. The episode log separately records the undiscounted sum of observed rewards.

Differentiating the log probability of a trajectory gives a sum of policy score terms $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$, since the environment dynamics are independent of $\theta$. Rewards observed before action $a_t$ have zero expected contribution to its score term. Removing those rewards leaves $\sum_{k=t}^{T-1}\gamma^k r_{k+1}=\gamma^tG_t$. Differentiating the log-softmax for action $a_t$ gives the one-hot vector for that action minus the row's probability vector. The resulting episode estimate and ascent update are

$$
D_{s,:}=\sum_{t=0}^{T-1}\mathbf{1}[s_t=s]\,
        \gamma^tG_t\bigl(\mathbf e_{a_t}-\pi_\theta(\cdot\mid s_t)\bigr),
\qquad
\theta_{\mathrm{candidate}}=\theta+\alpha D .
$$

Here $\mathbf e_{a_t}$ is the one-hot vector and $\alpha$ is the learning rate. The outer $\gamma^t$ discounts from the episode start, and $G_t$ discounts relative to the current action. Repeated visits accumulate in the same gradient row using the pre-update policy. The agent checks trajectory lengths, indices, and finite values, then applies the candidate once after validating the table and its update norm. [Return calculation and policy update](../agents/reinforce.py)

### 3. Training Pseudocode

~~~text
Initialize the agent's zero logit table and seeded RNG

TRAIN(env, episodes, run_id):
    Validate episode count
    Start cumulative timer and initialize empty history
    For each episode index from 1 through episodes:
        Reset env and start an empty trajectory
        Repeat:
            Sample an action from the current state's softmax probabilities
            Step env and receive next state, reward, ending flags, and info
            Store the pre-action state, action, and reward
            Advance to the next state
        Until terminated or truncated

        Compute reward-to-go backward from zero continuation
        Sum the observed rewards without discounting
        Initialize a zero gradient table
        For each stored transition t:
            Accumulate gamma^t * G[t] * (one_hot(action) - probabilities)
            in the visited row using the pre-update table
        Form the candidate table using the learning rate
        Compute the L2 norm of the represented candidate-minus-current change
        Validate the candidate and the norm, then replace the table
        Append the episode record to history
    Return history
~~~

### 4. Configuration, Training Records, and Persistence

| Setting | Configured default | Purpose |
|---|---:|---|
| `NUM_STATES` and `NUM_ACTIONS` | 392 and 4 | Dimensions of the policy table |
| `GAMMA` | 0.9 | Discount factor for the objective and reward-to-go |
| `REINFORCE_LEARNING_RATE` | 0.01 | Scale of each episode gradient update |
| `TRAIN_EPISODES` | 5,000 | Default episode budget |
| `SEED` | 42 | Initial state of the agent's action-sampling generator |
| `MAX_STEPS` | 100 | Maximum action attempts per GridWorld episode |

`train(env, episodes=TRAIN_EPISODES, **kwargs)` returns one dictionary per episode. These are configured defaults, with experiment tuning pending. [Configuration](../config.py) · [Training log interface](interfaces.md)

| Fields | Meaning |
|---|---|
| `algorithm`, `run_id`, `seed` | `reinforce`, the caller's run ID or `None`, and the agent seed |
| `progress_unit`, `progress_index` | `episode` and the one-based episode index |
| `episode_reward`, `episode_steps`, `success` | Undiscounted reward sum, attempted actions, and `info["success"]` with `terminated` as the fallback |
| `training_time_seconds` | Cumulative elapsed seconds since the start of the training call, measured with `perf_counter()` |
| `policy_update_norm` | L2 norm of the actual floating-point change in logits |
| `convergence_delta` | `None` pending a shared convergence definition |

`save(path)` writes `theta`, `n_states`, and `n_actions` to a new explicit `.npz` path. The caller creates the parent directory. Saving requires the correct shape and finite real values exactly representable in `float64`, and exclusive creation protects an existing file. `load(path)` uses `allow_pickle=False` and validates the archive keys, dimension metadata, table shape, and finite real values before replacing the table. The restored logits preserve deterministic greedy behavior. Exact stochastic continuation would require restoring RNG state, which the archive omits. [Model persistence](../agents/reinforce.py)

### 5. Complexity and Limitations

Let $S$ be the allocated state count, $A$ the action count, $E$ the number of episodes, $T_e$ the length of episode $e$, and $T_{\max}$ the longest episode. With constant-time steps on the fixed GridWorld map, sampling and gradient accumulation both cost $O(T_e A)$ per episode. The backward return pass costs $O(T_e)$. Initializing the gradient and forming, validating, measuring, and applying the candidate require full-table operations at $O(SA)$ per episode. Total training time is $O(ESA+A\sum_e T_e)$ and peak space is $O(SA+T_{\max}+E)$ including the returned history.

The Monte Carlo estimate can have high variance and depends on complete episodes. Its behavior depends on the learning rate, discount factor, and sampled trajectories. The tabular policy has independent state rows and cannot generalize through shared parameters. A small parameter update gives evidence of limited movement for one episode, and establishing convergence or optimality requires separate evidence.

## Evaluation Metrics

The functions in `evaluation/metrics.py` consume typed records and return new summaries without mutating caller inputs. Supported algorithm IDs are `policy_iteration`, `q_learning`, and `reinforce`. Training rows in one call must share `algorithm`, `run_id`, `seed`, and `progress_unit`, with consecutive one-based `progress_index` values in input order. Standalone training accepts `run_id=None`. The module accepts `episode` for Q-Learning and REINFORCE and `iteration` or `sweep` for Policy Iteration. [Metrics implementation](../evaluation/metrics.py) · [Shared log schemas](interfaces.md)

### 1. Reward, Timing, and Learning Curves

| Function | Inputs and output |
|---|---|
| `sum_rewards(rewards)` | Finite real reward observations in the supplied iterable. Returns $\sum_i r_i$ in undiscounted reward units or `None` for empty input. |
| `total_training_time(records)` | Training rows for one run. Returns the final cumulative `training_time_seconds` in seconds. Available timestamps must be finite, nonnegative, and nondecreasing. Missing intermediate timestamps are allowed. An empty log or missing final timestamp returns `None`. |
| `moving_episode_metrics(records, window)` | Episode training rows and a positive integer window. Returns one point per complete trailing window with run metadata, the ending progress index, `moving_mean_episode_reward`, and `moving_success_rate_percent`. |
| `convergence_diagnostics(records)` | Training rows for one run. Returns points with metadata, the native progress axis, `convergence_delta`, and applicable algorithm diagnostics. Empty input yields an empty list. Missing diagnostics remain `None`. |

For a window of size $w$ ending at episode $i$, let $R_j$ denote the recorded episode reward and $I_j$ be one for success and zero for failure. The first point is at $i=w$.

$$
\overline R_{i,w}=\frac{1}{w}\sum_{j=i-w+1}^{i}R_j,
\qquad
p_{i,w}=\frac{100}{w}\sum_{j=i-w+1}^{i}I_j.
$$

A missing observation makes only its corresponding metric `None` within the window. Empty logs, Policy Iteration planning rows, and windows longer than the episode history yield no curve. For convergence diagnostics, Policy Iteration emits `evaluation_sweeps` and `policy_stable`, Q-Learning emits `epsilon` and `mean_abs_td_error`, and REINFORCE emits `policy_update_norm`. Each uses its native units and progress axis.

### 2. Per-Run Evaluation Summaries

`summarize_evaluation(records, *, training_records=None, mode=None, configuration_id=None)` summarizes one trained model's completed episodes. Required fields are `algorithm`, `run_id`, `seed`, `episode`, `total_reward`, `steps`, `success`, `batteries_collected`, `hazard_encounters`, `terminated`, and `truncated`. Run identity must match across rows, and the run ID must be a nonempty string. Evaluation rows may arrive out of order if their episode numbers are unique and cover 1 through $N$, the number of rows. The optional training log, if nonempty, must match the same algorithm, run ID, and seed.

The output includes the run identity and provenance, plus the following fields. Here $R_i$ is the recorded undiscounted reward.

| Output fields | Calculation and units |
|---|---|
| `episode_count` | $N$ completed episodes |
| `total_reward`, `mean_episode_reward` | $\sum_i R_i$ and $\overline R=\sum_iR_i/N$, in reward units |
| `episode_reward_sample_std` | $\sqrt{\sum_i(R_i-\overline R)^2/(N-1)}$ in reward units, or `None` for one episode |
| `successful_episodes`, `success_rate_percent` | Number of successes and 100 times that count divided by $N$ |
| `mean_episode_steps`, `mean_successful_episode_steps` | Mean attempted actions across all episodes and across successful episodes, respectively. The second is `None` when there are zero successes. |
| `mean_batteries_collected`, `mean_hazard_encounters` | Recorded event totals divided by $N$, in events per episode |
| `terminated_episodes`, `terminated_rate_percent` | Number of goal terminations and 100 times that count divided by $N$ |
| `truncated_episodes`, `truncated_rate_percent` | Number of timeouts and 100 times that count divided by $N$ |
| `total_training_time_seconds` | Final cumulative seconds from the matching training log, or `None` when unavailable |

The function validates finite rewards, integer counts, and Booleans. Each row must have exactly one ending flag, with success matching termination. The action count must be within the GridWorld limit, and a truncated episode must reach that limit. Battery collection is capped by `NUM_BATTERIES`. Battery, hazard, and goal-entry events must fit within the action count. An empty input returns `None`. Standalone summaries can omit both provenance fields. When supplied, `mode` must be `validation` or `final` and `configuration_id` must be a nonempty string.

### 3. Across-Run Aggregation

`aggregate_runs(summaries)` takes per-run summaries sharing an `algorithm`, explicit `mode`, and `configuration_id`. Within a group, each `run_id` and each seed must be unique. The result contains the grouping metadata, `run_count`, and a nested `metrics` mapping with `mean`, `sample_std`, and `n_runs` for each metric. Counts must be integers and percentage values must be in $[0,100]$. Available observations must be finite, and reward totals and means may be negative.

For the $n$ contributing run values $x_i$, each run has equal weight regardless of its evaluation episode count.

$$
\overline x=\frac{1}{n}\sum_{i=1}^{n}x_i,
\qquad
s_x=\sqrt{\frac{\sum_{i=1}^{n}(x_i-\overline x)^2}{n-1}}.
$$

`n_runs` excludes `None` observations and includes measured zeros. Both statistics are `None` at $n=0$. At $n=1$, only the mean is defined. An empty summary iterable yields `None`. Within-run reward variability describes episodes of one trained model. Across-run variability describes differences between independently trained models. Standard deviations of percentages are expressed in percentage points.

### Integration Assumptions

The pipeline must normalize raw CSV inputs into typed records and use consistent metric units and configuration identifiers. The current aggregator rejects shared batch run IDs even across distinct seeds. The integration team still needs to agree whether to use distinct run IDs or identify independently trained models by `(algorithm, run_id, seed)`. The shared experiment conventions, full REINFORCE training runs, and comparative evaluation remain pending. Maryam owns final system integration and comparative experiments. [Shared interfaces](interfaces.md)

### Testing and Verification

The verified post-merge regression suite passed **469 tests**, including **153 REINFORCE tests** and **191 evaluation metrics tests**. The tests cover gradient and return calculations, policy persistence, input validation, missing values, and aggregation. The totals measure software verification. Final experimental performance remains pending. [REINFORCE tests](../tests/test_reinforce.py) · [Evaluation metrics tests](../tests/test_metrics.py)
