# S.O.S. — Algorithm Design

> This document specifies the design of the Reinforcement Learning algorithms implemented from scratch for the S.O.S. (Self-Optimizing Survival) 7×7 GridWorld environment.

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
