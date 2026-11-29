# S.O.S. Presentation Slides — Q-Learning & Shared Game Visualization

**Presenter:** Mennatullah (S03)  
**Assigned Topics:** Q-Learning (Temporal-Difference RL), Experimental Results, and Shared Pygame Visualization

---

## Slide 1 — Q-Learning: Model-Free Temporal-Difference Control

**Key Points:**
- **Paradigm:** Model-free, value-based, off-policy TD(0) control (`agents/q_learning.py`).
- **Representation:** $392 \times 4$ tabular Q-table aligned with shared state encoder `(row, col, battery_mask)`.
- **Core Update Rule:**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma (1 - \mathbb{I}_{\text{term}}) \max_{a'} Q(s', a') - Q(s, a) \right]$$
- **Termination vs. Truncation:**
  - True goal termination (`terminated=True`): **no bootstrapping** ($0$ future value).
  - Step-limit truncation (`truncated=True`, step 100): **bootstraps** $\gamma \max_{a'} Q(s', a')$.
- **Exploration:** $\varepsilon$-greedy with per-episode decay $\varepsilon \leftarrow \max(\varepsilon_{\min}, \varepsilon \cdot \varepsilon_{\text{decay}})$; deterministic smallest-ID tie-breaking at evaluation.

**Speaker Notes:**  
Emphasize that unlike Policy Iteration, Q-Learning never accesses the transition table `P[s][a]`. It discovers the optimal survival strategy purely through interaction with `GridWorldEnv`, while respecting the exact shared interfaces and MDP rules.

---

## Slide 2 — Hyperparameter Validation Sweep (Separate from Final Eval)

**Visual:** `results/figures/final/q_learning_final_v1/q_learning_validation_comparison.png`

| Candidate Config | $\alpha$ | $\varepsilon_{\text{decay}}$ | Val. Reward | Success | Last-500 Train Reward | Episodes to Converge |
|---|---:|---:|---:|---:|---:|---:|
| Default Baseline | 0.10 | 0.995 | 121.0 ± 0.0 | 100% | 120.53 ± 0.08 | 252.8 ± 28.6 |
| **Selected Frozen** | **0.05** | **0.995** | **121.0 ± 0.0** | **100%** | **120.56 ± 0.04** | **252.8 ± 18.0** |
| Higher LR | 0.20 | 0.995 | 121.0 ± 0.0 | 100% | 120.54 ± 0.09 | 236.4 ± 9.7 |
| Faster Decay | 0.10 | 0.990 | 121.0 ± 0.0 | 100% | 120.52 ± 0.14 | 146.4 ± 9.4 |
| Slower Decay | 0.10 | 0.998 | 121.0 ± 0.0 | 100% | 120.56 ± 0.06 | 571.8 ± 33.3 |

**Speaker Notes:**  
Highlight protocol discipline: hyperparameters were tuned exclusively on 50 validation episodes per seed (`mode="validation"`), then frozen before running the separate 100-episode final evaluation (`mode="final"`). All configs reached +121; `lr=0.05, decay=0.995` gave the smoothest late-training stability across all 5 seeds.

---

## Slide 3 — Final Evaluation Results (5 Independent Seeds × 100 Episodes)

**Visuals:**
- `results/figures/final/q_learning_final_v1/q_learning_learning_curve.png`
- `results/figures/final/q_learning_final_v1/q_learning_td_error.png`

**Headline Metrics (`q_learning_final_v1`):**
- **Average Cumulative Reward:** **121.00 ± 0.00** (matches exact global optimum)
- **Success Rate:** **100.0% ± 0.0%** (500 / 500 evaluation episodes)
- **Episode Length:** **12.00 ± 0.00 steps**
- **Batteries Collected:** **2.00 ± 0.00** | **Hazard Encounters:** **0.00 ± 0.00**
- **Exact Value Convergence:** $\hat{V}(s_0) = 45.1179$ across all 5 seeds (`0.000000` error vs. Bellman $V^*(s_0)$)
- **Training Efficiency:** **1.79 ± 0.18 s** for 5,000 episodes (~253 episodes to reach ≥100 rolling reward)

**Speaker Notes:**  
Point out the convergence diagnostics: both mean absolute TD error and episode max $|\Delta Q|$ drop sharply within the first 800 episodes as $\varepsilon$ decays, and the robot reaches the exact mathematical optimum without knowing the map in advance.

---

## Slide 4 — Learned Value Function & Optimal Survival Strategy

**Visual:** `results/figures/final/q_learning_final_v1/q_learning_learned_policy.png`

**Key Insights:**
- Shows the state-value gradient across **battery-mask phases**:
  - **Phase 1 (`mask=000`):** Guides robot down from `(0,0)` ($V=45.1$) to collect battery `(2,0)` (+15).
  - **Phase 2 (`mask=010`):** Smoothly climbs from `40.3 → 45.9 → 52.1 → 59.0 → 66.6 → 75.1 → 84.6 → 95.1` to collect battery `(5,5)` (+15) and exit at `(6,6)` (+100).
- **Why Skip Battery `(0,6)`?** Under $\gamma = 0.9$, the extra detour steps discount the $+100$ goal reward more than the $+15$ battery bonus—Q-Learning automatically discovers this optimal risk-reward trade-off!

**Speaker Notes:**  
This dual-mask heatmap clearly proves why the battery mask is essential in our MDP state representation: the robot's optimal direction changes depending on which batteries have already been collected.

---

## Slide 5 — Shared Pygame Visualization (`environment/visualization.py`)

**Visual:** `results/figures/final/q_learning_final_v1/q_learning_pygame_demo.png`

**Key Features Built for All Three Algorithms:**
- **Plug-and-Play Shared Renderer:** `GridWorldRenderer` works identically for Policy Iteration, Q-Learning, and REINFORCE via `GridWorldEnv(render_mode="human", algorithm_name=..., render_fps=...)`.
- **Custom Sprite Assets (`assets/images/`):** High-contrast Robot, Battery, Hazard, Wall, Safe Exit Portal, and Start Pad PNG sprites (+ automatic vector fallback).
- **Live Telemetry HUD:** Displays active algorithm, status pill, step progress bar, cumulative reward, robot coordinates, batteries collected, hazard count, trajectory breadcrumbs, and map legend.
- **Clean Integration & Headless CI Ready:** Lazy Pygame initialization (zero overhead during training/evaluation), read-only environment access, safe `pygame.QUIT` handling, and 100% passing headless tests (`SDL_VIDEODRIVER=dummy`).

**Speaker Notes:**  
Transition directly into the live or recorded Pygame demonstration showing the trained Q-Learning robot completing the 12-step optimal path with zero hazards and +121 reward.
