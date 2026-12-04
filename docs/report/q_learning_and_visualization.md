# S.O.S. Report Section — Q-Learning & Shared Graphical Visualization

**Author:** Mennatullah (S03)  
**Scope:** Temporal-Difference Reinforcement Learning (`agents/q_learning.py`), Shared Pygame Visualization (`environment/visualization.py`, `assets/images/`), Automated Testing, Validation & Final Experimental Analysis.

---

## 1. Q-Learning Implementation Overview

Tabular Q-Learning was implemented from scratch in `agents/q_learning.py` as `QLearningAgent`, inheriting from the shared `BaseAgent` contract and reusing all shared constants (`NUM_STATES = 392`, `NUM_ACTIONS = 4`, `GAMMA = 0.9`, `TRAIN_EPISODES = 5000`, `EXPERIMENT_SEEDS = (42, 43, 44, 45, 46)`) without modifying any shared environment rules or interfaces.

Key engineering guarantees verified by automated tests (`tests/test_q_learning.py`):

1. **Exact TD(0) Off-Policy Update:** Bootstraps $\gamma \max_{a'} Q(s', a')$ for non-terminal and time-limit-truncated transitions, and strictly disables bootstrapping ($0.0$) upon true goal termination.
2. **Deterministic Tie-Breaking & Reproducibility:** Greedy selection breaks ties by smallest action ID (`LEFT < DOWN < RIGHT < UP`), never mutates parameters during evaluation, and initializes a dedicated NumPy random generator once per independent seed.
3. **Contract-Compliant Logging:** Emits one dictionary per episode matching the shared schema, including `epsilon`, `mean_abs_td_error`, and `convergence_delta` ($\max |\Delta Q|$), while setting non-applicable Policy Iteration and REINFORCE fields to `None`.
4. **Validated `.npz` Persistence:** `save(path)` and `load(path)` persist and strictly validate Q-table shape `(392, 4)` and finiteness, restoring identical greedy behavior across all 392 states.

---

## 2. Hyperparameter Validation Sweep

Before final evaluation, five candidate Q-Learning configurations were evaluated under `mode="validation"` across all five predefined seeds (`42–46`) with `50` deterministic validation episodes per seed (`250` episodes per configuration) on a separate headless `GridWorldEnv(render_mode=None)`.

| Configuration (`run_id`) | $\alpha$ | $\varepsilon_{\text{decay}}$ | Val. Mean Reward (Mean ± SD) | Val. Success Rate | Val. Mean Steps | Last-500 Train Reward (Mean ± SD) | Episodes to Converge (Mean ± SD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `q_learning_val_baseline` (Default) | 0.10 | 0.995 | 121.00 ± 0.00 | 100.0% | 12.00 | 120.53 ± 0.08 | 252.8 ± 28.6 |
| **`q_learning_val_lr005_d0995` (Selected)** | **0.05** | **0.995** | **121.00 ± 0.00** | **100.0%** | **12.00** | **120.56 ± 0.04** | **252.8 ± 18.0** |
| `q_learning_val_lr02_d0995` | 0.20 | 0.995 | 121.00 ± 0.00 | 100.0% | 12.00 | 120.54 ± 0.09 | 236.4 ± 9.7 |
| `q_learning_val_lr01_d0990` | 0.10 | 0.990 | 121.00 ± 0.00 | 100.0% | 12.00 | 120.52 ± 0.14 | 146.4 ± 9.4 |
| `q_learning_val_lr01_d0998` | 0.10 | 0.998 | 121.00 ± 0.00 | 100.0% | 12.00 | 120.56 ± 0.06 | 571.8 ± 33.3 |

**Key Validation Insights:**
- All five configurations reliably discovered the exact globally optimal policy (+121 undiscounted return in 12 steps) across all 5 seeds, demonstrating strong robustness of tabular Q-Learning on the S.O.S. GridWorld.
- Faster exploration decay (`0.990`) converged earliest (146.4 episodes) but showed higher late-training variance (±0.14), whereas slower decay (`0.998`) prolonged exploration unnecessarily (571.8 episodes).
- `lr=0.05, epsilon_decay=0.995` (`q_learning_val_lr005_d0995`) achieved the highest late-training mean reward (120.56) with the lowest cross-seed standard deviation (±0.04) and tight convergence stability (252.8 ± 18.0 episodes), so it was frozen for final evaluation.

![Q-Learning Validation Comparison](../../results/figures/final/q_learning_final_v1/q_learning_validation_comparison.png)

---

## 3. Final Experimental Results

Using the frozen hyperparameters ($\alpha = 0.05, \varepsilon_{\text{start}} = 1.0, \varepsilon_{\min} = 0.01, \varepsilon_{\text{decay}} = 0.995, \gamma = 0.9$, $5{,}000$ training episodes), five fresh agents were trained on seeds `42–46`, saved to `results/models/final/q_learning_final_v1/`, reloaded from disk, and evaluated deterministically for `100` episodes each (`500` total evaluation episodes).

### Per-Seed Final Performance (`q_learning_final_v1`)

| Seed | Eval Mean Reward | Eval Success Rate | Eval Mean Steps | Batteries Collected | Hazard Encounters | Learned $\hat{V}(s_0)$ | $| \hat{V}(s_0) - V^*(s_0) |$ | Train Time (s) | Episodes to Converge |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 121.00 | 100.0% | 12.00 | 2.00 | 0.00 | 45.1179 | 0.000000 | 1.93 | 246 |
| 43 | 121.00 | 100.0% | 12.00 | 2.00 | 0.00 | 45.1179 | 0.000000 | 1.65 | 230 |
| 44 | 121.00 | 100.0% | 12.00 | 2.00 | 0.00 | 45.1179 | 0.000000 | 2.00 | 279 |
| 45 | 121.00 | 100.0% | 12.00 | 2.00 | 0.00 | 45.1179 | 0.000000 | 1.80 | 259 |
| 46 | 121.00 | 100.0% | 12.00 | 2.00 | 0.00 | 45.1179 | 0.000000 | 1.57 | 250 |
| **Mean ± SD** | **121.00 ± 0.00** | **100.0% ± 0.0%** | **12.00 ± 0.00** | **2.00 ± 0.00** | **0.00 ± 0.00** | **45.1179 ± 0.0000** | **0.000000** | **1.79 ± 0.18** | **252.8 ± 18.0** |

### Behavioral & Mathematical Analysis

1. **Exact Global Optimality Without a Model:** Solving the underlying MDP Bellman optimality equations yields $V^*(s_0) = 45.1179$ with optimal undiscounted return $+121$ in 12 steps. All five Q-Learning seeds matched $V^*(s_0)$ to six decimal places (`abs error = 0.000000`) purely from online trial-and-error interaction.
2. **Economic Trade-Off on Battery `(0, 6)`:** The learned optimal path collects 2 of the 3 batteries—`(2, 0)` and `(5, 5)`—while intentionally skipping the upper-right battery `(0, 6)`:
   $$(0,0) \to (1,0) \to (2,0)_{+15} \to (2,1) \to (3,1) \to (4,1) \to (4,2) \to (4,3) \to (5,3) \to (5,4) \to (5,5)_{+15} \to (6,5) \to (6,6)_{+100}$$
   Under $\gamma = 0.9$, detouring to `(0, 6)` delays the $+100$ Safe Exit reward by too many discounted steps, yielding a strictly lower discounted return than collecting the two batteries lying directly along the minimum-length safe corridor.
3. **Rapid, Stable Convergence:** Across all 5 seeds, rolling 50-episode training success reaches 100% around episode ~250, mean episode length drops from ~90 steps to 12 steps, and both mean absolute TD error and episode max $|\Delta Q|$ collapse smoothly toward zero as $\varepsilon$ decays to `0.01`.

![Q-Learning Learning Curve](../../results/figures/final/q_learning_final_v1/q_learning_learning_curve.png)

![Q-Learning TD Error and Convergence Delta](../../results/figures/final/q_learning_final_v1/q_learning_td_error.png)

![Q-Learning Exploration Schedule and Episode Length](../../results/figures/final/q_learning_final_v1/q_learning_epsilon_and_steps.png)

![Q-Learning Learned Value Function and Policy](../../results/figures/final/q_learning_final_v1/q_learning_learned_policy.png)

---

## 4. Shared Pygame Visualization Design

To enable consistent live demonstrations across Policy Iteration, Q-Learning, and REINFORCE, `GridWorldRenderer` was implemented in `environment/visualization.py` along with custom high-resolution PNG sprite assets in `assets/images/` (`robot.png`, `battery.png`, `hazard.png`, `wall.png`, `goal.png`, `start.png`).

### Architecture & Contract Compliance
- **Zero Headless Overhead:** Pygame is initialized lazily only upon the first `render(env)` call when `GridWorldEnv(render_mode="human")` is active; headless training and evaluation (`render_mode=None`) never initialize Pygame.
- **Read-Only State Observation:** The renderer reads `env.state`, `env.algorithm_name`, `env.render_fps`, `env.step_count`, `env.cumulative_reward`, `env.hazard_encounters`, `env.terminated`, and `env.truncated` without mutating any environment state or termination flags.
- **Window Event Lifecycle:** Handles `pygame.QUIT` and `ESC` cleanly by releasing resources and returning `False` so external replay loops terminate gracefully while preserving environment flags.
- **Visual Clarity:** Renders the 7×7 grid with coordinate axes, custom sprites (with automatic vector-shape fallback if image files are missing), live trajectory breadcrumbs, collected-battery indicators, an end-of-episode status banner positioned outside the grid, and a telemetry side panel displaying algorithm name, step progress bar, cumulative reward, robot position, battery count, hazard encounters, and map legend.

![Pygame Visualization Demo](../../results/figures/final/q_learning_final_v1/q_learning_pygame_demo.png)

---

## 5. Verification Summary

All automated unit and integration tests pass under headless CI conditions (`SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`):
- `tests/test_q_learning.py`: Verifies `BaseAgent` inheritance, hyperparameter validation, greedy tie-breaking, $\varepsilon$-greedy exploration, TD bootstrapping vs. terminal zero-bootstrapping, truncation bootstrapping, per-episode $\varepsilon$ decay, shared training-log schema, wall/terminal zero preservation, seed reproducibility, policy learning, and `.npz` persistence validation.
- `tests/test_visualization.py`: Verifies lazy Pygame initialization, sprite asset presence, `GridWorldEnv(render_mode="human")` integration, state immutability during rendering, battery/hazard/goal/truncation frame rendering, `pygame.QUIT` handling, idempotent `close()`, and vector fallback rendering.
