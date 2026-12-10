# S.O.S. — Self-Optimizing Survival Game

**Learn. Adapt. Survive.**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Reinforcement Learning](https://img.shields.io/badge/Reinforcement-Learning-orange)
![Pygame](https://img.shields.io/badge/Pygame-2D_Game-green)
![Tests](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/actions/workflows/tests.yml/badge.svg)
![Status](https://img.shields.io/badge/Status-Final_Delivery-yellow)

## 1. Project Overview

S.O.S. (Self-Optimizing Survival) is a custom 2D survival game powered by Reinforcement Learning. An autonomous robot navigates a grid, avoids obstacles and hazards, collects batteries, and reaches a safe destination while maximizing cumulative reward. The project compares three reinforcement learning algorithms in a shared environment using a unified training, evaluation, and experiment pipeline.

## 2. Project Objectives

- Design a custom 2D game and formulate it as a Markov Decision Process (MDP).
- Implement three reinforcement learning algorithms from scratch.
- Train and evaluate agents under consistent environmental conditions.
- Compare performance, convergence, learning efficiency, and variability.
- Visualize agent behavior and experimental results.
- Maintain a collaborative, tested, and documented codebase.

## 3. Game Environment

The environment is a deterministic 7 × 7 GridWorld with a fixed start (0, 0), goal (6, 6), three collectible batteries, walls, and hazards. The encoded state space contains 392 states (49 positions × 8 battery masks), including wall and unreachable states. Four actions are available: left (0), down (1), right (2), and up (3). Episodes end at the goal or are truncated at 100 steps.

| Component | Description |
|---|---|
| Robot | Learning agent |
| Empty cell | Traversable position |
| Wall | Blocks movement |
| Hazard | Penalizes the agent |
| Battery | Collectible with a positive reward, collected once per episode |
| Safe exit | Terminal goal |

| Event | Reward |
|---|---:|
| Reaching the safe exit | +100 |
| Collecting a new battery | +15 |
| Entering a hazard | -20 |
| Invalid movement or collision | -5 |
| Normal movement | -1 |

See [Environment Design](docs/environment_design.md) and [System Interfaces](docs/interfaces.md) for the environment contract.

## 4. Reinforcement Learning Algorithms

| Algorithm | CLI identifier | Approach |
|---|---|---|
| Policy Iteration | `policy_iteration` | Model-based dynamic programming |
| Q-Learning | `q_learning` | Model-free, off-policy temporal difference learning |
| REINFORCE | `reinforce` | Model-free, on-policy Monte Carlo policy gradient |

Policy Iteration alternates policy evaluation and improvement using the known MDP. Q-Learning updates tabular action values through interaction and epsilon-greedy exploration. REINFORCE updates a parameterized policy using discounted episode returns. All three expose shared training, action selection, and model persistence interfaces.

## 5. Evaluation Metrics

The shared metrics implementation (`evaluation/metrics.py`) computes undiscounted episode reward, success rate, episode length, successful episode length, battery collection, hazard encounters, termination and truncation rates, and training time. Learning curves use complete trailing windows; algorithm-specific convergence diagnostics retain their native progress axes.

Final comparisons use equally weighted independent training runs, reporting mean, sample standard deviation (ddof=1), and valid run count. Undefined metrics remain missing rather than becoming zero. Evaluation uses deterministic action selection without training updates.

## 6. Technologies and Tools

Python 3.11 is the supported setup and CI baseline. Dependencies are pinned in `requirements.txt`.

| Technology | Version / purpose |
|---|---|
| NumPy | 2.4.6 — numerical computations |
| Gymnasium | 1.4.0 — environment interface |
| Pygame | 2.6.1 — visualization |
| Matplotlib | 3.11.2 — plots |
| Pandas | 3.1.1 — data processing |
| Pytest | 9.2.0 — automated tests |
| Git / GitHub | Version control and collaboration |
| GitHub Actions | Continuous integration |

## 7. Repository Structure

```text
SOS-Self-Optimizing-Survival-Game/
├── .github/                 # CI, issue and PR templates
├── agents/                  # Base agent and three RL implementations
│   ├── base_agent.py
│   ├── policy_iteration.py
│   ├── q_learning.py
│   └── reinforce.py
├── environment/
│   ├── gridworld.py
│   ├── maps.py
│   ├── mdp.py
│   ├── state_encoder.py
│   └── visualization.py
├── training/
│   └── train.py
├── evaluation/
│   ├── evaluate.py
│   ├── metrics.py
│   └── plots.py
├── experiments/
│   ├── run_experiments.py
│   ├── validate_results.py
│   ├── compare_results.py
│   ├── policy_iteration/    # Configurations and experiment script
│   ├── q_learning/          # Experiment configurations
│   └── reinforce/           # Configurations and technical analysis
├── results/
│   ├── models/
│   ├── training_logs/
│   ├── evaluation_logs/
│   ├── metrics/
│   └── figures/
├── assets/images/
├── tests/                   # Unit, integration and results tests
│   ├── test_game_menu.py
├── docs/
│   ├── environment_design.md
│   ├── algorithm_design.md
│   ├── interfaces.md
│   ├── experiment_protocol.md
│   ├── diagrams/
│   ├── report/
│   └── presentation/
├── config.py
├── main.py
├── game_menu.py
├── requirements.txt
├── pytest.ini
├── CONTRIBUTING.md
├── CONTRIBUTIONS.md
└── README.md
```

Each results category has `validation/` and `final/` subdirectories. Package initialization files and individual assets are omitted from this overview for readability.

## 8. Installation and Setup

Install Git and Python 3.11, or use Conda. Access to a private repository requires an accepted collaborator invitation.

```bash
git clone https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game.git
cd SOS-Self-Optimizing-Survival-Game
```

Choose one environment setup method.

**Conda (Windows PowerShell or a Conda-enabled shell):**

```bash
conda create -n sos_game python=3.11 -y
conda activate sos_game
```

**Virtual environment (Windows PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Virtual environment (Linux/macOS):**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install and verify dependencies inside the activated environment:

```bash
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -v
```

Run commands from the repository root. Training, evaluation, and plotting are headless; graphical demonstrations require a working display.

## 9. Command-Line Interface

```bash
python main.py --help
python main.py train --help
python main.py evaluate --help
python main.py experiment --help
python main.py plot --help
python main.py demo --help
python main.py play --help
```

The following examples use a separate `local_results` directory for new experiments. Use fresh run and experiment IDs on repeated execution; existing artifacts are not overwritten. The official dataset remains in `results/`.

### 9.1 Train an agent

```bash
python main.py train --algorithm q_learning --seed 42 --mode validation --episodes 5000 --run-id readme_q_train --results-dir local_results
python main.py train --algorithm policy_iteration --seed 42 --mode validation --run-id readme_pi_train --results-dir local_results
python main.py train --algorithm reinforce --seed 42 --mode validation --episodes 5000 --run-id readme_r_train --results-dir local_results
```

Training saves a model, training CSV, and configuration JSON. `--hyperparameters` accepts a JSON configuration file; individual training uses the algorithm's parameter mapping. Policy Iteration uses its convergence tolerance and iteration/sweep caps rather than an episode budget.

### 9.2 Evaluate a saved model

After running the Q-Learning training example above:

```bash
python main.py evaluate --algorithm q_learning --seed 42 --mode validation --model local_results/models/validation/readme_q_train/q_learning_seed42.npz --config local_results/metrics/validation/readme_q_train/config.json --episodes 50 --run-id readme_q_train --results-dir local_results
```

Use matching algorithm, seed, mode, model, and configuration. Evaluation saves episode logs and run metrics. Final evaluation requires 100 episodes and model integrity verification.

### 9.3 Run a quick integration experiment

```bash
python main.py experiment --mode validation --algorithms policy_iteration q_learning reinforce --seeds 42 --training-episodes 10 --evaluation-episodes 5 --experiment-id readme_smoke --results-dir local_results --plots --window 5
```

This is a smoke test, not a scientific benchmark. Low rewards or failed policies after ten episodes are expected possibilities.

### 9.4 Run validation experiments

```bash
python main.py experiment --mode validation --algorithms q_learning --seeds 42 43 44 45 46 --training-episodes 5000 --evaluation-episodes 50 --hyperparameters experiments/q_learning/q_base.json --experiment-id readme_q_validation --results-dir local_results --plots --window 50
```

Experiment hyperparameter JSON files use algorithm identifiers as top-level keys. The checked-in configurations in `experiments/policy_iteration/`, `experiments/q_learning/`, and `experiments/reinforce/` provide the candidate settings. Compare validation results before freezing final settings.

### 9.5 Run final experiments

The following commands use the selected final configurations. They create new experiments outside the official dataset.

```bash
python main.py experiment --mode final --algorithms policy_iteration --seeds 42 43 44 45 46 --training-episodes 5000 --evaluation-episodes 100 --hyperparameters experiments/policy_iteration/pi_final.json --experiment-id readme_pi_final --results-dir local_results --plots --window 50
python main.py experiment --mode final --algorithms q_learning --seeds 42 43 44 45 46 --training-episodes 5000 --evaluation-episodes 100 --hyperparameters experiments/q_learning/q_final.json --experiment-id readme_q_final --results-dir local_results --plots --window 50
python main.py experiment --mode final --algorithms reinforce --seeds 42 43 44 45 46 --training-episodes 5000 --evaluation-episodes 100 --hyperparameters experiments/reinforce/reinforce_final.json --experiment-id readme_r_final --results-dir local_results --plots --window 50
```

Final mode requires the predefined seeds, explicit hyperparameters, and fixed experiment budgets. The 5000-episode budget applies to Q-Learning and REINFORCE; Policy Iteration stops according to its own convergence criteria and caps.

### 9.6 Plot an existing experiment

Create an experiment without `--plots`, then generate its figures:

```bash
python main.py experiment --mode validation --algorithms q_learning --seeds 42 --training-episodes 100 --evaluation-episodes 5 --experiment-id readme_plot_example --results-dir local_results
python main.py plot --mode validation --experiment-id readme_plot_example --results-dir local_results --window 50
```

Plotting requires a completed experiment and an unused figure output directory.

### 9.7 Demonstrate trained policies

Replay the saved official seed-42 policies with Pygame (no retraining):

```bash
python main.py demo --algorithm policy_iteration --seed 42 --model results/models/final/pi_final_v1_policy_iteration_seed42/policy_iteration_seed42.npz --config results/metrics/final/pi_final_v1_policy_iteration_seed42/config.json --episodes 1 --fps 5
python main.py demo --algorithm q_learning --seed 42 --model results/models/final/q_learning_unified_final_v1_q_learning_seed42/q_learning_seed42.npz --config results/metrics/final/q_learning_unified_final_v1_q_learning_seed42/config.json --episodes 1 --fps 5
python main.py demo --algorithm reinforce --seed 42 --model results/models/final/reinforce_final_v1_reinforce_seed42/reinforce_seed42.npz --config results/metrics/final/reinforce_final_v1_reinforce_seed42/config.json --episodes 1 --fps 5
```

Close the Pygame window to stop a demonstration. To observe an unsuccessful REINFORCE policy, use seed 43 and the corresponding seed-43 model and configuration paths.


#### Interactive Graphical Game Menu

The S.O.S. system also provides an interactive Pygame main menu for selecting and replaying officially trained agents without manually specifying model and configuration paths.

Launch the graphical menu:

```bash
python main.py play
```

Customize the simulation speed:

```bash
python main.py play --fps 10
```

The graphical menu supports:

- Selection of Policy Iteration, Q-Learning, or REINFORCE.
- Selection of training seeds from 42 to 46.
- Automatic loading of the corresponding official final trained model.
- SHA-256 model integrity verification before execution.
- Deterministic policy execution using the shared GridWorld renderer.
- Automatic return to the main menu after mission completion or interruption.
- Algorithm, seed, and model identification in the terminal output.

**Menu controls**

| Control | Function |
|---|---|
| Mouse | Select algorithm, seed, or button |
| Up / Down | Change algorithm |
| Left / Right | Change training seed |
| Enter | Start mission |
| Escape during mission | Return to main menu |
| Close mission window | Return to main menu |
| Escape in main menu | Exit application |
| Exit Game button | Exit application |

The graphical menu reuses the existing saved-model demonstration pipeline. It does not retrain agents, modify trained models, or overwrite experimental results.

All 15 official final models are available through the menu. Mission outcomes depend on the selected trained policy and seed, including the unsuccessful REINFORCE policies observed in the final experiments.

### 9.8 Validate the official results

```bash
python -m experiments.validate_results
```

The validator checks the official experiment inventory, manifests, completion markers, configurations, model hashes, raw logs, run metrics, aggregate statistics, and final configuration matches against validation candidates. It expects the official dataset, not an arbitrary smoke-test directory. `--results-dir` selects another root containing that dataset.

### 9.9 Regenerate the final comparison

```bash
python -m experiments.compare_results --comparison-id readme_comparison
```

This validates the official dataset and regenerates final comparison tables and figures without retraining. It writes new comparison directories under `results/metrics/final/` and `results/figures/final/`. Choose an unused ID; do not reuse `comparison_v1`. Use `--results-dir` to select another copy of the official dataset if needed.

## 10. Experimental Protocol

| Setting | Official protocol |
|---|---|
| Seeds | 42, 43, 44, 45, 46 |
| Discount factor | 0.9 |
| Maximum episode length | 100 steps |
| Q-Learning / REINFORCE training | 5000 episodes per run |
| Policy Iteration | Convergence or configured caps |
| Validation evaluation | 50 episodes per run |
| Final evaluation | 100 episodes per run |
| Moving window | 50 episodes |
| Rendering during training/evaluation | Disabled |

Selected final settings: PI theta=1e-8, max evaluation sweeps=1000, max policy iterations=100; Q-Learning learning rate=0.2, epsilon start=1, minimum=0.01, decay=0.995; REINFORCE learning rate=0.005.

The official dataset contains 12 validation experiments (60 runs) and three final experiments (15 runs). Final comparisons exclude validation runs. See [Experiment Protocol](docs/experiment_protocol.md) for the methodology.

## 11. Results and Output Locations

`<mode>` is `validation` or `final`; `<run_id>` identifies one training run; `<experiment_id>` identifies a multi-seed experiment. Experiment-generated run IDs follow `<experiment_id>_<algorithm>_seed<seed>`.

| Artifact | Path relative to results root |
|---|---|
| Model | `models/<mode>/<run_id>/<algorithm>_seed<seed>.npz` |
| Training log | `training_logs/<mode>/<run_id>/<algorithm>_seed<seed>_training.csv` |
| Evaluation log | `evaluation_logs/<mode>/<run_id>/<algorithm>_seed<seed>_evaluation.csv` |
| Run configuration | `metrics/<mode>/<run_id>/config.json` |
| Run metrics | `metrics/<mode>/<run_id>/<algorithm>_metrics.csv` |
| Experiment metadata and tables | `metrics/<mode>/<experiment_id>/` |
| Experiment figures | `figures/<mode>/<experiment_id>/` |
| Cross-algorithm tables | `metrics/final/<comparison_id>/` |
| Cross-algorithm figures | `figures/final/<comparison_id>/` |

Experiment metadata directories contain `experiment_config.json`, `run_summaries.csv`, `comparative_metrics.csv`, `aggregate_metrics.json`, `run_artifacts.json`, and `completion.json`. A completion marker is written only after successful experiment completion. Failed runs can leave partial artifacts; use a new ID rather than overwriting them.

Official final experiment IDs:

- `pi_final_v1`
- `q_learning_unified_final_v1`
- `reinforce_final_v1`

The official comparison is available in [comparison metrics](results/metrics/final/comparison_v1/) and [comparison figures](results/figures/final/comparison_v1/). Its metrics directory contains `run_summaries.csv`, `comparative_metrics.csv`, `aggregate_metrics.json`, `comparison_config.json`, and `completion.json`. The figures directory contains six comparative plots and six learning/convergence plots.

## 12. Final Experimental Results

Mean ± sample standard deviation across five training runs per algorithm (100 evaluation episodes per run).

| Metric | Policy Iteration | Q-Learning | REINFORCE |
|---|---:|---:|---:|
| Episode reward | 121 ± 0 | 121 ± 0 | -43 ± 91.68 |
| Success rate (%) | 100 ± 0 | 100 ± 0 | 20 ± 44.72 |
| Episode steps | 12 ± 0 | 12 ± 0 | 82.4 ± 39.35 |
| Recorded training time (s) | 0.0187 ± 0.0008 | 1.6375 ± 0.2797 | 25.0068 ± 9.4527 |
| Batteries collected | 2 ± 0 | 2 ± 0 | 1.2 ± 0.4472 |
| Hazard encounters | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| Truncation rate (%) | 0 ± 0 | 0 ± 0 | 80 ± 44.72 |

PI and Q-Learning achieved identical observed final task performance across all tested seeds. REINFORCE succeeded only for seed 42. All successful final episodes reached the goal in 12 steps. These observations do not establish global optimality or generalization to unseen maps.

[Reward comparison](results/figures/final/comparison_v1/mean_episode_reward.png) · [Success rate](results/figures/final/comparison_v1/success_rate_percent.png) · [Learning curves](results/figures/final/comparison_v1/moving_mean_episode_reward.png)

## 13. Testing and Continuous Integration

```bash
python -m pytest -v
python -m pytest tests/test_metrics.py -v
python -m pytest tests/test_training.py tests/test_evaluation.py tests/test_integration.py -v
python -m pytest tests/test_experiments.py tests/test_plots.py -v
python -m pytest tests/test_results_validation.py tests/test_results_comparison.py -v
```

The suite covers setup, environment, state encoding, MDP, base agent, all algorithms, visualization, training, evaluation, metrics, experiment automation, plotting, integration, saved-results validation, and final comparison. GitHub Actions (`.github/workflows/tests.yml`) runs tests on branch pushes and pull requests targeting main using Python 3.11 and headless rendering settings.

For headless testing on Windows PowerShell when a display is unavailable:

```powershell
$env:SDL_VIDEODRIVER = "dummy"
$env:SDL_AUDIODRIVER = "dummy"
$env:MPLBACKEND = "Agg"
python -m pytest -v
```

Use a normal display environment for Pygame demos (remove the dummy SDL settings first).

#### Graphical Menu Verification

The graphical menu is covered by 105 additional automated tests in `tests/test_game_menu.py`.

The tests cover:

- Final model and configuration path resolution.
- Input validation and missing-file handling.
- Algorithm and seed selection.
- Mouse and keyboard interactions.
- Menu event handling and resource lifecycle management.
- CLI integration.
- SHA-256 integrity verification of all 15 official final models.
- Headless execution of all 15 trained policies against their expected final outcomes.

Run the graphical menu tests:

```bash
python -m pytest tests/test_game_menu.py -v
```

Latest local verification results:

| Verification | Result |
|---|---:|
| Existing automated tests | 854 passed |
| Graphical menu tests | 105 passed |
| Full regression suite | 959 passed |
| Official final model integrity | 15/15 passed |
| Official final model execution | 15/15 passed |
| Failed tests | 0 |

Manual GUI testing also verified algorithm and seed selection, mission execution, keyboard and mouse controls, automatic menu reopening, and application exit.

The full regression suite completed successfully in 70.73 seconds in the local development environment.

## 14. Reproducibility and Experimental Limitations

Saved models, raw logs, configuration identifiers, seeds, hyperparameters, source/software metadata, and SHA-256 model hashes support traceability. The official results were validated, and the integrated pipeline and comparison regeneration were verified in a fresh clone. This is not a claim that all final models were independently retrained from scratch.

- The environment and final action selection are deterministic; repeated evaluation episodes are not independent training trials.
- Five training seeds and a limited hyperparameter search constrain generalization.
- Training time measures the training call, excluding evaluation, plotting, and serialization. Hardware and software environments differ, so recorded times are descriptive rather than controlled speed benchmarks.
- PI iterations and model-free episodes are different work units; equal episode budgets need not imply equal environment interactions.
- Final source metadata reports dirty working trees. Generated artifacts may explain this, but clean source snapshots cannot be confirmed from that flag alone.
- Empirical stabilization and successful paths do not prove global optimality or performance on unseen environments.

## 15. Team Members and Personal Branches

| ID | Team Member | Personal Branch |
|---|---|---|
| S01 | Menna Abdo | `menna-abdo` |
| S02 | Maryam | `maryam` |
| S03 | Mennatullah | `mennatullah` |
| S04 | Menna Osama | `menna-osama` |
| S05 | Catherine | `catherine` |

The `main` branch represents the stable integrated project. Personal branches are maintained throughout the project and should not be deleted after merging.

## 16. Development Workflow

```mermaid
flowchart TD
    A[Personal Branch] --> B[Implement Assigned Task]
    B --> C[Run Local Tests]
    C --> D[Commit and Push]
    D --> E[Create Pull Request to Main]
    E --> F[Automated CI Tests]
    F --> G{Tests Passed?}
    G -->|No| H[Fix Issues]
    H --> C
    G -->|Yes| I[Code Review]
    I --> J{Approved and Conflict-Free?}
    J -->|No| H
    J -->|Yes| K[Merge into Main]
    K --> L[Synchronize Personal Branch]
```

Replace `YOUR-BRANCH` with your assigned branch.

```bash
git fetch origin
git switch YOUR-BRANCH
git pull origin YOUR-BRANCH
git merge origin/main
```

After implementing an assigned task, run tests, inspect changes, stage only intended files, commit, and push.

```bash
python -m pytest -v
git status
git add README.md
git commit -m "docs: update project documentation"
git push origin YOUR-BRANCH
```

Create a pull request with base `main` and compare your personal branch. Include a description, related tasks, and test results. All tests must pass, at least one other team member must approve, conflicts and review comments must be resolved, and relevant documentation and contribution records must be updated. Direct pushes to `main` are not allowed during team development.

After merging:

```bash
git fetch origin
git switch YOUR-BRANCH
git merge origin/main
git push origin YOUR-BRANCH
```

## 17. Project Documentation

| Document | Description |
|---|---|
| [Environment Design](docs/environment_design.md) | Game rules and transitions |
| [Algorithm Design](docs/algorithm_design.md) | RL algorithm designs |
| [System Interfaces](docs/interfaces.md) | Shared integration contracts |
| [Experiment Protocol](docs/experiment_protocol.md) | Experimental methodology |
| [Diagrams](docs/diagrams/) | Environment and algorithm visualizations |
| [Report contributions](docs/report/) | Technical report material |
| [Presentation contributions](docs/presentation/) | Slide material |
| [Contributing Guidelines](CONTRIBUTING.md) | Collaboration rules |
| [Team Contributions](CONTRIBUTIONS.md) | Individual contributions and reviews |

## 18. Project Roadmap

- [x] Repository, dependencies, personal branches, and CI setup.
- [x] Environment design and shared interfaces.
- [x] GridWorld, MDP, state encoding, and visualization.
- [x] Policy Iteration, Q-Learning, and REINFORCE implementations.
- [x] Unified training, evaluation, and experiment pipelines.
- [x] Functional and integration testing.
- [x] Validation and final comparative experiments.
- [x] Automated results validation and comparative figures.
- [x] Fresh clone verification and trained-policy demonstrations.
- [ ] Final team review and metrics confirmation.
- [ ] Final documentation and contribution records.
- [ ] Complete final project report.
- [ ] Complete final presentation.

Repository administration settings, including branch protection, should be confirmed by the repository owner.

## 19. Academic Information

| Information | Details |
|---|---|
| University | Alamein International University |
| Course | Advanced Machine Learning |
| Course Code | AIE322 |
| Semester | Fall 2026 |
| Project Type | Reinforcement Learning Game |
| Team Size | 5 Members |

## 20. Project Status

**Final delivery in progress.** The integrated implementation, official experiments, automated verification, and comparative results are available. Final team review, documentation, report, and presentation remain part of the delivery process.

---

**S.O.S. — Self-Optimizing Survival**

*Learn. Adapt. Survive.*
