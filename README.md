# S.O.S. — Self-Optimizing Survival Game

### Learn. Adapt. Survive.

A Reinforcement Learning-powered 2D survival game where an autonomous robot learns to navigate its environment, avoid hazards, collect resources, and reach a safe destination.

---

## 🎮 Project Overview

**S.O.S. (Self-Optimizing Survival)** is a custom 2D GridWorld survival game developed using Python and Pygame.

The project applies and compares three Reinforcement Learning algorithms to solve the same survival mission. Each agent learns or computes a strategy to navigate the environment, collect batteries, avoid hazards, and reach the safe exit while maximizing its cumulative reward.

The project provides a unified pipeline for training, evaluating, comparing, and visualizing the performance of different RL algorithms.

## ✨ Key Features

- Custom 2D GridWorld environment.
- Three Reinforcement Learning algorithms implemented from scratch.
- Multiple training seeds and experimental configurations.
- Interactive graphical menu for selecting algorithms and trained agents.
- Automated training and evaluation pipelines.
- Performance metrics, learning curves, and comparison plots.
- Saved trained models with SHA-256 integrity verification.
- Automated testing and GitHub Actions Continuous Integration.

## 🕹️ Game Environment

The game uses a deterministic **7 × 7 GridWorld**.

The robot starts at the top-left corner and must reach the safe exit at the bottom-right corner while navigating obstacles and hazards.

| Component | Description |
|---|---|
| 🤖 Robot | Learning agent |
| ⬜ Empty Cell | Traversable position |
| 🧱 Wall | Blocks movement |
| ⚠️ Hazard | Penalizes the agent |
| 🔋 Battery | Collectible resource |
| 🏁 Safe Exit | Terminal goal |

### Reward System

| Event | Reward |
|---|---:|
| Reaching the safe exit | +100 |
| Collecting a new battery | +15 |
| Entering a hazard | -20 |
| Invalid movement or collision | -5 |
| Normal movement | -1 |

**Environment Specifications:**
- Grid size: 7 × 7.
- State space: 392 encoded states.
- Actions: Left, Down, Right, Up.
- Maximum episode length: 100 steps.
- Three collectible batteries.

## 🧠 Reinforcement Learning Algorithms

The project implements and compares three algorithms:

### 1. Policy Iteration
A model-based Dynamic Programming algorithm that repeatedly performs policy evaluation and policy improvement using the known environment model.

### 2. Q-Learning
A model-free, off-policy Temporal Difference algorithm that learns action values through interaction with the environment using epsilon-greedy exploration.

### 3. REINFORCE
A model-free, on-policy Monte Carlo policy-gradient algorithm that updates a parameterized policy using discounted episode returns.

All three algorithms share unified interfaces for training, action selection, and model persistence.

---

## 🎥 Demo Videos

The following demonstrations showcase the trained agents under different experimental conditions.

### Demo 1 — Original Environment (Seed 42)

Demonstrates all three Reinforcement Learning algorithms in the original game environment using Seed 42.

[▶ Watch Demo 1](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/releases/download/v1.0.0/Original.Environment.Seed.42.mp4)




### Demo 2 — Original Environment (Seeds 43–46)

Demonstrates all three algorithms across the remaining four training seeds (43, 44, 45, and 46), using the original environment.

[▶ Watch Demo 2](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/releases/download/v1.0.0/Original.Environment.Seeds.43.46.mp4)



### Demo 3 — Modified Environments (Seed 42)

Demonstrates all three algorithms using Seed 42 across three modified environment configurations, showcasing their behavior under different game conditions.

[▶ Watch Demo 3](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/releases/download/v1.0.0/Modified.Environments.Seed.42.mp4)







---

## 📊 Experimental Results

The final experiments compare the three algorithms across five independent training seeds:

**Seeds:** 42, 43, 44, 45, 46

Each final run was evaluated over 100 episodes.

### Final Performance Comparison

| Metric | Policy Iteration | Q-Learning | REINFORCE |
|---|---:|---:|---:|
| Episode Reward | 121 ± 0 | 121 ± 0 | -43 ± 91.68 |
| Success Rate | 100% | 100% | 20% |
| Episode Steps | 12 ± 0 | 12 ± 0 | 82.4 ± 39.35 |
| Training Time (s) | 0.0187 | 1.6375 | 25.0068 |
| Batteries Collected | 2 | 2 | 1.2 |
| Hazard Encounters | 0 | 0 | 0 |

*Values represent mean ± sample standard deviation across five training runs, except training time, which is also reported as mean ± standard deviation in the detailed experimental results.*

### Key Findings

- Policy Iteration and Q-Learning achieved a 100% success rate across all tested seeds.
- Both algorithms achieved an average episode reward of 121.
- REINFORCE achieved a 20% success rate, succeeding only with Seed 42.
- All successful final episodes reached the goal in 12 steps.

These results describe performance in the tested environment and do not establish generalization to unseen maps or global optimality.

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| NumPy | Numerical computations |
| Gymnasium | Environment interface |
| Pygame | Game development and visualization |
| Matplotlib | Performance visualization |
| Pandas | Data processing |
| Pytest | Automated testing |
| Git & GitHub | Version control and collaboration |
| GitHub Actions | Continuous Integration |

## 📁 Project Structure

```text
SOS-Self-Optimizing-Survival-Game/
│
├── agents/              # RL algorithms and base agent
├── environment/         # GridWorld, MDP, state encoding
├── training/            # Training pipeline
├── evaluation/          # Evaluation, metrics, and plots
├── experiments/         # Experiment configurations and scripts
├── results/             # Models, logs, metrics, and figures
├── assets/              # Game assets and images
├── tests/               # Automated test suite
├── docs/                # Technical documentation
│
├── main.py              # Main CLI entry point
├── game_menu.py         # Interactive graphical menu
├── config.py            # Configuration settings
├── requirements.txt     # Project dependencies
└── README.md
```

## 🚀 Installation & Setup

### Prerequisites

- Python 3.11
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game.git

cd SOS-Self-Optimizing-Survival-Game
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -m pip check
python -m pytest -v
```

## ▶️ Running the Game

### Launch the Interactive Game Menu

```bash
python main.py play
```

To customize the simulation speed:

```bash
python main.py play --fps 10
```

### Menu Features

- Select between Policy Iteration, Q-Learning, and REINFORCE.
- Select training seeds from 42 to 46.
- Automatically load the corresponding official trained model.
- Verify model integrity before execution.
- Watch the agent complete its mission.
- Return to the main menu after each mission.

### Train an Agent

Example using Q-Learning:

```bash
python main.py train --algorithm q_learning --seed 42 --mode validation --episodes 5000 --run-id my_run --results-dir local_results
```

### Evaluate a Trained Agent

```bash
python main.py evaluate --help
```

### Run Experiments

```bash
python main.py experiment --help
```

### Generate Comparison Plots

```bash
python main.py plot --help
```

For additional commands and experiment configurations, refer to the project documentation.

## 🧪 Testing & Verification

The project includes automated tests covering the environment, algorithms, training, evaluation, experiments, visualization, and results validation.

Run the complete test suite:

```bash
python -m pytest -v
```

### Final Verification Results

| Verification | Result |
|---|---:|
| Existing Automated Tests | 854 passed |
| Graphical Menu Tests | 105 passed |
| Full Regression Suite | 959 passed |
| Final Model Integrity | 15/15 passed |
| Final Model Execution | 15/15 passed |
| Failed Tests | 0 |

GitHub Actions also runs automated tests on pushes and pull requests targeting the main branch.

## 👥 Team Members

| ID | Team Member | Branch |
|---|---|---|
| S01 | Menna Abdo | menna-abdo |
| S02 | Maryam | maryam |
| S03 | Mennatullah | mennatullah |
| S04 | Menna Osama | menna-osama |
| S05 | Catherine | catherine |

## 🎓 Academic Information

| | |
|---|---|
| University | Alamein International University |
| Course | Advanced Machine Learning |
| Course Code | AIE322 |
| Semester | Fall 2026 |
| Project Type | Reinforcement Learning Game |
| Team Size | 5 Members |

## 📌 Project Status

**Final Project – Completed**

The S.O.S. project integrates three Reinforcement Learning algorithms into a custom 2D survival game.

The final implementation includes the game environment, training and evaluation pipelines, experimental comparisons, an interactive graphical menu, trained models, and automated testing.

The project demonstrates the application of different Reinforcement Learning approaches to a shared decision-making problem and provides an experimental comparison of their performance.

---

**S.O.S. — Self-Optimizing Survival**

*Learn. Adapt. Survive.*
