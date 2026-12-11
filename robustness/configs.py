
"""Configuration for unseen-environment robustness evaluation."""

TRAINING_SEEDS = [42, 43, 44, 45, 46]
EPISODES_PER_MODEL = 100
MAX_STEPS = 100

CONDITIONS = [
    "original",
    "starting_states",
    "stochastic_dynamics",
    "modified_rewards",
]

ALGORITHMS = [
    "policy_iteration",
    "q_learning",
    "reinforce",
]

EVALUATION_SEED_BASE = 20261211

# Stochastic transition probabilities.
INTENDED_ACTION_PROBABILITY = 0.80
PERPENDICULAR_ACTION_PROBABILITY = 0.10

# Modified reward schedule.
MODIFIED_BATTERY_REWARD = 5

# Experiment metadata.
EXPERIMENT_NAME = "unseen_environment_robustness"
EXPERIMENT_VERSION = "1.0"

# Frozen model locations.
MODEL_ROOT = "results/models/final"
