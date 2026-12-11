
from pathlib import Path

from agents.policy_iteration import PolicyIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce import ReinforceAgent

from config import NUM_STATES, NUM_ACTIONS, GAMMA

MODEL_ROOT = Path("results/models/final")

AGENT_CLASSES = {
    "policy_iteration": PolicyIterationAgent,
    "q_learning": QLearningAgent,
    "reinforce": ReinforceAgent,
}

SEEDS = [42, 43, 44, 45, 46]

MODEL_PATHS = {
    "policy_iteration": lambda seed: (
        MODEL_ROOT
        / f"pi_final_v1_policy_iteration_seed{seed}"
        / f"policy_iteration_seed{seed}.npz"
    ),
    "q_learning": lambda seed: (
        MODEL_ROOT
        / f"q_learning_unified_final_v1_q_learning_seed{seed}"
        / f"q_learning_seed{seed}.npz"
    ),
    "reinforce": lambda seed: (
        MODEL_ROOT
        / f"reinforce_final_v1_reinforce_seed{seed}"
        / f"reinforce_seed{seed}.npz"
    ),
}


def main():
    total = 0

    for algorithm, agent_class in AGENT_CLASSES.items():
        for seed in SEEDS:
            model_path = MODEL_PATHS[algorithm](seed)

            if not model_path.is_file():
                raise FileNotFoundError(model_path)

            agent = agent_class(
                n_states=NUM_STATES,
                n_actions=NUM_ACTIONS,
                gamma=GAMMA,
                seed=seed,
            )

            agent.load(model_path)

            # Verify that the frozen policy can select an action.
            action = agent.select_action(0, deterministic=True)

            if not 0 <= action < NUM_ACTIONS:
                raise ValueError(
                    f"Invalid action from {algorithm}, seed {seed}: {action}"
                )

            print(
                f"[OK] {algorithm:18s} "
                f"seed={seed} "
                f"action={action} "
                f"model={model_path.name}"
            )

            total += 1

    print(f"\nSuccessfully loaded {total}/15 models.")


if __name__ == "__main__":
    main()
