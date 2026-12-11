
"""Frozen-policy robustness evaluation on unseen environments.

Evaluates the 15 previously trained models on:
1. Original environment
2. Alternative starting-state distribution
3. Stochastic transition dynamics
4. Modified battery rewards

No training, fine-tuning, or replanning is performed.
"""

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from config import (
    START_POSITION,
    MAX_STEPS,
    NUM_STATES,
    NUM_ACTIONS,
    GAMMA,
)

from environment.maps import HAZARDS
from environment.gridworld import transition
from environment.state_encoder import encode_state, decode_state

from agents.policy_iteration import PolicyIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce import ReinforceAgent

from robustness.configs import (
    TRAINING_SEEDS,
    EPISODES_PER_MODEL,
    CONDITIONS,
    ALGORITHMS,
    EVALUATION_SEED_BASE,
    MODEL_ROOT,
    EXPERIMENT_NAME,
    EXPERIMENT_VERSION,
)

from robustness.variants.starting_states import sample_start_state
from robustness.variants.stochastic_dynamics import stochastic_transition
from robustness.variants.modified_rewards import modified_reward_transition


# ---------------------------------------------------------
# 1. Paths and model definitions
# ---------------------------------------------------------

OUTPUT_ROOT = Path("results/robustness")

AGENT_CLASSES = {
    "policy_iteration": PolicyIterationAgent,
    "q_learning": QLearningAgent,
    "reinforce": ReinforceAgent,
}

MODEL_PATHS = {
    "policy_iteration": lambda seed: (
        Path(MODEL_ROOT)
        / f"pi_final_v1_policy_iteration_seed{seed}"
        / f"policy_iteration_seed{seed}.npz"
    ),
    "q_learning": lambda seed: (
        Path(MODEL_ROOT)
        / f"q_learning_unified_final_v1_q_learning_seed{seed}"
        / f"q_learning_seed{seed}.npz"
    ),
    "reinforce": lambda seed: (
        Path(MODEL_ROOT)
        / f"reinforce_final_v1_reinforce_seed{seed}"
        / f"reinforce_seed{seed}.npz"
    ),
}


# ---------------------------------------------------------
# 2. Integrity and reproducibility helpers
# ---------------------------------------------------------

def sha256_file(path):
    """Calculate a file's SHA-256 fingerprint."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def make_episode_rng(
    algorithm_index,
    training_seed,
    condition_index,
    episode,
):
    """Create an independent, reproducible RNG for one episode."""

    seed_sequence = np.random.SeedSequence([
        EVALUATION_SEED_BASE,
        algorithm_index,
        training_seed,
        condition_index,
        episode,
    ])

    return np.random.default_rng(seed_sequence)


def load_agent(algorithm, training_seed, model_path):
    """Load a trained agent without performing any updates."""

    agent_class = AGENT_CLASSES[algorithm]

    agent = agent_class(
        n_states=NUM_STATES,
        n_actions=NUM_ACTIONS,
        gamma=GAMMA,
        seed=training_seed,
    )

    agent.load(model_path)

    return agent


# ---------------------------------------------------------
# 3. Episode evaluation
# ---------------------------------------------------------

def run_episode(
    agent,
    algorithm,
    training_seed,
    condition,
    episode,
    algorithm_index,
    condition_index,
):
    """Run one episode using a frozen deterministic policy."""

    rng = make_episode_rng(
        algorithm_index,
        training_seed,
        condition_index,
        episode,
    )

    # Choose the initial state.
    if condition == "starting_states":
        initial_state = sample_start_state(
            seed=int(rng.integers(0, 2**32))
        )
    else:
        initial_state = encode_state(
            *START_POSITION,
            0,
        )

    state = initial_state

    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False

    batteries_collected = 0
    hazard_encounters = 0

    trajectory = []

    while not (terminated or truncated):

        # The policy is always deterministic and frozen.
        action = agent.select_action(
            state,
            deterministic=True,
        )

        if not isinstance(action, (int, np.integer)):
            raise TypeError(
                f"Invalid action type: {type(action)}"
            )

        if not 0 <= int(action) < NUM_ACTIONS:
            raise ValueError(
                f"Agent returned invalid action: {action}"
            )

        old_state = state
        _, _, old_mask = decode_state(old_state)

        # Apply the selected environment condition.
        if condition == "stochastic_dynamics":
            (
                next_state,
                reward,
                terminated,
                actual_action,
            ) = stochastic_transition(
                state,
                int(action),
                rng,
            )

        elif condition == "modified_rewards":
            next_state, reward, terminated = (
                modified_reward_transition(
                    state,
                    int(action),
                )
            )
            actual_action = int(action)

        else:
            next_state, reward, terminated = transition(
                state,
                int(action),
            )
            actual_action = int(action)

        _, _, new_mask = decode_state(next_state)

        # Count newly collected batteries.
        batteries_collected += (
            int(new_mask).bit_count()
            - int(old_mask).bit_count()
        )

        # Count actual entries into hazard tiles.
        # This avoids confusing hazard penalties with collisions.
        old_row, old_col, _ = decode_state(old_state)
        new_row, new_col, _ = decode_state(next_state)

        old_position = (old_row, old_col)
        new_position = (new_row, new_col)

        if (
            new_position != old_position
            and new_position in HAZARDS
        ):
            hazard_encounters += 1

        state = next_state
        total_reward += float(reward)
        steps += 1

        row, col, battery_mask = decode_state(state)

        trajectory.append({
            "step": steps,
            "state": int(state),
            "intended_action": int(action),
            "actual_action": int(actual_action),
            "reward": float(reward),
            "position": [int(row), int(col)],
            "battery_mask": int(battery_mask),
        })

        if not terminated and steps >= MAX_STEPS:
            truncated = True

    # Reaching the goal is the only successful termination.
    success = bool(terminated)

    record = {
        "algorithm": algorithm,
        "training_seed": training_seed,
        "condition": condition,
        "episode": episode,
        "evaluation_seed": (
            EVALUATION_SEED_BASE
            + algorithm_index * 1_000_000
            + training_seed * 1_000
            + condition_index * 100
            + episode
        ),
        "initial_state": int(initial_state),
        "total_reward": float(total_reward),
        "steps": int(steps),
        "success": success,
        "batteries_collected": int(batteries_collected),
        "hazard_encounters": int(hazard_encounters),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }

    # Preserve failed trajectories for failure analysis.
    failure = None

    if not success:
        failure = {
            **record,
            "trajectory": trajectory,
        }

    return record, failure


# ---------------------------------------------------------
# 4. Metrics
# ---------------------------------------------------------

def calculate_run_metrics(records):
    """Calculate metrics for one model under one condition."""

    returns = [r["total_reward"] for r in records]
    successes = [float(r["success"]) for r in records]

    return {
        "episodes": len(records),
        "mean_return": mean(returns),
        "return_sd": (
            stdev(returns) if len(returns) > 1 else 0.0
        ),
        "success_rate": mean(successes),
        "success_rate_percent": 100.0 * mean(successes),
        "success_sd": (
            stdev(successes) if len(successes) > 1 else 0.0
        ),
        "mean_steps": mean(r["steps"] for r in records),
        "mean_batteries": mean(
            r["batteries_collected"] for r in records
        ),
        "mean_hazards": mean(
            r["hazard_encounters"] for r in records
        ),
    }


def calculate_aggregate_metrics(run_metrics):
    """Aggregate across independently trained seeds."""

    grouped = {}

    for item in run_metrics:
        key = (item["algorithm"], item["condition"])
        grouped.setdefault(key, []).append(item)

    aggregate = []

    for (algorithm, condition), items in sorted(grouped.items()):

        returns = [x["mean_return"] for x in items]
        success_rates = [x["success_rate"] for x in items]

        aggregate.append({
            "algorithm": algorithm,
            "condition": condition,
            "training_seeds": len(items),
            "mean_return": mean(returns),
            "return_sd_across_seeds": (
                stdev(returns) if len(returns) > 1 else 0.0
            ),
            "success_rate": mean(success_rates),
            "success_rate_percent": 100.0 * mean(success_rates),
            "success_sd_across_seeds": (
                stdev(success_rates)
                if len(success_rates) > 1 else 0.0
            ),
        })

    return aggregate


def calculate_deltas(run_metrics):
    """Calculate paired changes relative to the original condition."""

    lookup = {
        (x["algorithm"], x["seed"], x["condition"]): x
        for x in run_metrics
    }

    rows = []

    for item in run_metrics:
        if item["condition"] == "original":
            continue

        baseline = lookup.get((
            item["algorithm"],
            item["seed"],
            "original",
        ))

        if baseline is None:
            continue

        rows.append({
            "algorithm": item["algorithm"],
            "training_seed": item["seed"],
            "condition": item["condition"],
            "return_change": (
                item["mean_return"] - baseline["mean_return"]
            ),
            "success_rate_change": (
                item["success_rate"] - baseline["success_rate"]
            ),
            "success_rate_change_percentage_points": (
                100.0 * (
                    item["success_rate"] - baseline["success_rate"]
                )
            ),
        })

    return rows


# ---------------------------------------------------------
# 5. CSV and JSON output helpers
# ---------------------------------------------------------

def write_csv(path, records):
    """Write records to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)


def write_json(path, data):
    """Write JSON output."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)


# ---------------------------------------------------------
# 6. Main experiment
# ---------------------------------------------------------

def main():

    if len(TRAINING_SEEDS) < 5:
        raise ValueError(
            "At least five independent training seeds are required."
        )

    if EPISODES_PER_MODEL < 100:
        raise ValueError(
            "At least 100 episodes per model and condition are required."
        )

    if MAX_STEPS <= 0:
        raise ValueError("MAX_STEPS must be positive.")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_root = OUTPUT_ROOT / run_id

    raw_dir = run_root / "raw"
    metrics_dir = run_root / "metrics"
    failures_dir = run_root / "failures"
    manifests_dir = run_root / "manifests"

    for directory in (
        raw_dir,
        metrics_dir,
        failures_dir,
        manifests_dir,
    ):
        directory.mkdir(parents=True, exist_ok=False)

    all_records = []
    all_failures = []
    run_metrics = []
    model_hashes_before = {}

    print("=" * 65)
    print("S.O.S. UNSEEN-ENVIRONMENT ROBUSTNESS EVALUATION")
    print("=" * 65)
    print(f"Run ID: {run_id}")
    print(f"Training seeds: {TRAINING_SEEDS}")
    print(f"Episodes per model/condition: {EPISODES_PER_MODEL}")
    print(f"Conditions: {CONDITIONS}")
    print(f"Algorithms: {ALGORITHMS}")
    print()

    # Verify and fingerprint all models before evaluation.
    loaded_agents = {}

    for algorithm in ALGORITHMS:
        for seed in TRAINING_SEEDS:

            model_path = MODEL_PATHS[algorithm](seed)

            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Missing model: {model_path}"
                )

            model_hashes_before[str(model_path)] = (
                sha256_file(model_path)
            )

            agent = load_agent(
                algorithm,
                seed,
                model_path,
            )

            # Basic deterministic action-interface check.
            action = agent.select_action(
                encode_state(*START_POSITION, 0),
                deterministic=True,
            )

            if not 0 <= int(action) < NUM_ACTIONS:
                raise ValueError(
                    f"Invalid initial action from {algorithm}, seed {seed}"
                )

            loaded_agents[(algorithm, seed)] = agent

            print(f"[LOADED] {algorithm}, seed={seed}")

    print("\nStarting evaluation...\n")

    total_runs = (
        len(ALGORITHMS)
        * len(TRAINING_SEEDS)
        * len(CONDITIONS)
    )

    completed_runs = 0

    for algorithm_index, algorithm in enumerate(ALGORITHMS):

        for seed in TRAINING_SEEDS:

            agent = loaded_agents[(algorithm, seed)]

            for condition_index, condition in enumerate(CONDITIONS):

                records = []

                print(
                    f"[RUN] {algorithm} | seed={seed} "
                    f"| condition={condition}"
                )

                for episode in range(1, EPISODES_PER_MODEL + 1):

                    record, failure = run_episode(
                        agent=agent,
                        algorithm=algorithm,
                        training_seed=seed,
                        condition=condition,
                        episode=episode,
                        algorithm_index=algorithm_index,
                        condition_index=condition_index,
                    )

                    records.append(record)
                    all_records.append(record)

                    if failure is not None:
                        all_failures.append(failure)

                metrics = calculate_run_metrics(records)

                run_metrics.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "condition": condition,
                    **metrics,
                })

                filename = (
                    f"{algorithm}_seed{seed}_{condition}"
                )

                write_csv(
                    raw_dir / f"{filename}.csv",
                    records,
                )

                completed_runs += 1

                print(
                    f"  Mean return: {metrics['mean_return']:.3f} | "
                    f"Success: {metrics['success_rate_percent']:.2f}%"
                )
                print(
                    f"  Progress: {completed_runs}/{total_runs}\n"
                )

    # Verify that none of the model files changed.
    model_hashes_after = {}

    for model_path in model_hashes_before:
        model_hashes_after[model_path] = sha256_file(model_path)

        if model_hashes_before[model_path] != model_hashes_after[model_path]:
            raise RuntimeError(
                f"Model changed during evaluation: {model_path}"
            )

    # Save all run-level metrics.
    write_csv(
        metrics_dir / "per_model_metrics.csv",
        run_metrics,
    )

    aggregate_metrics = calculate_aggregate_metrics(run_metrics)

    write_csv(
        metrics_dir / "aggregate_metrics.csv",
        aggregate_metrics,
    )

    delta_metrics = calculate_deltas(run_metrics)

    write_csv(
        metrics_dir / "paired_changes_vs_original.csv",
        delta_metrics,
    )

    # Keep failure trajectories for later analysis.
    write_json(
        failures_dir / "failure_trajectories.json",
        all_failures,
    )

    # Save the complete episode-level dataset.
    write_csv(
        raw_dir / "all_episodes.csv",
        all_records,
    )

    # Save experiment configuration and integrity information.
    manifest = {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_version": EXPERIMENT_VERSION,
        "run_id": run_id,
        "training_seeds": TRAINING_SEEDS,
        "episodes_per_model": EPISODES_PER_MODEL,
        "max_steps": MAX_STEPS,
        "conditions": CONDITIONS,
        "algorithms": ALGORITHMS,
        "evaluation_seed_base": EVALUATION_SEED_BASE,
        "policy_mode": "deterministic",
        "training_during_evaluation": False,
        "replanning_during_evaluation": False,
        "model_hashes_before": model_hashes_before,
        "model_hashes_after": model_hashes_after,
        "models_unchanged": True,
        "total_episodes": len(all_records),
        "total_failures": len(all_failures),
    }

    write_json(
        manifests_dir / "experiment_manifest.json",
        manifest,
    )

    print("\n" + "=" * 65)
    print("ROBUSTNESS EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Total episodes: {len(all_records)}")
    print(f"Total failed episodes: {len(all_failures)}")
    print("All 15 model files remained unchanged.")
    print(f"\nResults saved in: {run_root}")

    print("\nAggregate results:")
    for item in aggregate_metrics:
        print(
            f"{item['algorithm']:20s} | "
            f"{item['condition']:22s} | "
            f"Return={item['mean_return']:8.3f} "
            f"(SD={item['return_sd_across_seeds']:.3f}) | "
            f"Success={item['success_rate_percent']:.2f}%"
        )


if __name__ == "__main__":
    main()
