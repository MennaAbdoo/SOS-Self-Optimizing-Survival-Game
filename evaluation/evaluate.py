
"""Unified evaluation pipeline for the S.O.S. project."""

import csv
import hashlib
import json
from pathlib import Path

from config import (
    SEED,
    MAX_STEPS,
    RESULTS_DIR,
    EXPERIMENT_SEEDS,
    VALIDATION_EPISODES,
    EVALUATION_EPISODES,
)

from environment.gridworld import GridWorldEnv
from evaluation.metrics import summarize_evaluation
from training.train import (
    create_agent,
    generate_run_id,
    get_result_paths,
    calculate_model_hash,
)


EVALUATION_LOG_FIELDS = (
    "algorithm",
    "run_id",
    "seed",
    "episode",
    "total_reward",
    "steps",
    "success",
    "batteries_collected",
    "hazard_encounters",
    "terminated",
    "truncated",
)


def get_configuration_id(configuration):
    """Identify equivalent experiment configurations across seeds."""

    settings = {
        key: configuration[key]
        for key in (
            "algorithm",
            "n_states",
            "n_actions",
            "gamma",
            "max_steps",
            "training_episodes",
            "hyperparameters",
        )
    }

    serialized = json.dumps(
        settings,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def get_evaluation_paths(
    algorithm,
    seed,
    mode,
    run_id,
    results_dir=RESULTS_DIR,
):
    """Build evaluation artifact paths."""

    # Reuse the training pipeline's identifier validation.
    training_paths = get_result_paths(
        algorithm,
        seed,
        mode,
        run_id,
        results_dir,
    )

    root = Path(results_dir)

    return {
        "evaluation_log": (
            root / "evaluation_logs" / mode / run_id
            / f"{algorithm}_seed{seed}_evaluation.csv"
        ),
        "metrics": (
            training_paths["config"].parent
            / f"{algorithm}_metrics.csv"
        ),
    }


def save_evaluation_logs(records, path):
    """Save evaluation episodes without overwriting."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=EVALUATION_LOG_FIELDS,
        )

        writer.writeheader()
        writer.writerows(records)


def save_run_metrics(metrics, path):
    """Save one run's summary metrics as a CSV file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(metrics),
        )

        writer.writeheader()
        writer.writerow(metrics)


def evaluate_agent(
    agent,
    algorithm,
    seed=SEED,
    episodes=None,
    mode="validation",
    run_id=None,
    results_dir=RESULTS_DIR,
    training_records=None,
    configuration_id=None,
    training_time_seconds=None,
):
    """Evaluate a trained agent without updating its parameters."""

    if mode not in ("validation", "final"):
        raise ValueError("mode must be 'validation' or 'final'.")

    if episodes is None:
        episodes = (
            VALIDATION_EPISODES
            if mode == "validation"
            else EVALUATION_EPISODES
        )

    if (
        isinstance(episodes, bool)
        or not isinstance(episodes, int)
        or episodes <= 0
    ):
        raise ValueError("episodes must be a positive integer.")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    # Enforce the final experimental protocol.
    if mode == "final":

        if seed not in EXPERIMENT_SEEDS:
            raise ValueError(
                "Final evaluation must use a predefined "
                "experiment seed."
            )

        if episodes != EVALUATION_EPISODES:
            raise ValueError(
                "Final evaluation must use the agreed "
                "evaluation episode count."
            )
    if run_id is None:
        run_id = generate_run_id()

    paths = get_evaluation_paths(
        algorithm,
        seed,
        mode,
        run_id,
        results_dir,
    )

    for path in paths.values():
        if path.exists():
            raise FileExistsError(
                f"Evaluation artifact already exists: {path}"
            )

    records = []

    env = GridWorldEnv(render_mode=None)

    try:
        for episode in range(1, episodes + 1):

            state, _ = env.reset(
                seed=seed if episode == 1 else None
            )

            total_reward = 0.0
            steps = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):

                action = agent.select_action(
                    state,
                    deterministic=True,
                )

                (
                    state,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(action)

                total_reward += float(reward)
                steps += 1

                if steps >= MAX_STEPS and not (
                    terminated or truncated
                ):
                    raise RuntimeError(
                        "Environment exceeded the episode time limit."
                    )

            records.append(
                {
                    "algorithm": algorithm,
                    "run_id": run_id,
                    "seed": seed,
                    "episode": episode,
                    "total_reward": total_reward,
                    "steps": steps,
                    "success": bool(info["success"]),
                    "batteries_collected": int(
                        info["batteries_collected"]
                    ),
                    "hazard_encounters": int(
                        info["hazard_encounters"]
                    ),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )

    finally:
        env.close()

    if configuration_id is None:
        metrics = summarize_evaluation(
            records,
            training_records=training_records,
        )
        metrics["mode"] = mode

    else:
        metrics = summarize_evaluation(
            records,
            training_records=training_records,
            mode=mode,
            configuration_id=configuration_id,
        )

    # Prefer the externally measured full training duration.
    if training_time_seconds is not None:
        from math import isfinite
        from numbers import Real

        if (
            isinstance(training_time_seconds, bool)
            or not isinstance(training_time_seconds, Real)
            or not isfinite(training_time_seconds)
            or training_time_seconds < 0
        ):
            raise ValueError("Invalid total training time.")

        metrics["total_training_time_seconds"] = float(
            training_time_seconds
        )

    save_evaluation_logs(
        records,
        paths["evaluation_log"],
    )

    save_run_metrics(
        metrics,
        paths["metrics"],
    )

    return {
        "algorithm": algorithm,
        "seed": seed,
        "run_id": run_id,
        "mode": mode,
        "configuration_id": configuration_id,
        "evaluation_logs": records,
        "metrics": metrics,
        "evaluation_log_path": paths["evaluation_log"],
        "metrics_path": paths["metrics"],
    }


def evaluate_training_result(
    training_result,
    episodes=None,
    results_dir=RESULTS_DIR,
):
    """Evaluate an agent returned by the unified training pipeline."""

    configuration = training_result["configuration"]

    return evaluate_agent(
        agent=training_result["agent"],
        algorithm=training_result["algorithm"],
        seed=training_result["seed"],
        episodes=episodes,
        mode=training_result["mode"],
        run_id=training_result["run_id"],
        results_dir=results_dir,
        training_records=training_result["training_logs"],
        configuration_id=get_configuration_id(configuration),
        training_time_seconds=training_result[
            "training_time_seconds"
        ],
    )


def verify_model_integrity(
    model_path,
    expected_hash,
    *,
    required=False,
):
    """Verify that a model matches its recorded fingerprint."""

    if expected_hash is None:

        if required:
            raise ValueError(
                "Final models require a recorded SHA-256 hash."
            )

        return False

    actual_hash = calculate_model_hash(model_path)

    if actual_hash != expected_hash:
        raise ValueError(
            "Model SHA-256 mismatch: the model does not "
            "match its configuration."
        )

    return True



def evaluate_saved_model(
    model_path,
    algorithm,
    seed=SEED,
    hyperparameters=None,
    episodes=None,
    mode="validation",
    run_id=None,
    results_dir=RESULTS_DIR,
    configuration_id=None,
    training_time_seconds=None,
    model_sha256=None,
):
    """Load a trained model and evaluate its deterministic policy."""

    verify_model_integrity(
        model_path,
        model_sha256,
        required=(mode == "final"),
    )

    agent = create_agent(
        algorithm,
        seed=seed,
        hyperparameters=hyperparameters,
    )

    agent.load(Path(model_path))

    return evaluate_agent(
        agent=agent,
        algorithm=algorithm,
        seed=seed,
        episodes=episodes,
        mode=mode,
        run_id=run_id,
        results_dir=results_dir,
        configuration_id=configuration_id,
        training_time_seconds=training_time_seconds,
    )
