
"""Unified training pipeline for the S.O.S. project."""
import hashlib
import csv
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from agents.policy_iteration import PolicyIterationAgent
from agents.q_learning import QLearningAgent
from agents.reinforce import ReinforceAgent
from environment.gridworld import GridWorldEnv

from config import (
    NUM_STATES,
    NUM_ACTIONS,
    GAMMA,
    SEED,
    MAX_STEPS,
    EXPERIMENT_SEEDS,
    TRAIN_EPISODES,
    PI_THETA,
    PI_MAX_EVAL_SWEEPS,
    PI_MAX_POLICY_ITERATIONS,
    Q_LEARNING_RATE,
    EPSILON_START,
    EPSILON_MIN,
    EPSILON_DECAY,
    REINFORCE_LEARNING_RATE,
    PROJECT_ROOT,
    RESULTS_DIR,
)


AGENT_CLASSES = {
    "policy_iteration": PolicyIterationAgent,
    "q_learning": QLearningAgent,
    "reinforce": ReinforceAgent,
}


DEFAULT_HYPERPARAMETERS = {
    "policy_iteration": {
        "theta": PI_THETA,
        "max_eval_sweeps": PI_MAX_EVAL_SWEEPS,
        "max_policy_iterations": PI_MAX_POLICY_ITERATIONS,
    },
    "q_learning": {
        "learning_rate": Q_LEARNING_RATE,
        "epsilon_start": EPSILON_START,
        "epsilon_min": EPSILON_MIN,
        "epsilon_decay": EPSILON_DECAY,
    },
    "reinforce": {
        "learning_rate": REINFORCE_LEARNING_RATE,
    },
}


TRAINING_LOG_FIELDS = (
    "algorithm",
    "run_id",
    "seed",
    "progress_unit",
    "progress_index",
    "episode_reward",
    "episode_steps",
    "success",
    "convergence_delta",
    "training_time_seconds",
    "evaluation_sweeps",
    "policy_stable",
    "epsilon",
    "mean_abs_td_error",
    "policy_update_norm",
)


def resolve_hyperparameters(algorithm, hyperparameters=None):
    """Merge algorithm defaults with explicitly supplied settings."""

    if algorithm not in AGENT_CLASSES:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    parameters = DEFAULT_HYPERPARAMETERS[algorithm].copy()
    overrides = dict(hyperparameters or {})

    unknown = set(overrides) - set(parameters)

    if unknown:
        raise ValueError(
            f"Unsupported hyperparameters: {sorted(unknown)}"
        )

    parameters.update(overrides)

    return parameters


def create_agent(algorithm, seed=SEED, hyperparameters=None):
    """Create a fresh agent using the shared configuration."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    parameters = resolve_hyperparameters(
        algorithm,
        hyperparameters,
    )

    return AGENT_CLASSES[algorithm](
        n_states=NUM_STATES,
        n_actions=NUM_ACTIONS,
        gamma=GAMMA,
        seed=seed,
        **parameters,
    )


def generate_run_id():
    """Generate a unique experiment identifier."""

    return uuid4().hex


def get_result_paths(
    algorithm,
    seed,
    mode,
    run_id,
    results_dir=RESULTS_DIR,
):
    """Build artifact paths using the shared naming convention."""

    if algorithm not in AGENT_CLASSES:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    if mode not in ("validation", "final"):
        raise ValueError("mode must be 'validation' or 'final'.")

    if (
        not isinstance(run_id, str)
        or not run_id
        or not all(
            character.isascii()
            and (character.isalnum() or character in "_-")
            for character in run_id
        )
    ):
        raise ValueError("Invalid run_id.")

    root = Path(results_dir)
    prefix = f"{algorithm}_seed{seed}"

    return {
        "model": (
            root / "models" / mode / run_id
            / f"{prefix}.npz"
        ),
        "training_log": (
            root / "training_logs" / mode / run_id
            / f"{prefix}_training.csv"
        ),
        "config": (
            root / "metrics" / mode / run_id
            / "config.json"
        ),
    }


def normalize_training_logs(logs, algorithm, seed, run_id):
    """Validate metadata and normalize the shared training schema."""

    if not isinstance(logs, list) or not logs:
        raise ValueError("Training must return a nonempty list.")

    progress_unit = (
        "iteration"
        if algorithm == "policy_iteration"
        else "episode"
    )

    metadata = {
        "algorithm": algorithm,
        "run_id": run_id,
        "seed": seed,
        "progress_unit": progress_unit,
    }

    required_fields = (
        "progress_index",
        "episode_reward",
        "episode_steps",
        "success",
        "training_time_seconds",
    )

    normalized = []

    for index, row in enumerate(logs, start=1):

        if not isinstance(row, dict):
            raise ValueError("Each training row must be a dictionary.")

        for field in required_fields:
            if field not in row or row[field] is None:
                raise ValueError(f"Missing training field: {field}")

        for field, expected in metadata.items():
            actual = row.get(field)

            if actual is not None and actual != expected:
                raise ValueError(
                    f"Inconsistent training metadata: {field}"
                )

        if row["progress_index"] != index:
            raise ValueError(
                "Progress indices must start at 1 and be consecutive."
            )

        record = {
            field: row.get(field)
            for field in TRAINING_LOG_FIELDS
        }

        record.update(metadata)
        normalized.append(record)

    return normalized


def save_training_logs(logs, path):
    """Save normalized training records without overwriting."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=TRAINING_LOG_FIELDS,
        )

        writer.writeheader()
        writer.writerows(logs)


def calculate_model_hash(model_path):
    """Calculate the SHA-256 fingerprint of a saved model."""

    digest = hashlib.sha256()

    with Path(model_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_source_version():
    """Return the current Git revision when available."""

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    except (OSError, subprocess.CalledProcessError):
        return None


def get_source_dirty():
    """Check whether the Git working tree has uncommitted changes."""

    try:
        status = subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=normal",
            ],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )

        return bool(status.strip())

    except (OSError, subprocess.CalledProcessError):
        return None


def get_software_environment():
    """Record software versions for reproducibility."""

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": version("numpy"),
        "gymnasium": version("gymnasium"),
    }


def train_agent(
    algorithm,
    seed=SEED,
    episodes=TRAIN_EPISODES,
    hyperparameters=None,
    mode="validation",
    run_id=None,
    results_dir=RESULTS_DIR,
):
    """Train one independent agent and persist its artifacts."""

    if (
        isinstance(episodes, bool)
        or not isinstance(episodes, int)
        or episodes <= 0
    ):
        raise ValueError("episodes must be a positive integer.")

    # Enforce the final training protocol.
    if mode == "final":

        if seed not in EXPERIMENT_SEEDS:
            raise ValueError(
                "Final training must use a predefined "
                "experiment seed."
            )

        if (
            algorithm != "policy_iteration"
            and episodes != TRAIN_EPISODES
        ):
            raise ValueError(
                "Final training must use the agreed "
                "training episode budget."
            )

        if (
            hyperparameters is None
            or set(hyperparameters)
            != set(resolve_hyperparameters(algorithm))
        ):
            raise ValueError(
                "Final training requires explicit frozen "
                "hyperparameters."
            )

    if run_id is None:
        run_id = generate_run_id()

    parameters = resolve_hyperparameters(
        algorithm,
        hyperparameters,
    )

    paths = get_result_paths(
        algorithm,
        seed,
        mode,
        run_id,
        results_dir,
    )

    agent = create_agent(
        algorithm,
        seed=seed,
        hyperparameters=parameters,
    )

    # Reserve the run identifier before writing any artifacts.
    paths["config"].parent.mkdir(
        parents=True,
        exist_ok=False,
    )

    for path in paths.values():
        if path.exists():
            raise FileExistsError(
                f"Experiment artifact already exists: {path}"
            )

        path.parent.mkdir(parents=True, exist_ok=True)

    source_version = get_source_version()
    source_dirty = get_source_dirty()

    env = GridWorldEnv(render_mode=None)

    try:
        # Q-Learning seeds the environment on its first
        # training episode. Other agents are seeded here.
        if algorithm != "q_learning":
            env.reset(seed=seed)

        start_time = time.perf_counter()

        if algorithm == "policy_iteration":
            raw_logs = agent.train(
                env,
                run_id=run_id,
            )
        else:
            raw_logs = agent.train(
                env,
                episodes=episodes,
                run_id=run_id,
            )

        training_time = time.perf_counter() - start_time

    finally:
        env.close()

    logs = normalize_training_logs(
        raw_logs,
        algorithm,
        seed,
        run_id,
    )

    configuration = {
        "algorithm": algorithm,
        "run_id": run_id,
        "mode": mode,
        "seed": seed,
        "n_states": NUM_STATES,
        "n_actions": NUM_ACTIONS,
        "gamma": GAMMA,
        "max_steps": MAX_STEPS,
        "training_episodes": (
            None
            if algorithm == "policy_iteration"
            else episodes
        ),
        "hyperparameters": parameters,
        "render_mode": None,
        "training_time_seconds": training_time,
        "source_version": source_version,
        "source_dirty": source_dirty,
        "software_environment": get_software_environment(),
    }

    agent.save(paths["model"])

    configuration["model_sha256"] = calculate_model_hash(
        paths["model"]
    )

    save_training_logs(
        logs,
        paths["training_log"],
    )

    with paths["config"].open("x", encoding="utf-8") as file:
        json.dump(
            configuration,
            file,
            indent=4,
            allow_nan=False,
        )

    return {
        "agent": agent,
        "algorithm": algorithm,
        "seed": seed,
        "run_id": run_id,
        "mode": mode,
        "training_logs": logs,
        "training_time_seconds": training_time,
        "model_path": paths["model"],
        "training_log_path": paths["training_log"],
        "config_path": paths["config"],
        "configuration": configuration,
    }
