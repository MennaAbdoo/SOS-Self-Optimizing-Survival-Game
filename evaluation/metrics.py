"""Pure calculations on shared training and evaluation log records.

The metric names, output fields, and extra provenance labels are provisional
until the experiment integration contract is agreed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import fsum, isfinite
from numbers import Integral, Real
from statistics import mean, stdev

import numpy as np

from config import ALGORITHM_NAMES, MAX_STEPS, NUM_BATTERIES

__all__ = [
    "aggregate_runs",
    "convergence_diagnostics",
    "moving_episode_metrics",
    "sum_rewards",
    "summarize_evaluation",
    "total_training_time",
]

Record = Mapping[str, object]

_RUN_METRICS = (
    "episode_count",
    "total_reward",
    "mean_episode_reward",
    "episode_reward_sample_std",
    "successful_episodes",
    "success_rate_percent",
    "mean_episode_steps",
    "mean_successful_episode_steps",
    "mean_batteries_collected",
    "mean_hazard_encounters",
    "terminated_episodes",
    "terminated_rate_percent",
    "truncated_episodes",
    "truncated_rate_percent",
    "total_training_time_seconds",
)
_DIAGNOSTICS = {
    "policy_iteration": ("evaluation_sweeps", "policy_stable"),
    "q_learning": ("epsilon", "mean_abs_td_error"),
    "reinforce": ("policy_update_norm",),
}


def _required(record: Record, field: str) -> object:
    if field not in record:
        raise ValueError(f"Missing required field '{field}'.")
    return record[field]


def _label(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field}' must be a nonempty string.")
    return value


def _integer(value: object, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"'{field}' must be an integer at least {minimum}.")
    return int(value)


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"'{field}' must be a finite real number.")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"'{field}' must fit in float64.") from error
    if not isfinite(result):
        raise ValueError(f"'{field}' must be a finite real number.")
    return result


def _boolean(value: object, field: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"'{field}' must be a Boolean.")
    return bool(value)


def _run_identity(record: Record, *, standalone: bool = False) -> dict[str, object]:
    if not isinstance(record, Mapping):
        raise ValueError("Each record must be a mapping.")
    algorithm = _label(_required(record, "algorithm"), "algorithm")
    if algorithm not in ALGORITHM_NAMES:
        raise ValueError(f"Unknown algorithm '{algorithm}'.")
    run_id = _required(record, "run_id")
    if run_id is not None or not standalone:
        run_id = _label(run_id, "run_id")
    return {
        "algorithm": algorithm,
        "run_id": run_id,
        "seed": _integer(_required(record, "seed"), "seed"),
    }


def _training_run(records: Iterable[Record]) -> tuple[list[Record], dict[str, object]]:
    rows = list(records)
    if not rows:
        return rows, {}

    identity = _run_identity(rows[0], standalone=True)
    unit = _label(_required(rows[0], "progress_unit"), "progress_unit")
    allowed = ("iteration", "sweep") if identity["algorithm"] == "policy_iteration" else ("episode",)
    if unit not in allowed:
        raise ValueError(f"Invalid progress unit '{unit}' for {identity['algorithm']}.")

    for index, row in enumerate(rows, start=1):
        if _run_identity(row, standalone=True) != identity:
            raise ValueError("Training records must belong to the same algorithm, run_id, and seed.")
        if _label(_required(row, "progress_unit"), "progress_unit") != unit:
            raise ValueError("Training records must use the same progress_unit.")
        progress = _integer(_required(row, "progress_index"), "progress_index", 1)
        if progress != index:
            raise ValueError("Training progress indices must be consecutive and ordered from 1.")
    return rows, {**identity, "progress_unit": unit}


def _training_time(rows: list[Record]) -> float | None:
    previous = None
    final = None
    for row in rows:
        elapsed = row.get("training_time_seconds")
        final = None
        if elapsed is not None:
            final = _number(elapsed, "training_time_seconds")
            if final < 0 or (previous is not None and final < previous):
                raise ValueError("Cumulative training times must be nonnegative and nondecreasing.")
            previous = final
    return final


def _provenance(mode: object, configuration_id: object) -> dict[str, str]:
    mode = _label(mode, "mode")
    if mode not in ("validation", "final"):
        raise ValueError("'mode' must be 'validation' or 'final'.")
    return {"mode": mode, "configuration_id": _label(configuration_id, "configuration_id")}


def _run_metric_value(value: object, metric: str) -> int | float:
    if metric == "episode_count":
        return _integer(value, metric, 1)
    if metric.endswith("_episodes"):
        return _integer(value, metric)

    number = _number(value, metric)
    if metric not in ("total_reward", "mean_episode_reward") and number < 0:
        raise ValueError(f"'{metric}' must be nonnegative.")
    if metric.endswith("_percent") and number > 100:
        raise ValueError(f"'{metric}' must be at most 100.")
    return number


def sum_rewards(rewards: Iterable[Real]) -> float | None:
    """Sum recorded undiscounted rewards. Return None for an empty sequence."""
    values = [_number(value, "reward") for value in rewards]
    return fsum(values) if values else None


def total_training_time(records: Iterable[Record]) -> float | None:
    """Return the final cumulative seconds for one ordered training run.

    Empty input or a missing final time yields None. Missing intermediate
    timings are allowed, and all supplied timings must be nondecreasing.
    """
    rows, _ = _training_run(records)
    return _training_time(rows)


def moving_episode_metrics(records: Iterable[Record], window: int) -> list[dict[str, object]]:
    """Return complete trailing windows aligned to their final progress index.

    Each metric needs all its observations in the window. An incomplete
    reward or success series yields None for that metric only. Success is
    expressed as a percentage. Iteration and sweep inputs yield no curve.
    """
    window = _integer(window, "window", 1)
    rows, metadata = _training_run(records)
    if metadata.get("progress_unit") != "episode":
        return []

    rewards: list[float | None] = []
    successes: list[bool | None] = []
    for row in rows:
        reward = row.get("episode_reward")
        success = row.get("success")
        steps = row.get("episode_steps")
        rewards.append(None if reward is None else _number(reward, "episode_reward"))
        successes.append(None if success is None else _boolean(success, "success"))
        if steps is not None:
            _integer(steps, "episode_steps")

    result: list[dict[str, object]] = []
    for end in range(window, len(rows) + 1):
        reward_window = [value for value in rewards[end - window : end] if value is not None]
        success_window = [value for value in successes[end - window : end] if value is not None]
        result.append(
            {
                **metadata,
                "progress_index": end,
                "moving_mean_episode_reward": mean(reward_window) if len(reward_window) == window else None,
                "moving_success_rate_percent": (
                    100.0 * sum(success_window) / window if len(success_window) == window else None
                ),
            }
        )
    return result


def convergence_diagnostics(records: Iterable[Record]) -> list[dict[str, object]]:
    """Return one run's reported diagnostics on their original progress axis.

    Keep convergence_delta and the algorithm-specific fields distinct.
    Absent or null diagnostics remain None.
    """
    rows, metadata = _training_run(records)
    if not rows:
        return []

    fields = _DIAGNOSTICS[metadata["algorithm"]]
    result = []
    for index, row in enumerate(rows, start=1):
        delta = row.get("convergence_delta")
        point = {
            **metadata,
            "progress_index": index,
            "convergence_delta": None if delta is None else _number(delta, "convergence_delta"),
        }
        for field in fields:
            value = row.get(field)
            if value is not None:
                if field == "policy_stable":
                    value = _boolean(value, field)
                elif field == "evaluation_sweeps":
                    value = _integer(value, field)
                else:
                    value = _number(value, field)
                    if value < 0 or (field == "epsilon" and value > 1):
                        raise ValueError(f"'{field}' is out of range.")
            point[field] = value
        result.append(point)
    return result


def summarize_evaluation(
    records: Iterable[Record],
    *,
    training_records: Iterable[Record] | None = None,
    mode: str | None = None,
    configuration_id: str | None = None,
) -> dict[str, object] | None:
    """Summarize completed GridWorld evaluation episodes for one run.

    Require every evaluation field and unique episode numbers from 1.
    Empty input yields None. Reward variability uses sample standard
    deviation across episodes. Time, when supplied, comes from a matching
    training run. Pass both provenance labels for later aggregation.
    """
    provenance = (
        {"mode": None, "configuration_id": None}
        if mode is None and configuration_id is None
        else _provenance(mode, configuration_id)
    )
    rows = list(records)
    if not rows:
        return None

    identity = _run_identity(rows[0])
    episode_ids: set[int] = set()
    rewards: list[float] = []
    steps: list[int] = []
    successful_steps: list[int] = []
    batteries: list[int] = []
    hazards: list[int] = []
    terminated_count = 0
    truncated_count = 0
    for row in rows:
        if _run_identity(row) != identity:
            raise ValueError("Evaluation records must belong to the same algorithm, run_id, and seed.")
        episode = _integer(_required(row, "episode"), "episode", 1)
        if episode in episode_ids or episode > len(rows):
            raise ValueError("Evaluation episode numbers must be unique and consecutive from 1.")
        episode_ids.add(episode)

        length = _integer(_required(row, "steps"), "steps", 1)
        success = _boolean(_required(row, "success"), "success")
        terminated = _boolean(_required(row, "terminated"), "terminated")
        truncated = _boolean(_required(row, "truncated"), "truncated")
        if terminated == truncated or success != terminated:
            raise ValueError("A completed episode must have one ending, with success matching termination.")
        if length > MAX_STEPS or (truncated and length != MAX_STEPS):
            raise ValueError(f"Episode length must respect the GridWorld time limit of {MAX_STEPS}.")

        collected = _integer(_required(row, "batteries_collected"), "batteries_collected")
        encounters = _integer(_required(row, "hazard_encounters"), "hazard_encounters")
        if collected > NUM_BATTERIES:
            raise ValueError(f"'batteries_collected' cannot exceed {NUM_BATTERIES}.")
        # Each event occupies a separate action, including goal entry.
        if collected + encounters + terminated > length:
            raise ValueError("'batteries_collected' and 'hazard_encounters' exceed available steps.")

        rewards.append(_number(_required(row, "total_reward"), "total_reward"))
        steps.append(length)
        batteries.append(collected)
        hazards.append(encounters)
        if success:
            successful_steps.append(length)
        terminated_count += terminated
        truncated_count += truncated

    elapsed = None
    if training_records is not None:
        training_rows, training_metadata = _training_run(training_records)
        if training_rows:
            if any(training_metadata[key] != value for key, value in identity.items()):
                raise ValueError("Training metadata must match the evaluation algorithm, run_id, and seed.")
            elapsed = _training_time(training_rows)

    count = len(rows)
    return {
        **identity,
        **provenance,
        "episode_count": count,
        "total_reward": fsum(rewards),
        "mean_episode_reward": mean(rewards),
        "episode_reward_sample_std": stdev(rewards) if count > 1 else None,
        "successful_episodes": len(successful_steps),
        "success_rate_percent": 100.0 * len(successful_steps) / count,
        "mean_episode_steps": mean(steps),
        "mean_successful_episode_steps": mean(successful_steps) if successful_steps else None,
        "mean_batteries_collected": mean(batteries),
        "mean_hazard_encounters": mean(hazards),
        "terminated_episodes": terminated_count,
        "terminated_rate_percent": 100.0 * terminated_count / count,
        "truncated_episodes": truncated_count,
        "truncated_rate_percent": 100.0 * truncated_count / count,
        "total_training_time_seconds": elapsed,
    }


def aggregate_runs(summaries: Iterable[Record]) -> dict[str, object] | None:
    """Aggregate equally weighted summaries of one algorithm, mode, and configuration.

    Each run_id and seed must occur once. Each metric reports its mean,
    sample standard deviation (ddof=1), and n_runs after excluding None.
    Zero observations have neither statistic, and one observation has only
    a mean. The input is the output of summarize_evaluation with provenance.
    """
    rows = list(summaries)
    if not rows:
        return None

    algorithm = _run_identity(rows[0])["algorithm"]
    provenance = _provenance(_required(rows[0], "mode"), _required(rows[0], "configuration_id"))
    run_ids: set[object] = set()
    seeds: set[object] = set()
    values: dict[str, list[int | float]] = {metric: [] for metric in _RUN_METRICS}
    for row in rows:
        identity = _run_identity(row)
        if identity["algorithm"] != algorithm:
            raise ValueError("Run summaries must have the same algorithm.")
        if _provenance(_required(row, "mode"), _required(row, "configuration_id")) != provenance:
            raise ValueError("Run summaries must have the same mode and configuration_id.")
        if identity["run_id"] in run_ids or identity["seed"] in seeds:
            raise ValueError("Run summaries must have distinct run IDs and seeds.")
        run_ids.add(identity["run_id"])
        seeds.add(identity["seed"])

        for metric, observations in values.items():
            value = _required(row, metric)
            if value is not None:
                observations.append(_run_metric_value(value, metric))

    return {
        "algorithm": algorithm,
        **provenance,
        "run_count": len(rows),
        "metrics": {
            metric: {
                "mean": mean(observations) if observations else None,
                "sample_std": stdev(observations) if len(observations) > 1 else None,
                "n_runs": len(observations),
            }
            for metric, observations in values.items()
        },
    }
