"""Unit tests for metrics calculated from typed experiment records."""

from copy import deepcopy
from math import sqrt

import numpy as np
import pytest

from config import MAX_STEPS, NUM_BATTERIES
from evaluation.metrics import (
    aggregate_runs,
    convergence_diagnostics,
    moving_episode_metrics,
    sum_rewards,
    summarize_evaluation,
    total_training_time,
)


def evaluation_row(index=1, *, successful=True, **overrides):
    return {
        "algorithm": "reinforce",
        "run_id": "run-42",
        "seed": 42,
        "episode": index,
        "total_reward": 10,
        "steps": 12 if successful else MAX_STEPS,
        "success": successful,
        "batteries_collected": 0,
        "hazard_encounters": 0,
        "terminated": successful,
        "truncated": not successful,
        **overrides,
    }


def training_row(index=1, **overrides):
    return {
        "algorithm": "reinforce",
        "run_id": "run-42",
        "seed": 42,
        "progress_unit": "episode",
        "progress_index": index,
        **overrides,
    }


def seed_summary(seed, successful_episodes, episode_count, *, algorithm="reinforce"):
    rows = (
        evaluation_row(
            index, successful=index <= successful_episodes,
            seed=seed, run_id=f"run-{seed}", algorithm=algorithm,
        )
        for index in range(1, episode_count + 1)
    )
    return summarize_evaluation(rows, mode="final", configuration_id="frozen")


# Reward calculations


@pytest.mark.parametrize(
    "observations, expected",
    [
        ([2, 3, 5], 10.0),
        ([-2, -3], -5.0),
        ([100, 50, -20, 70], 200.0),
        ([0, 0], 0.0),
        ([2.75], 2.75),
        (np.array([0.5, -0.25, 1.125], dtype=np.float64), 1.375),
        ([np.int64(2), np.float32(0.5), np.uint64(3)], 5.5),
        ([1e16, 1.0, -1e16], 1.0),
        ([], None),
    ],
)
def test_sum_rewards_uses_undiscounted_observations(observations, expected):
    assert sum_rewards(iter(observations)) == expected


@pytest.mark.parametrize(
    "invalid", [None, "12", True, np.bool_(False), 1 + 2j, np.nan, np.inf, -np.inf, [1], {}]
)
def test_sum_rewards_rejects_invalid_observations(invalid):
    with pytest.raises(ValueError, match="reward"):
        sum_rewards([1.0, invalid])


def test_sum_rewards_rejects_float64_overflow():
    largest = np.finfo(np.float64).max
    with pytest.raises(OverflowError):
        sum_rewards([largest, largest])


# Evaluation episodes and per-run summaries


def test_evaluation_summary_matches_independent_example():
    episodes = [
        evaluation_row(1, total_reward=100, steps=12, batteries_collected=2),
        evaluation_row(2, total_reward=50, steps=20, batteries_collected=1, hazard_encounters=1),
        evaluation_row(3, successful=False, total_reward=-20, hazard_encounters=2),
        evaluation_row(4, total_reward=70, steps=16, batteries_collected=3, hazard_encounters=1),
    ]
    history = [training_row(i, training_time_seconds=t) for i, t in enumerate([0.2, 0.5, 0.9], 1)]
    summary = summarize_evaluation(
        episodes, training_records=history, mode="validation", configuration_id="candidate-a"
    )
    assert summary == {
        "algorithm": "reinforce", "run_id": "run-42", "seed": 42,
        "mode": "validation", "configuration_id": "candidate-a", "episode_count": 4,
        "total_reward": 200.0, "mean_episode_reward": 50.0,
        "episode_reward_sample_std": pytest.approx(sqrt(2600)),
        "successful_episodes": 3, "success_rate_percent": 75.0,
        "mean_episode_steps": 37.0, "mean_successful_episode_steps": 16.0,
        "mean_batteries_collected": 1.5, "mean_hazard_encounters": 1.0,
        "terminated_episodes": 3, "terminated_rate_percent": 75.0,
        "truncated_episodes": 1, "truncated_rate_percent": 25.0,
        "total_training_time_seconds": 0.9,
    }


@pytest.mark.parametrize("successful", [False, True])
@pytest.mark.parametrize("episodes", [1, 2])
def test_evaluation_summary_of_all_successful_or_all_unsuccessful_episodes(successful, episodes):
    # Deliberately use a negative reward on success and a positive one on failure.
    reward = -10 if successful else 100
    length = 12 if successful else MAX_STEPS
    rows = [
        evaluation_row(i, successful=successful, total_reward=reward)
        for i in range(1, episodes + 1)
    ]
    summary = summarize_evaluation(rows)
    expected_successes = episodes if successful else 0
    assert summary["episode_count"] == episodes
    assert summary["successful_episodes"] == summary["terminated_episodes"] == expected_successes
    assert summary["truncated_episodes"] == episodes - expected_successes
    assert summary["success_rate_percent"] == summary["terminated_rate_percent"] == 100 * successful
    assert summary["truncated_rate_percent"] == 100 * (not successful)
    assert summary["mean_episode_steps"] == length
    assert summary["mean_successful_episode_steps"] == (length if successful else None)
    assert summary["episode_reward_sample_std"] == (None if episodes == 1 else 0.0)
    assert summary["total_reward"] == reward * episodes
    assert summary["mean_batteries_collected"] == summary["mean_hazard_encounters"] == 0.0


def test_goal_on_final_action_and_timeout_support_numpy_record_types():
    goal = evaluation_row(
        np.int64(1), seed=np.int32(42), steps=np.int64(MAX_STEPS), total_reward=np.float32(15),
        batteries_collected=np.int64(NUM_BATTERIES), hazard_encounters=np.int32(5),
        success=np.bool_(True), terminated=np.bool_(True), truncated=np.bool_(False),
    )
    timeout = evaluation_row(
        2, successful=False, total_reward=np.int64(-5),
        success=np.bool_(False), terminated=np.bool_(False), truncated=np.bool_(True),
    )
    summary = summarize_evaluation([goal, timeout])
    assert summary["mean_episode_steps"] == summary["mean_successful_episode_steps"] == MAX_STEPS
    assert summary["successful_episodes"] == summary["truncated_episodes"] == 1
    assert summary["mean_batteries_collected"] == NUM_BATTERIES / 2
    assert summary["mean_hazard_encounters"] == 2.5


@pytest.mark.parametrize(
    "field, value",
    [
        ("steps", -1), ("steps", 0), ("steps", 12.5), ("steps", True), ("steps", np.inf),
        ("batteries_collected", -1), ("batteries_collected", 1.5), ("batteries_collected", False),
        ("batteries_collected", np.nan), ("batteries_collected", NUM_BATTERIES + 1),
        ("hazard_encounters", -1), ("hazard_encounters", "1"), ("hazard_encounters", np.inf),
        ("hazard_encounters", np.bool_(True)), ("hazard_encounters", 13),
        ("success", 1), ("success", "True"), ("success", None),
        ("terminated", 1), ("truncated", "False"),
        ("total_reward", None), ("total_reward", np.nan), ("total_reward", -np.inf),
        ("episode", 0), ("episode", True), ("episode", 1.0),
        ("algorithm", "REINFORCE"), ("run_id", None), ("run_id", " "), ("seed", -1), ("seed", True),
    ],
)
def test_evaluation_summary_rejects_invalid_typed_fields(field, value):
    with pytest.raises(ValueError, match=rf"(?i){field}"):
        summarize_evaluation([evaluation_row(**{field: value})])


@pytest.mark.parametrize(
    "overrides",
    [
        {"terminated": False}, {"truncated": True}, {"success": False},
        {"success": True, "terminated": False, "truncated": True, "steps": MAX_STEPS},
    ],
)
def test_evaluation_summary_rejects_inconsistent_ending_flags(overrides):
    with pytest.raises(ValueError, match="one ending"):
        summarize_evaluation([evaluation_row(**overrides)])


@pytest.mark.parametrize("successful, steps", [(True, MAX_STEPS + 1), (False, MAX_STEPS - 1)])
def test_evaluation_summary_rejects_inconsistent_episode_limits(successful, steps):
    with pytest.raises(ValueError, match="time limit"):
        summarize_evaluation([evaluation_row(successful=successful, steps=steps)])


def test_goal_and_collections_use_separate_steps_from_hazards():
    row = evaluation_row(steps=12, batteries_collected=2, hazard_encounters=10)
    with pytest.raises(ValueError, match="available steps"):
        summarize_evaluation([row])
    row["hazard_encounters"] = 9
    assert summarize_evaluation([row])["mean_hazard_encounters"] == 9


@pytest.mark.parametrize(
    "field",
    [
        "algorithm", "run_id", "seed", "episode", "total_reward", "steps",
        "success", "batteries_collected", "hazard_encounters", "terminated", "truncated",
    ],
)
def test_evaluation_summary_requires_every_shared_field(field):
    row = evaluation_row()
    del row[field]
    with pytest.raises(ValueError, match=field):
        summarize_evaluation([row])


@pytest.mark.parametrize("indices", [(1, 1), (1, 3), (2, 3)])
def test_evaluation_summary_rejects_duplicate_or_missing_episode_indices(indices):
    with pytest.raises(ValueError, match="episode numbers"):
        summarize_evaluation(evaluation_row(index) for index in indices)


@pytest.mark.parametrize("field, value", [("algorithm", "q_learning"), ("run_id", "other"), ("seed", 43)])
def test_evaluation_summary_rejects_mixed_run_identity(field, value):
    rows = [evaluation_row(1), evaluation_row(2, **{field: value})]
    with pytest.raises(ValueError, match="same algorithm, run_id, and seed"):
        summarize_evaluation(rows)


@pytest.mark.parametrize(
    "extra",
    [
        {"algorithm": "q_learning"}, {"run_id": "unrelated"}, {"seed": 43}, {"run_id": None},
    ],
)
def test_evaluation_summary_rejects_unrelated_training_log(extra):
    rows = [training_row(training_time_seconds=1, **extra)]
    with pytest.raises(ValueError, match="Training metadata must match"):
        summarize_evaluation([evaluation_row()], training_records=rows)


def test_evaluation_summary_empty_and_optional_values_are_missing():
    assert summarize_evaluation(iter(())) is None
    summary = summarize_evaluation([evaluation_row()], training_records=iter(()))
    for field in ("mode", "configuration_id", "total_training_time_seconds", "episode_reward_sample_std"):
        assert summary[field] is None


@pytest.mark.parametrize(
    "options, error_field",
    [
        ({"mode": "training", "configuration_id": "a"}, "mode"),
        ({"mode": "final"}, "configuration_id"),
        ({"configuration_id": "a"}, "mode"),
        ({"mode": "final", "configuration_id": " "}, "configuration_id"),
    ],
)
def test_evaluation_summary_requires_complete_valid_provenance_if_supplied(options, error_field):
    with pytest.raises(ValueError, match=error_field):
        summarize_evaluation([evaluation_row()], **options)


# Training time and progress validation


@pytest.mark.parametrize(
    "times, expected",
    [
        ([0.2, 0.5, 0.9], 0.9), ([0.2], 0.2), ([], None),
        ([0], 0.0), ([0.5, None], None), ([0.2, None, 0.9], 0.9),
        ([0.2, 0.2, 0.2], 0.2),
    ],
)
def test_training_time_uses_final_cumulative_timestamp(times, expected):
    rows = (training_row(i, training_time_seconds=t) for i, t in enumerate(times, 1))
    assert total_training_time(rows) == expected


def test_training_time_missing_keys_and_standalone_identity():
    assert total_training_time([training_row(run_id=None)]) is None
    rows = [
        training_row(1, run_id=None, training_time_seconds=0.2),
        training_row(2, run_id=None),
        training_row(3, run_id=None, training_time_seconds=0.6),
    ]
    assert total_training_time(rows) == 0.6


@pytest.mark.parametrize(
    "times", [[0.3, 0.2], [0.3, None, 0.2], [-1], [np.nan], [np.inf], [-np.inf], ["1"], [True]]
)
def test_training_time_rejects_invalid_or_decreasing_timestamps(times):
    with pytest.raises(ValueError, match=r"(?i)time"):
        total_training_time(training_row(i, training_time_seconds=t) for i, t in enumerate(times, 1))


@pytest.mark.parametrize("indices", [(1, 1), (2, 1), (1, 3), (False,), (1.0,), (0,)])
def test_training_time_rejects_invalid_progress_indices(indices):
    with pytest.raises(ValueError, match=r"(?i)progress"):
        total_training_time(training_row(i) for i in indices)


@pytest.mark.parametrize("field", ["algorithm", "run_id", "seed", "progress_unit", "progress_index"])
def test_training_metrics_require_shared_identity_and_progress_fields(field):
    row = training_row()
    del row[field]
    with pytest.raises(ValueError, match=field):
        total_training_time([row])


@pytest.mark.parametrize(
    "overrides",
    [{"algorithm": "q_learning"}, {"run_id": "other"}, {"seed": 43}, {"progress_unit": "iteration"}],
)
def test_training_time_rejects_mixed_runs_or_progress_units(overrides):
    with pytest.raises(ValueError, match="same algorithm|same progress_unit"):
        total_training_time([training_row(1), training_row(2, **overrides)])


@pytest.mark.parametrize("unit", ["step", "iteration", "sweep", None])
def test_reinforce_episode_logs_reject_non_episode_units(unit):
    with pytest.raises(ValueError, match=r"Invalid progress unit|progress_unit"):
        total_training_time([training_row(progress_unit=unit)])


# Moving averages and diagnostics


@pytest.fixture
def learning_rows():
    return [
        training_row(index, episode_reward=reward, success=success, episode_steps=12)
        for index, (reward, success) in enumerate(
            zip([10, 20, 30, 40, 50], [True, False, True, False, False]), start=1
        )
    ]


@pytest.mark.parametrize(
    "window, indices, rewards, success_rates",
    [
        (1, [1, 2, 3, 4, 5], [10, 20, 30, 40, 50], [100, 0, 100, 0, 0]),
        (np.int64(3), [3, 4, 5], [20, 30, 40], [200 / 3, 100 / 3, 100 / 3]),
        (5, [5], [30], [40]),
        (6, [], [], []),
    ],
)
def test_episode_moving_averages_use_complete_trailing_windows(
    learning_rows, window, indices, rewards, success_rates
):
    points = moving_episode_metrics(learning_rows, window)
    assert [point["progress_index"] for point in points] == indices
    assert [point["moving_mean_episode_reward"] for point in points] == rewards
    assert [point["moving_success_rate_percent"] for point in points] == pytest.approx(success_rates)
    assert all(
        (point["algorithm"], point["run_id"], point["seed"], point["progress_unit"])
        == ("reinforce", "run-42", 42, "episode")
        for point in points
    )


def test_future_observations_leave_earlier_trailing_points_unchanged(learning_rows):
    prefix = moving_episode_metrics(learning_rows[:3], 3)
    learning_rows[-1] = {**learning_rows[-1], "episode_reward": 10000, "success": True}
    assert moving_episode_metrics(learning_rows, 3)[:1] == prefix


def test_missing_reward_and_success_independently_affect_windows(learning_rows):
    del learning_rows[0]["episode_reward"]
    learning_rows[2]["success"] = None
    points = moving_episode_metrics(learning_rows, 2)
    assert [point["moving_mean_episode_reward"] for point in points] == [None, 25, 35, 45]
    assert [point["moving_success_rate_percent"] for point in points] == [50, None, None, 0]
    assert moving_episode_metrics(iter(()), 2) == []


@pytest.mark.parametrize("window", [0, -1, 2.0, True, np.bool_(False), "2", np.nan, np.inf])
def test_moving_average_rejects_invalid_windows(learning_rows, window):
    with pytest.raises(ValueError, match="window"):
        moving_episode_metrics(learning_rows, window)


@pytest.mark.parametrize(
    "field, value",
    [("episode_reward", np.nan), ("success", "True"), ("episode_steps", -1), ("episode_steps", 2.5)],
)
def test_moving_average_rejects_invalid_episode_observations(field, value):
    with pytest.raises(ValueError, match=field):
        moving_episode_metrics([training_row(**{field: value})], 1)


@pytest.mark.parametrize("change", [{"run_id": "other"}, {"progress_index": 1}, {"progress_index": 3}])
def test_moving_average_rejects_mixed_runs_and_invalid_progress(change):
    with pytest.raises(ValueError, match="same algorithm|progress"):
        moving_episode_metrics([training_row(1), {**training_row(2), **change}], 1)


@pytest.mark.parametrize("unit", ["iteration", "sweep"])
def test_policy_iteration_preserves_native_progress_without_episode_curve(unit):
    rows = [
        training_row(
            1, algorithm="policy_iteration", progress_unit=unit,
            convergence_delta=0.5, evaluation_sweeps=3, policy_stable=np.bool_(False),
        ),
        training_row(
            2, algorithm="policy_iteration", progress_unit=unit,
            convergence_delta=0.0, evaluation_sweeps=1, policy_stable=True,
        ),
    ]
    assert moving_episode_metrics(rows, 1) == []
    points = convergence_diagnostics(rows)
    assert [point["progress_index"] for point in points] == [1, 2]
    assert [point["progress_unit"] for point in points] == [unit, unit]
    assert [point["evaluation_sweeps"] for point in points] == [3, 1]
    assert [point["convergence_delta"] for point in points] == [0.5, 0.0]
    assert [point["policy_stable"] for point in points] == [False, True]
    assert all("policy_update_norm" not in point for point in points)


def test_q_learning_diagnostics_keep_td_error_and_epsilon_separate():
    rows = [
        training_row(1, algorithm="q_learning", convergence_delta=0.2, epsilon=1, mean_abs_td_error=0.4),
        training_row(2, algorithm="q_learning", epsilon=0, mean_abs_td_error=0),
    ]
    points = convergence_diagnostics(rows)
    assert [point["progress_index"] for point in points] == [1, 2]
    assert [point["progress_unit"] for point in points] == ["episode", "episode"]
    assert [point["epsilon"] for point in points] == [1, 0]
    assert [point["mean_abs_td_error"] for point in points] == [0.4, 0]
    assert [point["convergence_delta"] for point in points] == [0.2, None]


def test_reinforce_diagnostics_preserve_missing_delta_and_optional_norm():
    rows = [
        training_row(1, convergence_delta=None, policy_update_norm=0.25),
        training_row(2, policy_update_norm=0),
        training_row(3),
    ]
    points = convergence_diagnostics(iter(rows))
    assert [point["progress_index"] for point in points] == [1, 2, 3]
    assert all(point["progress_unit"] == "episode" and point["convergence_delta"] is None for point in points)
    assert [point["policy_update_norm"] for point in points] == [0.25, 0.0, None]
    assert convergence_diagnostics(iter(())) == []


@pytest.mark.parametrize(
    "algorithm, unit, field, value",
    [
        ("policy_iteration", "iteration", "policy_stable", "False"),
        ("policy_iteration", "sweep", "evaluation_sweeps", -1),
        ("policy_iteration", "sweep", "evaluation_sweeps", 1.5),
        ("q_learning", "episode", "epsilon", 1.01),
        ("q_learning", "episode", "epsilon", -0.01),
        ("q_learning", "episode", "mean_abs_td_error", np.nan),
        ("reinforce", "episode", "policy_update_norm", -1),
        ("reinforce", "episode", "policy_update_norm", np.inf),
        ("reinforce", "episode", "convergence_delta", -np.inf),
    ],
)
def test_convergence_diagnostics_reject_invalid_values(algorithm, unit, field, value):
    row = training_row(algorithm=algorithm, progress_unit=unit, **{field: value})
    with pytest.raises(ValueError, match=field):
        convergence_diagnostics([row])


@pytest.mark.parametrize(
    "change",
    [{"algorithm": "q_learning"}, {"progress_unit": "sweep"}, {"progress_index": 1}],
)
def test_convergence_diagnostics_reject_mixed_axes_and_duplicate_progress(change):
    base = {"algorithm": "policy_iteration", "progress_unit": "iteration"}
    rows = [training_row(1, **base), {**training_row(2, **base), **change}]
    with pytest.raises(ValueError, match=r"same algorithm|progress"):
        convergence_diagnostics(rows)


# Independent-run aggregation


def test_aggregate_runs_weights_seeds_equally_with_unequal_episode_counts():
    runs = [seed_summary(42, 4, 5), seed_summary(43, 9, 10), seed_summary(44, 1, 1)]
    result = aggregate_runs(iter(runs))
    assert (result["algorithm"], result["mode"], result["configuration_id"], result["run_count"]) == (
        "reinforce", "final", "frozen", 3
    )
    assert result["metrics"]["success_rate_percent"] == {
        "mean": 90.0, "sample_std": 10.0, "n_runs": 3,
    }
    assert result["metrics"]["episode_count"] == {
        "mean": pytest.approx(16 / 3), "sample_std": pytest.approx(sqrt(61 / 3)), "n_runs": 3,
    }
    assert result["metrics"]["episode_reward_sample_std"] == {
        "mean": 0.0, "sample_std": 0.0, "n_runs": 2,
    }
    assert result["metrics"]["total_training_time_seconds"] == {
        "mean": None, "sample_std": None, "n_runs": 0,
    }


def test_aggregate_runs_keeps_zeros_and_reports_one_observation_as_undefined_sd():
    first = seed_summary(42, 0, 1)
    second = seed_summary(43, 1, 1)
    second["total_training_time_seconds"] = 0.0
    result = aggregate_runs([first, second])["metrics"]
    assert result["success_rate_percent"] == {
        "mean": 50.0, "sample_std": pytest.approx(sqrt(5000)), "n_runs": 2,
    }
    assert result["total_training_time_seconds"] == {"mean": 0.0, "sample_std": None, "n_runs": 1}
    assert result["mean_successful_episode_steps"] == {"mean": 12.0, "sample_std": None, "n_runs": 1}
    assert aggregate_runs([first])["metrics"]["success_rate_percent"] == {
        "mean": 0.0, "sample_std": None, "n_runs": 1,
    }
    assert aggregate_runs(iter(())) is None


@pytest.mark.parametrize("second_id", ["run-42", "reevaluation-of-run-42"])
def test_aggregate_runs_rejects_duplicate_or_relabelled_same_seed_summary(second_id):
    run = seed_summary(42, 1, 1)
    with pytest.raises(ValueError, match="distinct run IDs and seeds"):
        aggregate_runs([run, {**run, "run_id": second_id}])


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("algorithm", "q_learning", "same algorithm"),
        ("mode", "validation", "same mode"), ("configuration_id", "other", "same mode"),
        ("mode", None, "mode"), ("configuration_id", None, "configuration_id"),
        ("success_rate_percent", "80", "success_rate_percent"),
        ("success_rate_percent", np.nan, "success_rate_percent"),
        ("mean_episode_reward", np.inf, "mean_episode_reward"),
        ("total_reward", -np.inf, "total_reward"),
        ("episode_count", True, "episode_count"), ("episode_count", 1.5, "episode_count"),
        ("mean_episode_steps", -1, "mean_episode_steps"),
        ("total_training_time_seconds", -1, "total_training_time_seconds"),
        ("success_rate_percent", 101, "success_rate_percent"),
        ("terminated_rate_percent", -1, "terminated_rate_percent"),
    ],
)
def test_aggregate_runs_rejects_mixed_provenance_or_invalid_metrics(field, value, message):
    first, second = seed_summary(42, 4, 5), seed_summary(43, 9, 10)
    with pytest.raises(ValueError, match=message):
        aggregate_runs([first, {**second, field: value}])


@pytest.mark.parametrize("field", ["mode", "configuration_id", "mean_episode_reward"])
def test_aggregate_runs_rejects_missing_required_summary_fields(field):
    summary = seed_summary(42, 1, 1)
    del summary[field]
    with pytest.raises(ValueError, match=field):
        aggregate_runs([summary])


# Input preservation and cross-algorithm compatibility


@pytest.mark.parametrize("operation", [total_training_time, summarize_evaluation, aggregate_runs])
def test_log_operations_reject_non_mapping_records(operation):
    with pytest.raises(ValueError, match="mapping"):
        operation([None])


def test_metrics_accept_generators_and_do_not_mutate_inputs_or_expose_output_aliases(learning_rows):
    rewards = np.array([10.0, -2.0, 0.0])
    evaluation = [evaluation_row(2, successful=False, total_reward=-5), evaluation_row(1)]
    original_evaluation = deepcopy(evaluation)
    original_learning = deepcopy(learning_rows)
    assert sum_rewards(iter(rewards)) == 8.0
    np.testing.assert_array_equal(rewards, [10.0, -2.0, 0.0])
    summary = summarize_evaluation(iter(evaluation), mode="final", configuration_id="fixed")
    assert summary["total_reward"] == 5.0
    assert summary == summarize_evaluation(evaluation[::-1], mode="final", configuration_id="fixed")
    points = moving_episode_metrics(iter(learning_rows), 2)
    assert points == moving_episode_metrics(learning_rows, 2)
    points[0]["run_id"] = "changed-output"

    original_summary = deepcopy(summary)
    combined = aggregate_runs(iter([summary]))
    assert combined == aggregate_runs([summary])
    combined["metrics"]["total_reward"]["mean"] = 999
    assert summary == original_summary
    assert evaluation == original_evaluation
    assert learning_rows == original_learning


@pytest.mark.parametrize(
    "algorithm, unit, diagnostics",
    [
        ("policy_iteration", "iteration", {"evaluation_sweeps": 2, "policy_stable": False}),
        ("q_learning", "episode", {"epsilon": 0.2, "mean_abs_td_error": 0.3}),
        ("reinforce", "episode", {"policy_update_norm": 0.4}),
    ],
)
def test_each_algorithm_uses_shared_evaluation_schema_and_its_own_progress(algorithm, unit, diagnostics):
    summaries = []
    for seed, successful in [(42, True), (43, False)]:
        metadata = {"algorithm": algorithm, "run_id": f"run-{seed}", "seed": seed}
        training = [
            training_row(
                progress_unit=unit, training_time_seconds=0.5, **metadata, **diagnostics
            )
        ]
        evaluation = [evaluation_row(successful=successful, **metadata)]
        summary = summarize_evaluation(
            evaluation, training_records=training, mode="final", configuration_id="preset"
        )
        assert {field: summary[field] for field in metadata} == metadata
        assert summary["episode_count"] == 1
        assert summary["total_training_time_seconds"] == 0.5
        point = convergence_diagnostics(training)[0]
        assert point["progress_unit"] == unit and point["progress_index"] == 1
        assert {field: point[field] for field in diagnostics} == diagnostics
        summaries.append(summary)

    aggregate = aggregate_runs(summaries)
    assert aggregate["algorithm"] == algorithm and aggregate["run_count"] == 2
    assert aggregate["metrics"]["mean_episode_reward"] == {
        "mean": 10.0, "sample_std": 0.0, "n_runs": 2,
    }
    assert aggregate["metrics"]["success_rate_percent"]["mean"] == 50.0
