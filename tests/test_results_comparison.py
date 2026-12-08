"""Tests for the unified final results comparison pipeline."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

import experiments.compare_results as comparison

from config import (
    EXPERIMENT_SEEDS,
    EVALUATION_EPISODES,
)

from experiments.compare_results import (
    ALGORITHMS,
    FINAL_EXPERIMENTS,
    collect_final_results,
    aggregate_final_results,
    print_comparison_summary,
    save_comparison_tables,
    generate_comparison_figures,
    generate_training_figures,
    compare_results,
)


# ============================================================
# Test Fixtures
# ============================================================



@pytest.fixture
def sample_final_runs():
    """Create synthetic final runs for all three algorithms."""

    runs = []

    for algorithm in ALGORITHMS:

        configuration_id = f"{algorithm}_test_config"

        for seed in EXPERIMENT_SEEDS:

            run_id = (
                f"{FINAL_EXPERIMENTS[algorithm]}"
                f"_{algorithm}_seed{seed}"
            )

            metrics = {
                "algorithm": algorithm,
                "run_id": run_id,
                "seed": seed,
                "mode": "final",
                "configuration_id": configuration_id,

                "episode_count": EVALUATION_EPISODES,

                "total_reward": (
                    100.0 * EVALUATION_EPISODES
                ),
                "mean_episode_reward": 100.0,
                "episode_reward_sample_std": 0.0,

                "successful_episodes": EVALUATION_EPISODES,
                "success_rate_percent": 100.0,

                "mean_episode_steps": 12.0,
                "mean_successful_episode_steps": 12.0,

                "mean_batteries_collected": 2.0,
                "mean_hazard_encounters": 0.0,

                "terminated_episodes": EVALUATION_EPISODES,
                "terminated_rate_percent": 100.0,

                "truncated_episodes": 0,
                "truncated_rate_percent": 0.0,

                "total_training_time_seconds": 1.0,
            }

            runs.append({
                "algorithm": algorithm,
                "run_id": run_id,
                "seed": seed,
                "mode": "final",
                "configuration_id": configuration_id,
                "evaluation_record_count": EVALUATION_EPISODES,
                "recalculated_metrics": metrics,
            })

    return runs



@pytest.fixture
def sample_validation_report(sample_final_runs):
    """Create a successful synthetic validation report."""

    return {
        "failed": [],
        "validated_runs": deepcopy(sample_final_runs),
    }


@pytest.fixture
def mock_validator(monkeypatch, sample_validation_report):
    """Replace full dataset validation with controlled data."""

    monkeypatch.setattr(
        comparison,
        "validate_all_manifests",
        lambda results_dir: sample_validation_report,
    )

    return sample_validation_report


@pytest.fixture
def grouped_final_runs(sample_final_runs):
    """Group synthetic final runs by algorithm."""

    return {
        algorithm: [
            run
            for run in sample_final_runs
            if run["algorithm"] == algorithm
        ]
        for algorithm in ALGORITHMS
    }
# ============================================================
# Final Results Collection Tests
# ============================================================


def test_collect_final_results(mock_validator, tmp_path):
    """Collect all three algorithms and their five final runs."""

    grouped = collect_final_results(tmp_path)

    assert tuple(grouped) == ALGORITHMS

    assert sum(
        len(runs)
        for runs in grouped.values()
    ) == 15

    for algorithm in ALGORITHMS:

        runs = grouped[algorithm]

        assert len(runs) == 5

        assert tuple(
            run["seed"] for run in runs
        ) == tuple(EXPERIMENT_SEEDS)

        assert all(
            run["algorithm"] == algorithm
            for run in runs
        )

        assert all(
            run["mode"] == "final"
            for run in runs
        )


def test_collect_excludes_validation_runs(
    mock_validator,
    tmp_path,
):
    """Validation runs must not enter the final comparison."""

    validation_run = deepcopy(
        mock_validator["validated_runs"][0]
    )

    validation_run["mode"] = "validation"

    mock_validator["validated_runs"].append(
        validation_run
    )

    grouped = collect_final_results(tmp_path)

    assert sum(
        len(runs)
        for runs in grouped.values()
    ) == 15

    assert all(
        run["mode"] == "final"
        for runs in grouped.values()
        for run in runs
    )


def test_collect_sorts_runs_by_seed(
    mock_validator,
    tmp_path,
):
    """Runs must be returned in the predefined seed order."""

    mock_validator["validated_runs"].reverse()

    grouped = collect_final_results(tmp_path)

    for runs in grouped.values():

        assert tuple(
            run["seed"] for run in runs
        ) == tuple(EXPERIMENT_SEEDS)


def test_collect_rejects_failed_validation(
    mock_validator,
    tmp_path,
):
    """Comparison must stop when validation fails."""

    mock_validator["failed"] = [
        {"error": "Invalid experiment results"}
    ]

    with pytest.raises(
        ValueError,
        match="Results validation failed",
    ):
        collect_final_results(tmp_path)


def test_collect_rejects_missing_final_run(
    mock_validator,
    tmp_path,
):
    """Reject an incomplete final dataset."""

    mock_validator["validated_runs"].pop()

    with pytest.raises(
        ValueError,
        match="Incorrect number of final runs",
    ):
        collect_final_results(tmp_path)


def test_collect_rejects_extra_final_run(
    mock_validator,
    tmp_path,
):
    """Reject unexpected additional final runs."""

    extra_run = deepcopy(
        mock_validator["validated_runs"][0]
    )

    mock_validator["validated_runs"].append(
        extra_run
    )

    with pytest.raises(
        ValueError,
        match="Incorrect number of final runs",
    ):
        collect_final_results(tmp_path)


def test_collect_rejects_duplicate_seed(
    mock_validator,
    tmp_path,
):
    """Reject duplicate seeds within an algorithm."""

    runs = mock_validator["validated_runs"]

    runs[1]["seed"] = runs[0]["seed"]

    with pytest.raises(
        ValueError,
        match="Incorrect final seeds",
    ):
        collect_final_results(tmp_path)


def test_collect_rejects_unexpected_seed(
    mock_validator,
    tmp_path,
):
    """Reject seeds outside the experimental protocol."""

    mock_validator["validated_runs"][0]["seed"] = 999

    with pytest.raises(
        ValueError,
        match="Incorrect final seeds",
    ):
        collect_final_results(tmp_path)


def test_collect_rejects_inconsistent_configuration(
    mock_validator,
    tmp_path,
):
    """All final runs of an algorithm need one configuration."""

    mock_validator["validated_runs"][0][
        "configuration_id"
    ] = "different_configuration"

    with pytest.raises(
        ValueError,
        match="Inconsistent final configuration",
    ):
        collect_final_results(tmp_path)


@pytest.mark.parametrize(
    "episode_count",
    [0, 50, 99, 101],
)
def test_collect_rejects_incorrect_evaluation_budget(
    mock_validator,
    tmp_path,
    episode_count,
):
    """Every final run must contain 100 evaluation episodes."""

    mock_validator["validated_runs"][0][
        "evaluation_record_count"
    ] = episode_count

    with pytest.raises(
        ValueError,
        match="Incorrect evaluation budget",
    ):
        collect_final_results(tmp_path)


def test_collect_rejects_incorrect_algorithm_assignment(
    mock_validator,
    tmp_path,
):
    """Reject incorrect distribution of runs across algorithms."""

    mock_validator["validated_runs"][0][
        "algorithm"
    ] = "q_learning"

    with pytest.raises(
        ValueError,
        match="Incorrect final seeds",
    ):
        collect_final_results(tmp_path)
# ============================================================
# Cross-Experiment Aggregation Tests
# ============================================================


def test_aggregate_final_results(grouped_final_runs):
    """Generate one aggregate for each algorithm."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    assert len(aggregates) == 3

    assert tuple(
        aggregate["algorithm"]
        for aggregate in aggregates
    ) == ALGORITHMS

    for aggregate in aggregates:

        assert aggregate["mode"] == "final"

        assert aggregate["run_count"] == 5

        assert aggregate["configuration_id"] == (
            f"{aggregate['algorithm']}_test_config"
        )


def test_aggregate_correct_mean(grouped_final_runs):
    """Calculate the correct equal-weight mean."""

    rewards = [10.0, 20.0, 30.0, 40.0, 50.0]

    for run, reward in zip(
        grouped_final_runs["q_learning"],
        rewards,
    ):
        run["recalculated_metrics"][
            "mean_episode_reward"
        ] = reward

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    q_aggregate = next(
        aggregate
        for aggregate in aggregates
        if aggregate["algorithm"] == "q_learning"
    )

    reward_metrics = q_aggregate["metrics"][
        "mean_episode_reward"
    ]

    assert reward_metrics["mean"] == pytest.approx(
        30.0
    )

    assert reward_metrics["n_runs"] == 5


def test_aggregate_correct_sample_std(grouped_final_runs):
    """Use sample standard deviation across independent runs."""

    rewards = [10.0, 20.0, 30.0, 40.0, 50.0]

    for run, reward in zip(
        grouped_final_runs["reinforce"],
        rewards,
    ):
        run["recalculated_metrics"][
            "mean_episode_reward"
        ] = reward

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    reinforce_aggregate = next(
        aggregate
        for aggregate in aggregates
        if aggregate["algorithm"] == "reinforce"
    )

    reward_metrics = reinforce_aggregate["metrics"][
        "mean_episode_reward"
    ]

    assert reward_metrics["sample_std"] == pytest.approx(
        15.811388300841896
    )


def test_aggregate_zero_variability(grouped_final_runs):
    """Identical run results must have zero sample SD."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    for aggregate in aggregates:

        metrics = aggregate["metrics"]

        assert metrics["mean_episode_reward"][
            "sample_std"
        ] == pytest.approx(0.0)

        assert metrics["success_rate_percent"][
            "sample_std"
        ] == pytest.approx(0.0)

        assert metrics["mean_episode_steps"][
            "sample_std"
        ] == pytest.approx(0.0)


def test_aggregate_keeps_algorithms_separate(
    grouped_final_runs,
):
    """Never combine metrics from different algorithms."""

    expected_rewards = {
        "policy_iteration": 121.0,
        "q_learning": 100.0,
        "reinforce": -43.0,
    }

    for algorithm, runs in grouped_final_runs.items():

        for run in runs:

            run["recalculated_metrics"][
                "mean_episode_reward"
            ] = expected_rewards[algorithm]

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    for aggregate in aggregates:

        algorithm = aggregate["algorithm"]

        actual_mean = aggregate["metrics"][
            "mean_episode_reward"
        ]["mean"]

        assert actual_mean == pytest.approx(
            expected_rewards[algorithm]
        )


def test_aggregate_handles_negative_rewards(
    grouped_final_runs,
):
    """Negative rewards must remain valid metric values."""

    rewards = [
        -100.0,
        -80.0,
        -60.0,
        -40.0,
        -20.0,
    ]

    for run, reward in zip(
        grouped_final_runs["reinforce"],
        rewards,
    ):
        run["recalculated_metrics"][
            "mean_episode_reward"
        ] = reward

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    reinforce_aggregate = next(
        aggregate
        for aggregate in aggregates
        if aggregate["algorithm"] == "reinforce"
    )

    assert reinforce_aggregate["metrics"][
        "mean_episode_reward"
    ]["mean"] == pytest.approx(-60.0)


def test_aggregate_rejects_missing_run(
    grouped_final_runs,
):
    """Reject an aggregate containing fewer than five runs."""

    grouped_final_runs["q_learning"].pop()

    with pytest.raises(
        ValueError,
        match="Incorrect aggregate run count",
    ):
        aggregate_final_results(grouped_final_runs)



def test_aggregate_rejects_duplicate_seed(
    grouped_final_runs,
):
    """Duplicate seeds must not count as independent runs."""

    runs = grouped_final_runs["q_learning"]

    runs[1]["recalculated_metrics"]["seed"] = (
        runs[0]["recalculated_metrics"]["seed"]
    )

    with pytest.raises(
        ValueError,
        match="Run summaries must have distinct run IDs and seeds",
    ):
        aggregate_final_results(grouped_final_runs)


def test_aggregate_rejects_mixed_configurations(
    grouped_final_runs,
):
    """Do not aggregate runs from different configurations."""

    grouped_final_runs["reinforce"][0][
        "recalculated_metrics"
    ]["configuration_id"] = "different_config"

    with pytest.raises(
        ValueError,
        match="Run summaries must have the same mode and configuration_id",
    ):
        aggregate_final_results(grouped_final_runs)


def test_aggregate_rejects_mixed_modes(
    grouped_final_runs,
):
    """Do not aggregate validation and final metrics together."""

    grouped_final_runs["policy_iteration"][0][
        "recalculated_metrics"
    ]["mode"] = "validation"

    with pytest.raises(
        ValueError,
        match="Run summaries must have the same mode and configuration_id",
    ):
        aggregate_final_results(grouped_final_runs)



def test_aggregate_does_not_modify_input(
    grouped_final_runs,
):
    """Aggregation must not modify the original run data."""

    original = deepcopy(grouped_final_runs)

    aggregate_final_results(grouped_final_runs)

    assert grouped_final_runs == original

# ============================================================
# Comparison Summary Tests
# ============================================================


def test_print_comparison_summary(
    grouped_final_runs,
    capsys,
):
    """Display the final comparison and dataset counts."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    print_comparison_summary(
        grouped_final_runs,
        aggregates,
    )

    output = capsys.readouterr().out

    assert "Final Cross-Algorithm Comparison" in output
    assert "Algorithms compared: 3" in output
    assert "Total final runs: 15" in output
    assert "Total final evaluation episodes: 1500" in output

    assert output.count("Independent runs: 5") == 3
    assert output.count("Evaluation episodes: 500") == 3
    assert output.count("Seeds: 42, 43, 44, 45, 46") == 3


def test_print_summary_contains_metrics(
    grouped_final_runs,
    capsys,
):
    """Display all six selected comparative metrics."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    print_comparison_summary(
        grouped_final_runs,
        aggregates,
    )

    output = capsys.readouterr().out

    expected_labels = (
        "Average reward:",
        "Success rate (%):",
        "Average episode steps:",
        "Training time (s):",
        "Collected batteries:",
        "Hazard encounters:",
    )

    for label in expected_labels:

        assert output.count(label) == 3


def test_print_summary_reports_mean_and_std(
    grouped_final_runs,
    capsys,
):
    """Display both mean and sample standard deviation."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    print_comparison_summary(
        grouped_final_runs,
        aggregates,
    )

    output = capsys.readouterr().out

    assert (
        "Average reward: 100.000000 +/- 0.000000"
        in output
    )


def test_print_summary_handles_unavailable_metrics(
    grouped_final_runs,
    capsys,
):
    """Handle metrics with missing observations."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    aggregates[0]["metrics"]["mean_episode_reward"] = {
        "mean": None,
        "sample_std": None,
        "n_runs": 0,
    }

    aggregates[1]["metrics"]["mean_episode_reward"] = {
        "mean": 100.0,
        "sample_std": None,
        "n_runs": 1,
    }

    print_comparison_summary(
        grouped_final_runs,
        aggregates,
    )

    output = capsys.readouterr().out

    assert "Average reward: N/A" in output

    assert (
        "Average reward: 100.000000 (SD unavailable)"
        in output
    )


def test_print_summary_reports_timing_limitation(
    grouped_final_runs,
    capsys,
):
    """Disclose limitations of recorded training times."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    print_comparison_summary(
        grouped_final_runs,
        aggregates,
    )

    output = capsys.readouterr().out

    assert "may not be directly comparable" in output

    assert (
        "hardware and software environments"
        in output
    )
# ============================================================
# Comparative Tables Tests
# ============================================================


@pytest.fixture
def saved_comparison_tables(
    grouped_final_runs,
    tmp_path,
):
    """Generate comparison tables in an isolated directory."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    return save_comparison_tables(
        grouped_final_runs,
        aggregates,
        results_dir=tmp_path,
        comparison_id="test_comparison",
    )


def test_save_comparison_creates_four_files(
    saved_comparison_tables,
    tmp_path,
):
    """Save all required comparison files."""

    expected_files = {
        "run_summaries_path": "run_summaries.csv",
        "comparative_path": "comparative_metrics.csv",
        "aggregate_path": "aggregate_metrics.json",
        "configuration_path": "comparison_config.json",
    }

    assert set(saved_comparison_tables) == set(
        expected_files
    )

    expected_directory = (
        tmp_path
        / "metrics"
        / "final"
        / "test_comparison"
    )

    for key, filename in expected_files.items():

        path = saved_comparison_tables[key]

        assert path == expected_directory / filename
        assert path.is_file()
        assert path.stat().st_size > 0


def test_saved_run_summaries(
    saved_comparison_tables,
):
    """Save exactly 15 distinct final run summaries."""

    path = saved_comparison_tables[
        "run_summaries_path"
    ]

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    assert len(records) == 15

    assert len({
        record["run_id"]
        for record in records
    }) == 15

    assert all(
        record["mode"] == "final"
        for record in records
    )

    for algorithm in ALGORITHMS:

        runs = [
            record
            for record in records
            if record["algorithm"] == algorithm
        ]

        assert len(runs) == 5

        assert {
            int(record["seed"])
            for record in runs
        } == set(EXPERIMENT_SEEDS)


def test_saved_comparative_metrics(
    saved_comparison_tables,
):
    """Save one comparative record per algorithm."""

    path = saved_comparison_tables[
        "comparative_path"
    ]

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    assert len(records) == 3

    assert {
        record["algorithm"]
        for record in records
    } == set(ALGORITHMS)

    for record in records:

        assert record["mode"] == "final"
        assert int(record["run_count"]) == 5

        assert float(
            record["mean_episode_reward_mean"]
        ) == pytest.approx(100.0)

        assert float(
            record["mean_episode_reward_sample_std"]
        ) == pytest.approx(0.0)

        assert int(
            record["mean_episode_reward_n_runs"]
        ) == 5


def test_saved_aggregate_json(
    saved_comparison_tables,
    grouped_final_runs,
):
    """Preserve the complete aggregate metric structure."""

    path = saved_comparison_tables[
        "aggregate_path"
    ]

    with path.open(encoding="utf-8") as file:

        saved = json.load(file)

    expected = aggregate_final_results(
        grouped_final_runs
    )

    assert saved == expected


def test_saved_comparison_configuration(
    saved_comparison_tables,
):
    """Preserve experiment settings and provenance."""

    path = saved_comparison_tables[
        "configuration_path"
    ]

    with path.open(encoding="utf-8") as file:

        configuration = json.load(file)

    assert (
        configuration["comparison_id"]
        == "test_comparison"
    )

    assert configuration["mode"] == "final"

    assert configuration["algorithms"] == list(
        ALGORITHMS
    )

    assert configuration["source_experiments"] == (
        FINAL_EXPERIMENTS
    )

    assert configuration["seeds"] == list(
        EXPERIMENT_SEEDS
    )

    assert configuration[
        "independent_runs_per_algorithm"
    ] == 5

    assert configuration[
        "evaluation_episodes_per_run"
    ] == 100

    assert configuration["total_runs"] == 15

    assert configuration[
        "total_evaluation_episodes"
    ] == 1500

    assert configuration["configuration_ids"] == {
        algorithm: f"{algorithm}_test_config"
        for algorithm in ALGORITHMS
    }


def test_saved_configuration_documents_limitations(
    saved_comparison_tables,
):
    """Document aggregation and experimental limitations."""

    path = saved_comparison_tables[
        "configuration_path"
    ]

    with path.open(encoding="utf-8") as file:

        configuration = json.load(file)

    assert (
        "sample standard deviation"
        in configuration["aggregation_method"]
    )

    assert (
        "hardware and software"
        in configuration["training_time_limitation"]
    )

    assert (
        "deterministic"
        in configuration["environment_limitation"]
    )

    assert (
        "generalization"
        in configuration["environment_limitation"]
    )


def test_save_comparison_prevents_overwriting(
    saved_comparison_tables,
    grouped_final_runs,
    tmp_path,
):
    """Existing comparison files must remain unchanged."""

    original_contents = {
        key: path.read_bytes()
        for key, path in saved_comparison_tables.items()
    }

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    with pytest.raises(FileExistsError):

        save_comparison_tables(
            grouped_final_runs,
            aggregates,
            results_dir=tmp_path,
            comparison_id="test_comparison",
        )

    for key, path in saved_comparison_tables.items():

        assert path.read_bytes() == original_contents[key]


@pytest.mark.parametrize(
    "comparison_id",
    [
        "",
        "../outside",
        "nested/folder",
        "nested\\folder",
        "invalid id",
        "comparison!",
        "مقارنة",
        None,
        123,
    ],
)
def test_save_comparison_rejects_invalid_identifier(
    grouped_final_runs,
    tmp_path,
    comparison_id,
):
    """Reject unsafe or invalid output identifiers."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    with pytest.raises(
        ValueError,
        match="Invalid comparison identifier",
    ):
        save_comparison_tables(
            grouped_final_runs,
            aggregates,
            results_dir=tmp_path,
            comparison_id=comparison_id,
        )

    assert not list(tmp_path.iterdir())


# ============================================================
# Comparative Figures Tests
# ============================================================


@pytest.fixture
def saved_comparison_figures(
    grouped_final_runs,
    tmp_path,
):
    """Generate real comparative PNG figures."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    return generate_comparison_figures(
        aggregates,
        results_dir=tmp_path,
        comparison_id="test_comparison",
    )


def test_generate_six_comparative_figures(
    saved_comparison_figures,
):
    """Generate all six required comparative figures."""

    assert len(saved_comparison_figures) == 6

    expected_names = {
        "mean_episode_reward.png",
        "success_rate_percent.png",
        "mean_episode_steps.png",
        "total_training_time_seconds.png",
        "mean_batteries_collected.png",
        "mean_hazard_encounters.png",
    }

    assert {
        path.name
        for path in saved_comparison_figures
    } == expected_names


def test_comparative_figures_output_directory(
    saved_comparison_figures,
    tmp_path,
):
    """Store figures in the correct final comparison directory."""

    expected_directory = (
        tmp_path
        / "figures"
        / "final"
        / "test_comparison"
    )

    for path in saved_comparison_figures:

        assert path.parent == expected_directory
        assert path.is_file()
        assert path.stat().st_size > 0


def test_comparative_figures_are_valid_pngs(
    saved_comparison_figures,
):
    """Verify that every generated PNG can be decoded."""

    from PIL import Image

    for path in saved_comparison_figures:

        with Image.open(path) as image:

            assert image.format == "PNG"
            assert image.width > 0
            assert image.height > 0

            image.verify()


def test_comparative_figures_close_matplotlib_figures(
    grouped_final_runs,
    tmp_path,
):
    """Avoid leaking open Matplotlib figures."""

    import matplotlib.pyplot as plt

    before = set(plt.get_fignums())

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    generate_comparison_figures(
        aggregates,
        results_dir=tmp_path,
        comparison_id="figure_cleanup",
    )

    assert set(plt.get_fignums()) == before


def test_comparative_figures_prevent_overwriting(
    saved_comparison_figures,
    grouped_final_runs,
    tmp_path,
):
    """Preserve previously generated figures."""

    original_contents = {
        path: path.read_bytes()
        for path in saved_comparison_figures
    }

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    with pytest.raises(FileExistsError):

        generate_comparison_figures(
            aggregates,
            results_dir=tmp_path,
            comparison_id="test_comparison",
        )

    for path, content in original_contents.items():

        assert path.read_bytes() == content


@pytest.mark.parametrize(
    "comparison_id",
    [
        "",
        "../outside",
        "nested/folder",
        "nested\\folder",
        "invalid id",
        "comparison!",
        "مقارنة",
        None,
        123,
    ],
)
def test_comparative_figures_reject_invalid_identifier(
    grouped_final_runs,
    tmp_path,
    comparison_id,
):
    """Reject unsafe comparison output identifiers."""

    aggregates = aggregate_final_results(
        grouped_final_runs
    )

    with pytest.raises(
        ValueError,
        match="Invalid comparison identifier",
    ):
        generate_comparison_figures(
            aggregates,
            results_dir=tmp_path,
            comparison_id=comparison_id,
        )

    assert not list(tmp_path.iterdir())


# ============================================================
# Learning and Convergence Fixtures
# ============================================================


@pytest.fixture
def grouped_runs_with_training_logs(
    grouped_final_runs,
    tmp_path,
):
    """Create synthetic training logs for all 15 final runs."""

    from training.train import TRAINING_LOG_FIELDS

    grouped = deepcopy(grouped_final_runs)

    for algorithm, runs in grouped.items():

        for run in runs:

            path = (
                tmp_path
                / "synthetic_training_logs"
                / f"{run['run_id']}_training.csv"
            )

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            is_pi = algorithm == "policy_iteration"

            progress_unit = (
                "iteration" if is_pi else "episode"
            )

            record_count = 6 if is_pi else 60

            records = []

            for index in range(1, record_count + 1):

                record = {
                    field: None
                    for field in TRAINING_LOG_FIELDS
                }

                record.update({
                    "algorithm": algorithm,
                    "run_id": run["run_id"],
                    "seed": run["seed"],
                    "progress_unit": progress_unit,
                    "progress_index": index,
                    "episode_reward": 100.0,
                    "episode_steps": 12,
                    "success": True,
                    "training_time_seconds": index * 0.01,
                })

                if is_pi:

                    record.update({
                        "convergence_delta": (
                            0.0
                            if index == record_count
                            else 1.0 / index
                        ),
                        "evaluation_sweeps": 10,
                        "policy_stable": (
                            index == record_count
                        ),
                    })

                elif algorithm == "q_learning":

                    record.update({
                        "convergence_delta": 1.0 / index,
                        "epsilon": max(
                            0.01,
                            1.0 / index,
                        ),
                        "mean_abs_td_error": 1.0 / index,
                    })

                else:

                    record.update({
                        "policy_update_norm": 1.0 / index,
                    })

                records.append(record)

            with path.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=TRAINING_LOG_FIELDS,
                )

                writer.writeheader()
                writer.writerows(records)

            run["paths"] = {
                "training_log_path": path,
            }

    return grouped


@pytest.fixture
def training_figures_directory(tmp_path):
    """Prepare the comparative figures output directory."""

    directory = (
        tmp_path
        / "figures"
        / "final"
        / "test_comparison"
    )

    directory.mkdir(parents=True)

    return directory


@pytest.fixture
def saved_training_figures(
    grouped_runs_with_training_logs,
    training_figures_directory,
    tmp_path,
):
    """Generate real learning and convergence figures."""

    return generate_training_figures(
        grouped_runs_with_training_logs,
        results_dir=tmp_path,
        comparison_id="test_comparison",
        window=50,
    )

# ============================================================
# Learning and Convergence Figures Tests
# ============================================================


def test_generate_six_training_figures(
    saved_training_figures,
):
    """Generate learning, convergence and PI progress figures."""

    assert len(saved_training_figures) == 6

    expected_names = {
        "moving_mean_episode_reward.png",
        "moving_success_rate_percent.png",
        "policy_iteration_convergence.png",
        "q_learning_convergence.png",
        "reinforce_convergence.png",
        "policy_iteration_progress.png",
    }

    assert {
        path.name
        for path in saved_training_figures
    } == expected_names


def test_training_figures_output_directory(
    saved_training_figures,
    training_figures_directory,
):
    """Save all training figures in the comparison directory."""

    for path in saved_training_figures:

        assert path.parent == training_figures_directory
        assert path.is_file()
        assert path.stat().st_size > 0


def test_training_figures_are_valid_pngs(
    saved_training_figures,
):
    """Verify that training figures are readable PNG files."""

    from PIL import Image

    for path in saved_training_figures:

        with Image.open(path) as image:

            assert image.format == "PNG"
            assert image.width > 0
            assert image.height > 0

            image.verify()


def test_training_figures_close_matplotlib_figures(
    grouped_runs_with_training_logs,
    training_figures_directory,
    tmp_path,
):
    """Close Matplotlib figures after generation."""

    import matplotlib.pyplot as plt

    before = set(plt.get_fignums())

    generate_training_figures(
        grouped_runs_with_training_logs,
        results_dir=tmp_path,
        comparison_id="test_comparison",
        window=50,
    )

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "window",
    [0, -1, 1.5, True, None, "50"],
)
def test_training_figures_reject_invalid_window(
    grouped_runs_with_training_logs,
    training_figures_directory,
    tmp_path,
    window,
):
    """Reject invalid moving average windows."""

    with pytest.raises(
        ValueError,
        match="Moving average window must be a positive integer",
    ):
        generate_training_figures(
            grouped_runs_with_training_logs,
            results_dir=tmp_path,
            comparison_id="test_comparison",
            window=window,
        )

    assert not list(
        training_figures_directory.iterdir()
    )


def test_training_figures_require_output_directory(
    grouped_runs_with_training_logs,
    tmp_path,
):
    """Require an existing comparative figures directory."""

    with pytest.raises(
        ValueError,
        match="Comparative figures directory does not exist",
    ):
        generate_training_figures(
            grouped_runs_with_training_logs,
            results_dir=tmp_path,
            comparison_id="missing_comparison",
            window=50,
        )


def test_training_figures_prevent_overwriting(
    saved_training_figures,
    grouped_runs_with_training_logs,
    tmp_path,
):
    """Protect existing learning and convergence figures."""

    original_contents = {
        path: path.read_bytes()
        for path in saved_training_figures
    }

    with pytest.raises(FileExistsError):

        generate_training_figures(
            grouped_runs_with_training_logs,
            results_dir=tmp_path,
            comparison_id="test_comparison",
            window=50,
        )

    for path, content in original_contents.items():

        assert path.read_bytes() == content


def test_training_figures_reject_missing_training_log(
    grouped_runs_with_training_logs,
    training_figures_directory,
    tmp_path,
):
    """Fail when a required training log is missing."""

    run = grouped_runs_with_training_logs[
        "policy_iteration"
    ][0]

    path = run["paths"]["training_log_path"]

    path.unlink()

    with pytest.raises(FileNotFoundError):

        generate_training_figures(
            grouped_runs_with_training_logs,
            results_dir=tmp_path,
            comparison_id="test_comparison",
            window=50,
        )

    assert not list(
        training_figures_directory.iterdir()
    )

# ============================================================
# End-to-End Comparison Integration Tests
# ============================================================


@pytest.fixture
def completed_comparison(
    grouped_runs_with_training_logs,
    monkeypatch,
    tmp_path,
):
    """Execute the complete comparison pipeline."""

    monkeypatch.setattr(
        comparison,
        "validate_all_manifests",
        lambda results_dir: {
            "failed": [],
            "validated_runs": [
                run
                for runs in grouped_runs_with_training_logs.values()
                for run in runs
            ],
        },
    )

    return compare_results(
        results_dir=tmp_path,
        comparison_id="integration_comparison",
    )


def test_end_to_end_comparison_result(
    completed_comparison,
):
    """Return the complete comparison result structure."""

    assert completed_comparison[
        "comparison_id"
    ] == "integration_comparison"

    assert len(
        completed_comparison["grouped_runs"]
    ) == 3

    assert sum(
        len(runs)
        for runs in completed_comparison[
            "grouped_runs"
        ].values()
    ) == 15

    assert len(
        completed_comparison["aggregate_summaries"]
    ) == 3

    assert len(
        completed_comparison["table_paths"]
    ) == 4

    assert len(
        completed_comparison["figure_paths"]
    ) == 12


def test_end_to_end_comparison_artifacts(
    completed_comparison,
    tmp_path,
):
    """Create all 16 expected output artifacts."""

    metrics_directory = (
        tmp_path
        / "metrics"
        / "final"
        / "integration_comparison"
    )

    figures_directory = (
        tmp_path
        / "figures"
        / "final"
        / "integration_comparison"
    )

    assert len(
        list(metrics_directory.iterdir())
    ) == 5

    assert len(
        list(figures_directory.glob("*.png"))
    ) == 12

    for path in completed_comparison[
        "table_paths"
    ].values():

        assert path.is_file()
        assert path.stat().st_size > 0

    for path in completed_comparison[
        "figure_paths"
    ]:

        assert path.is_file()
        assert path.stat().st_size > 0


def test_end_to_end_comparison_consistency(
    completed_comparison,
):
    """Ensure saved metrics match returned aggregates."""

    path = completed_comparison[
        "table_paths"
    ]["aggregate_path"]

    with path.open(encoding="utf-8") as file:

        saved = json.load(file)

    assert saved == completed_comparison[
        "aggregate_summaries"
    ]

    for aggregate in saved:

        assert aggregate["mode"] == "final"
        assert aggregate["run_count"] == 5

        assert aggregate["metrics"][
            "mean_episode_reward"
        ]["mean"] == pytest.approx(100.0)


def test_end_to_end_comparison_stops_on_validation_failure(
    monkeypatch,
    tmp_path,
):
    """Never generate outputs for invalid experiment data."""

    monkeypatch.setattr(
        comparison,
        "validate_all_manifests",
        lambda results_dir: {
            "failed": [
                {"error": "Invalid experiment results"}
            ],
            "validated_runs": [],
        },
    )

    with pytest.raises(
        ValueError,
        match="Results validation failed",
    ):
        compare_results(
            results_dir=tmp_path,
            comparison_id="failed_comparison",
        )

    assert not list(tmp_path.iterdir())


def test_end_to_end_comparison_prevents_overwriting(
    completed_comparison,
    monkeypatch,
    tmp_path,
):
    """Protect all existing comparison artifacts."""

    grouped = completed_comparison["grouped_runs"]

    monkeypatch.setattr(
        comparison,
        "collect_final_results",
        lambda results_dir: grouped,
    )

    paths = (
        list(
            completed_comparison[
                "table_paths"
            ].values()
        )
        + completed_comparison["figure_paths"]
    )

    original_contents = {
        path: path.read_bytes()
        for path in paths
    }

    with pytest.raises(FileExistsError):

        compare_results(
            results_dir=tmp_path,
            comparison_id="integration_comparison",
        )

    for path, content in original_contents.items():

        assert path.read_bytes() == content

# ============================================================
# Official Dataset Integration Test
# ============================================================


def test_comparison_with_official_results(
    monkeypatch,
    tmp_path,
):
    """Validate and compare the actual official experiment results."""

    from config import RESULTS_DIR
    from PIL import Image

    # Validate and collect the actual official dataset.
    grouped = collect_final_results(RESULTS_DIR)

    assert tuple(grouped) == ALGORITHMS

    assert sum(
        len(runs)
        for runs in grouped.values()
    ) == 15

    assert sum(
        run["evaluation_record_count"]
        for runs in grouped.values()
        for run in runs
    ) == 1500

    # Reuse validated official data while writing only
    # to an isolated temporary output directory.
    monkeypatch.setattr(
        comparison,
        "collect_final_results",
        lambda results_dir: grouped,
    )

    result = compare_results(
        results_dir=tmp_path,
        comparison_id="official_dataset_test",
    )

    aggregates = {
        aggregate["algorithm"]: aggregate
        for aggregate in result["aggregate_summaries"]
    }

    expected_metrics = {
        "policy_iteration": {
            "mean_episode_reward": 121.0,
            "success_rate_percent": 100.0,
            "mean_episode_steps": 12.0,
            "mean_batteries_collected": 2.0,
            "mean_hazard_encounters": 0.0,
        },
        "q_learning": {
            "mean_episode_reward": 121.0,
            "success_rate_percent": 100.0,
            "mean_episode_steps": 12.0,
            "mean_batteries_collected": 2.0,
            "mean_hazard_encounters": 0.0,
        },
        "reinforce": {
            "mean_episode_reward": -43.0,
            "success_rate_percent": 20.0,
            "mean_episode_steps": 82.4,
            "mean_batteries_collected": 1.2,
            "mean_hazard_encounters": 0.0,
        },
    }

    for algorithm, metrics in expected_metrics.items():

        aggregate = aggregates[algorithm]

        assert aggregate["run_count"] == 5

        for metric, expected in metrics.items():

            actual = aggregate["metrics"][
                metric
            ]["mean"]

            assert actual == pytest.approx(expected)

    # Check the observed between-run variability.
    for algorithm in (
        "policy_iteration",
        "q_learning",
    ):

        assert aggregates[algorithm]["metrics"][
            "mean_episode_reward"
        ]["sample_std"] == pytest.approx(0.0)

    assert aggregates["reinforce"]["metrics"][
        "mean_episode_reward"
    ]["sample_std"] == pytest.approx(
        91.678787,
        abs=1e-5,
    )

    # Verify all comparison artifacts.
    assert len(result["table_paths"]) == 4
    assert len(result["figure_paths"]) == 12

    for path in result["table_paths"].values():

        assert path.is_file()
        assert path.is_relative_to(tmp_path)

    for path in result["figure_paths"]:

        assert path.is_file()
        assert path.is_relative_to(tmp_path)

        with Image.open(path) as image:

            assert image.format == "PNG"

            image.verify()

# ============================================================
# Comparison Reliability Tests
# ============================================================


def test_comparison_completion_marker(
    completed_comparison,
):
    """Create a completion marker after successful generation."""

    path = completed_comparison["completion_path"]

    assert path.is_file()
    assert path.name == "completion.json"

    with path.open(encoding="utf-8") as file:

        completion = json.load(file)

    assert completion == {
        "comparison_id": "integration_comparison",
        "mode": "final",
        "status": "completed",
        "algorithms_compared": 3,
        "total_runs": 15,
        "total_evaluation_episodes": 1500,
        "tables_generated": 4,
        "comparative_figures": 6,
        "training_figures": 6,
        "total_figures": 12,
        "total_artifacts": 16,
    }


@pytest.mark.parametrize(
    "existing_directory",
    ["metrics", "figures"],
)
def test_comparison_preflight_rejects_existing_output(
    monkeypatch,
    tmp_path,
    existing_directory,
):
    """Reject output conflicts before validation or writing."""

    existing = (
        tmp_path
        / existing_directory
        / "final"
        / "conflicting_comparison"
    )

    existing.mkdir(parents=True)

    original_file = existing / "original.txt"

    original_file.write_text(
        "Preserve existing results",
        encoding="utf-8",
    )

    def unexpected_collection(*args, **kwargs):

        pytest.fail(
            "Collection must not start after an output conflict."
        )

    monkeypatch.setattr(
        comparison,
        "collect_final_results",
        unexpected_collection,
    )

    with pytest.raises(
        FileExistsError,
        match="Comparison output already exists",
    ):
        compare_results(
            results_dir=tmp_path,
            comparison_id="conflicting_comparison",
        )

    other_directory = (
        "figures"
        if existing_directory == "metrics"
        else "metrics"
    )

    assert not (
        tmp_path / other_directory
    ).exists()

    assert original_file.read_text(
        encoding="utf-8"
    ) == "Preserve existing results"


@pytest.mark.parametrize(
    "comparison_id",
    [
        "",
        "../outside",
        "nested/folder",
        "nested\\folder",
        "invalid id",
        "comparison!",
        "مقارنة",
        None,
        123,
    ],
)
def test_training_figures_reject_invalid_identifier(
    grouped_final_runs,
    tmp_path,
    comparison_id,
):
    """Validate identifiers before accessing training paths."""

    with pytest.raises(
        ValueError,
        match="Invalid comparison identifier",
    ):
        generate_training_figures(
            grouped_final_runs,
            results_dir=tmp_path,
            comparison_id=comparison_id,
        )

    assert not list(tmp_path.iterdir())


def test_comparison_rejects_invalid_id_before_collection(
    monkeypatch,
    tmp_path,
):
    """Reject invalid identifiers before expensive validation."""

    def unexpected_collection(*args, **kwargs):

        pytest.fail(
            "Collection must not start for an invalid identifier."
        )

    monkeypatch.setattr(
        comparison,
        "collect_final_results",
        unexpected_collection,
    )

    with pytest.raises(
        ValueError,
        match="Invalid comparison identifier",
    ):
        compare_results(
            results_dir=tmp_path,
            comparison_id="../outside",
        )

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "failed_stage",
    [
        "generate_comparison_figures",
        "generate_training_figures",
    ],
)
def test_failed_comparison_has_no_completion_marker(
    grouped_runs_with_training_logs,
    monkeypatch,
    tmp_path,
    failed_stage,
):
    """Never mark a partially generated comparison as complete."""

    monkeypatch.setattr(
        comparison,
        "collect_final_results",
        lambda results_dir: grouped_runs_with_training_logs,
    )

    def failing_stage(*args, **kwargs):

        raise RuntimeError(
            "Simulated figure generation failure"
        )

    monkeypatch.setattr(
        comparison,
        failed_stage,
        failing_stage,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated figure generation failure",
    ):
        compare_results(
            results_dir=tmp_path,
            comparison_id="incomplete_comparison",
        )

    metrics_dir = (
        tmp_path
        / "metrics"
        / "final"
        / "incomplete_comparison"
    )

    # Partial tables are retained for diagnosis.
    assert (
        metrics_dir / "run_summaries.csv"
    ).is_file()

    assert not (
        metrics_dir / "completion.json"
    ).exists()


@pytest.mark.parametrize(
    "artifact_problem",
    ["missing", "empty"],
)
def test_comparison_rejects_invalid_artifact(
    grouped_runs_with_training_logs,
    monkeypatch,
    tmp_path,
    artifact_problem,
):
    """Reject missing or empty generated artifacts."""

    monkeypatch.setattr(
        comparison,
        "collect_final_results",
        lambda results_dir: grouped_runs_with_training_logs,
    )

    original_generator = (
        comparison.generate_training_figures
    )

    def damaged_generator(*args, **kwargs):

        paths = original_generator(*args, **kwargs)

        if artifact_problem == "missing":

            paths[0].unlink()

        else:

            paths[0].write_bytes(b"")

        return paths

    monkeypatch.setattr(
        comparison,
        "generate_training_figures",
        damaged_generator,
    )

    with pytest.raises(
        ValueError,
        match="Missing or empty comparison artifact",
    ):
        compare_results(
            results_dir=tmp_path,
            comparison_id="damaged_comparison",
        )

    assert not (
        tmp_path
        / "metrics"
        / "final"
        / "damaged_comparison"
        / "completion.json"
    ).exists()


def test_comparison_rejects_duplicate_artifact_paths(
    grouped_runs_with_training_logs,
    monkeypatch,
    tmp_path,
):
    """Reject duplicate paths in the generated artifact list."""

    monkeypatch.setattr(
        comparison,
        "collect_final_results",
        lambda results_dir: grouped_runs_with_training_logs,
    )

    original_generator = (
        comparison.generate_training_figures
    )

    def duplicate_generator(*args, **kwargs):

        paths = original_generator(*args, **kwargs)

        paths[-1] = paths[0]

        return paths

    monkeypatch.setattr(
        comparison,
        "generate_training_figures",
        duplicate_generator,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate comparison artifact paths",
    ):
        compare_results(
            results_dir=tmp_path,
            comparison_id="duplicate_artifacts",
        )

    assert not (
        tmp_path
        / "metrics"
        / "final"
        / "duplicate_artifacts"
        / "completion.json"
    ).exists()

# ============================================================
# Comparison CLI Tests
# ============================================================


def test_comparison_cli_success(
    monkeypatch,
    tmp_path,
):
    """Forward CLI arguments and return a successful exit code."""

    import sys

    received = {}

    def fake_compare_results(
        results_dir,
        comparison_id,
    ):

        received["results_dir"] = results_dir
        received["comparison_id"] = comparison_id

        return {}

    monkeypatch.setattr(
        comparison,
        "compare_results",
        fake_compare_results,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_results.py",
            "--results-dir",
            str(tmp_path),
            "--comparison-id",
            "cli_comparison",
        ],
    )

    assert comparison.main() == 0

    assert received == {
        "results_dir": tmp_path,
        "comparison_id": "cli_comparison",
    }


def test_comparison_cli_default_arguments(
    monkeypatch,
):
    """Use the configured default results directory and ID."""

    import sys

    received = {}

    def fake_compare_results(
        results_dir,
        comparison_id,
    ):

        received["results_dir"] = results_dir
        received["comparison_id"] = comparison_id

        return {}

    monkeypatch.setattr(
        comparison,
        "compare_results",
        fake_compare_results,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_results.py"],
    )

    assert comparison.main() == 0

    assert received == {
        "results_dir": comparison.RESULTS_DIR,
        "comparison_id": comparison.DEFAULT_COMPARISON_ID,
    }


@pytest.mark.parametrize(
    "error_type",
    [
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
    ],
)
def test_comparison_cli_handles_errors(
    monkeypatch,
    capsys,
    error_type,
):
    """Return exit code 1 and report comparison failures."""

    import sys

    def failing_comparison(*args, **kwargs):

        raise error_type(
            "Simulated comparison failure"
        )

    monkeypatch.setattr(
        comparison,
        "compare_results",
        failing_comparison,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_results.py"],
    )

    with pytest.raises(SystemExit) as error:

        comparison.main()

    assert error.value.code == 1

    output = capsys.readouterr().err

    assert "Comparison failed:" in output

    assert "Simulated comparison failure" in output


def test_comparison_cli_help(
    monkeypatch,
    capsys,
):
    """Display CLI usage and available arguments."""

    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_results.py",
            "--help",
        ],
    )

    with pytest.raises(SystemExit) as error:

        comparison.main()

    assert error.value.code == 0

    output = capsys.readouterr().out

    assert "--results-dir" in output
    assert "--comparison-id" in output


def test_comparison_cli_rejects_unknown_argument(
    monkeypatch,
    capsys,
):
    """Reject unsupported CLI arguments."""

    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_results.py",
            "--unknown-option",
        ],
    )

    with pytest.raises(SystemExit) as error:

        comparison.main()

    assert error.value.code == 2

    output = capsys.readouterr().err

    assert "unrecognized arguments" in output


def test_comparison_cli_missing_dataset(
    tmp_path,
):
    """Execute the actual CLI against a missing dataset."""

    import subprocess
    import sys

    from config import PROJECT_ROOT

    missing_results = (
        tmp_path / "missing_results"
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.compare_results",
            "--results-dir",
            str(missing_results),
            "--comparison-id",
            "missing_dataset_test",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1

    assert "Comparison failed:" in result.stderr

    assert not missing_results.exists()
