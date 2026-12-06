
"""Tests for comparative experiment visualization."""

import csv

import matplotlib
import matplotlib.pyplot as plt
import pytest

from evaluation.plots import (
    COMPARATIVE_METRICS,
    save_figure,
    read_training_logs,
    plot_comparative_metric,
    plot_learning_curves,
    plot_convergence,
    plot_policy_iteration_progress,
    generate_experiment_plots,
)

from training.train import TRAINING_LOG_FIELDS


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def assert_valid_png(path):
    """Check that a nonempty PNG file was created."""

    assert path.is_file()
    assert path.stat().st_size > len(PNG_SIGNATURE)

    with path.open("rb") as file:
        assert file.read(8) == PNG_SIGNATURE


@pytest.fixture
def aggregate_summaries():

    summaries = []

    for index, algorithm in enumerate(
        ("policy_iteration", "q_learning", "reinforce")
    ):

        metrics = {
            "mean_episode_reward": 100.0 + index * 10,
            "success_rate_percent": 90.0 + index * 5,
            "mean_episode_steps": 15.0,
            "total_training_time_seconds": 1.0 + index,
            "mean_batteries_collected": 2.0,
            "mean_hazard_encounters": 0.0,
        }

        summaries.append(
            {
                "algorithm": algorithm,
                "mode": "validation",
                "configuration_id": f"{algorithm}_config",
                "run_count": 2,
                "metrics": {
                    metric: {
                        "mean": value,
                        "sample_std": 0.5,
                        "n_runs": 2,
                    }
                    for metric, value in metrics.items()
                },
            }
        )

    return summaries


@pytest.fixture
def training_runs(sample_training_records):

    runs = []

    for algorithm in (
        "policy_iteration",
        "q_learning",
        "reinforce",
    ):

        for seed in (42, 43):

            records = []

            for source in sample_training_records:

                record = dict(source)

                record.update(
                    algorithm=algorithm,
                    seed=seed,
                    run_id=f"{algorithm}_seed{seed}",
                )

                if algorithm == "policy_iteration":

                    record.update(
                        progress_unit="iteration",
                        evaluation_sweeps=10,
                        policy_stable=(
                            record["progress_index"] == 5
                        ),
                        epsilon=None,
                        mean_abs_td_error=None,
                    )

                elif algorithm == "reinforce":

                    record.update(
                        convergence_delta=None,
                        epsilon=None,
                        mean_abs_td_error=None,
                        policy_update_norm=0.05,
                    )

                records.append(record)

            runs.append(records)

    return runs


@pytest.fixture
def training_csv(
    tmp_path,
    sample_training_records,
):

    path = tmp_path / "training.csv"

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=TRAINING_LOG_FIELDS,
        )

        writer.writeheader()
        writer.writerows(sample_training_records)

    return path


@pytest.fixture
def experiment_result(
    results_dir,
    aggregate_summaries,
    training_runs,
):

    artifacts = []

    for records in training_runs:

        first = records[0]

        relative_path = (
            "training_logs"
            f"/{first['run_id']}_training.csv"
        )

        path = results_dir / relative_path

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=TRAINING_LOG_FIELDS,
            )

            writer.writeheader()
            writer.writerows(records)

        artifacts.append(
            {
                "algorithm": first["algorithm"],
                "seed": first["seed"],
                "run_id": first["run_id"],
                "training_log_path": relative_path,
            }
        )

    return {
        "experiment_id": "plot_test",
        "mode": "validation",
        "aggregate_summaries": aggregate_summaries,
        "run_artifacts": artifacts,
    }


def test_headless_matplotlib_backend():

    assert matplotlib.get_backend().lower() == "agg"


def test_save_figure(tmp_path):

    fig, ax = plt.subplots()

    ax.plot([1, 2, 3], [10, 20, 30])

    path = tmp_path / "figure.png"

    result = save_figure(fig, path)

    assert result == path

    assert_valid_png(path)

    assert not plt.fignum_exists(fig.number)


def test_save_figure_overwrite_protection(tmp_path):

    path = tmp_path / "existing.png"

    path.write_bytes(b"original content")

    fig, ax = plt.subplots()

    ax.plot([1, 2], [10, 20])

    with pytest.raises(FileExistsError):

        save_figure(fig, path)

    assert path.read_bytes() == b"original content"

    assert not plt.fignum_exists(fig.number)


def test_invalid_figure_extension(tmp_path):

    fig, ax = plt.subplots()

    try:

        with pytest.raises(ValueError):

            save_figure(
                fig,
                tmp_path / "figure.txt",
            )

    finally:

        plt.close(fig)


@pytest.mark.parametrize(
    "metric",
    tuple(COMPARATIVE_METRICS),
)
def test_comparative_metric(
    aggregate_summaries,
    tmp_path,
    metric,
):

    path = tmp_path / f"{metric}.png"

    plot_comparative_metric(
        aggregate_summaries,
        metric,
        path,
    )

    assert_valid_png(path)


def test_unknown_comparative_metric(
    aggregate_summaries,
    tmp_path,
):

    with pytest.raises(ValueError):

        plot_comparative_metric(
            aggregate_summaries,
            "unknown_metric",
            tmp_path / "invalid.png",
        )


def test_empty_comparative_data(tmp_path):

    with pytest.raises(ValueError):

        plot_comparative_metric(
            [],
            "mean_episode_reward",
            tmp_path / "empty.png",
        )


def test_mixed_experiment_modes(
    aggregate_summaries,
    tmp_path,
):

    aggregate_summaries[0]["mode"] = "final"

    with pytest.raises(ValueError):

        plot_comparative_metric(
            aggregate_summaries,
            "mean_episode_reward",
            tmp_path / "mixed.png",
        )


def test_duplicate_algorithms(
    aggregate_summaries,
    tmp_path,
):

    aggregate_summaries.append(
        aggregate_summaries[0]
    )

    with pytest.raises(ValueError):

        plot_comparative_metric(
            aggregate_summaries,
            "mean_episode_reward",
            tmp_path / "duplicate.png",
        )


def test_missing_metric_values(
    aggregate_summaries,
    tmp_path,
):

    aggregate_summaries[0]["metrics"][
        "mean_episode_reward"
    ]["mean"] = None

    path = tmp_path / "partial_data.png"

    plot_comparative_metric(
        aggregate_summaries,
        "mean_episode_reward",
        path,
    )

    assert_valid_png(path)


def test_all_metric_values_missing(
    aggregate_summaries,
    tmp_path,
):

    for summary in aggregate_summaries:

        summary["metrics"][
            "mean_episode_reward"
        ]["mean"] = None

    with pytest.raises(ValueError):

        plot_comparative_metric(
            aggregate_summaries,
            "mean_episode_reward",
            tmp_path / "missing.png",
        )


def test_single_run_without_standard_deviation(
    aggregate_summaries,
    tmp_path,
):

    summary = aggregate_summaries[0]

    summary["run_count"] = 1

    summary["metrics"]["mean_episode_reward"].update(
        sample_std=None,
        n_runs=1,
    )

    path = tmp_path / "single_run.png"

    plot_comparative_metric(
        [summary],
        "mean_episode_reward",
        path,
    )

    assert_valid_png(path)


def test_read_training_logs(
    training_csv,
    sample_training_records,
):

    records = read_training_logs(training_csv)

    assert records == sample_training_records

    assert isinstance(records[0]["seed"], int)
    assert isinstance(records[0]["episode_reward"], float)
    assert isinstance(records[0]["success"], bool)

    assert records[0]["policy_stable"] is None


def test_read_empty_training_log(tmp_path):

    path = tmp_path / "empty.csv"

    path.write_text(
        ",".join(TRAINING_LOG_FIELDS) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        read_training_logs(path)


@pytest.mark.parametrize(
    "metric",
    [
        "moving_mean_episode_reward",
        "moving_success_rate_percent",
    ],
)
def test_learning_curves(
    training_runs,
    tmp_path,
    metric,
):

    path = tmp_path / f"{metric}.png"

    plot_learning_curves(
        training_runs,
        path,
        window=3,
        metric=metric,
    )

    assert_valid_png(path)


def test_policy_iteration_excluded_from_learning_curves(
    training_runs,
    tmp_path,
):

    policy_runs = [
        records
        for records in training_runs
        if records[0]["algorithm"] == "policy_iteration"
    ]

    with pytest.raises(ValueError):

        plot_learning_curves(
            policy_runs,
            tmp_path / "invalid_curve.png",
            window=3,
        )


def test_learning_curve_window_larger_than_run(
    training_runs,
    tmp_path,
):

    with pytest.raises(ValueError):

        plot_learning_curves(
            training_runs,
            tmp_path / "short_run.png",
            window=100,
        )


def test_unknown_learning_curve_metric(
    training_runs,
    tmp_path,
):

    with pytest.raises(ValueError):

        plot_learning_curves(
            training_runs,
            tmp_path / "invalid_metric.png",
            window=3,
            metric="unknown",
        )


@pytest.mark.parametrize(
    "algorithm",
    [
        "policy_iteration",
        "q_learning",
        "reinforce",
    ],
)
def test_convergence_plots(
    training_runs,
    tmp_path,
    algorithm,
):

    path = tmp_path / f"{algorithm}_convergence.png"

    plot_convergence(
        training_runs,
        algorithm,
        path,
    )

    assert_valid_png(path)


def test_policy_iteration_progress(
    training_runs,
    tmp_path,
):

    path = tmp_path / "policy_iteration_progress.png"

    plot_policy_iteration_progress(
        training_runs,
        path,
    )

    assert_valid_png(path)


def test_policy_iteration_progress_requires_policy_data(
    training_runs,
    tmp_path,
):

    episode_runs = [
        records
        for records in training_runs
        if records[0]["algorithm"] != "policy_iteration"
    ]

    with pytest.raises(ValueError):

        plot_policy_iteration_progress(
            episode_runs,
            tmp_path / "missing_policy.png",
        )


def test_generate_all_experiment_plots(
    experiment_result,
    results_dir,
):

    existing_figures = set(plt.get_fignums())

    paths = generate_experiment_plots(
        experiment_result,
        results_dir=results_dir,
        window=3,
    )

    assert len(paths) == 12
    assert len(set(paths)) == 12

    expected_directory = (
        results_dir
        / "figures"
        / "validation"
        / "plot_test"
    )

    expected_names = {
        f"comparative_{metric}.png"
        for metric in COMPARATIVE_METRICS
    }

    expected_names.update(
        {
            "moving_mean_episode_reward.png",
            "moving_success_rate_percent.png",
            "policy_iteration_convergence.png",
            "q_learning_convergence.png",
            "reinforce_convergence.png",
            "policy_iteration_progress.png",
        }
    )

    assert {
        path.name for path in paths
    } == expected_names

    for path in paths:

        assert path.parent == expected_directory

        assert_valid_png(path)

    assert set(plt.get_fignums()) == existing_figures


def test_experiment_plot_overwrite_protection(
    experiment_result,
    results_dir,
):

    paths = generate_experiment_plots(
        experiment_result,
        results_dir=results_dir,
        window=3,
    )

    original_files = {
        path: path.read_bytes()
        for path in paths
    }

    with pytest.raises(FileExistsError):

        generate_experiment_plots(
            experiment_result,
            results_dir=results_dir,
            window=3,
        )

    for path, content in original_files.items():

        assert path.read_bytes() == content
