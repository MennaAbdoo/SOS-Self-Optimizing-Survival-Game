
"""Tests for automatic experiment results validation."""

import csv
import hashlib
import json

import pytest
import subprocess
import sys
from pathlib import Path

from experiments import validate_results as validator


# ============================================================
# Helpers
# ============================================================


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8",
    )

    return path


def write_csv(path, fields, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(records)

    return path


# ============================================================
# Artifact Path Validation
# ============================================================


def test_valid_artifact_path(tmp_path):

    artifact = tmp_path / "models" / "model.npz"

    artifact.parent.mkdir()
    artifact.write_bytes(b"test model")

    result = validator.resolve_artifact_path(
        tmp_path,
        "models/model.npz",
    )

    assert result == artifact.resolve()


def test_windows_artifact_path(tmp_path):

    artifact = tmp_path / "models" / "model.npz"

    artifact.parent.mkdir()
    artifact.write_bytes(b"test model")

    result = validator.resolve_artifact_path(
        tmp_path,
        r"models\model.npz",
    )

    assert result == artifact.resolve()


def test_missing_artifact_rejected(tmp_path):

    with pytest.raises(ValueError):

        validator.resolve_artifact_path(
            tmp_path,
            "missing.npz",
        )


def test_empty_artifact_rejected(tmp_path):

    artifact = tmp_path / "empty.npz"
    artifact.touch()

    with pytest.raises(ValueError):

        validator.resolve_artifact_path(
            tmp_path,
            "empty.npz",
        )


def test_absolute_artifact_path_rejected(tmp_path):

    artifact = tmp_path / "model.npz"
    artifact.write_bytes(b"model")

    with pytest.raises(ValueError):

        validator.resolve_artifact_path(
            tmp_path,
            str(artifact.resolve()),
        )


def test_path_traversal_rejected(tmp_path):

    with pytest.raises(ValueError):

        validator.resolve_artifact_path(
            tmp_path,
            "../outside.npz",
        )


# ============================================================
# Model Integrity Validation
# ============================================================


def test_matching_model_hash(tmp_path):

    model = tmp_path / "model.npz"

    content = b"original model"
    model.write_bytes(content)

    expected_hash = hashlib.sha256(
        content
    ).hexdigest()

    assert validator.verify_model_integrity(
        model,
        expected_hash,
        required=True,
    ) is True


def test_modified_model_rejected(tmp_path):

    model = tmp_path / "model.npz"

    expected_hash = hashlib.sha256(
        b"original model"
    ).hexdigest()

    model.write_bytes(b"modified model")

    with pytest.raises(ValueError):

        validator.verify_model_integrity(
            model,
            expected_hash,
            required=True,
        )


def test_missing_required_model_hash(tmp_path):

    model = tmp_path / "model.npz"
    model.write_bytes(b"model")

    with pytest.raises(ValueError):

        validator.verify_model_integrity(
            model,
            None,
            required=True,
        )


# ============================================================
# Manifest Validation
# ============================================================


@pytest.fixture
def valid_manifest_directory(tmp_path):

    directory = (
        tmp_path
        / "metrics"
        / "validation"
        / "test_experiment"
    )

    manifest = {
        "experiment_id": "test_experiment",
        "mode": "validation",
        "algorithms": ["q_learning"],
        "seeds": list(validator.EXPERIMENT_SEEDS),
        "training_episodes": validator.TRAIN_EPISODES,
        "evaluation_episodes": validator.VALIDATION_EPISODES,
        "hyperparameters": {
            "q_learning": validator.resolve_hyperparameters(
                "q_learning"
            )
        },
        "expected_runs": 5,
    }

    completion = {
        "experiment_id": "test_experiment",
        "status": "completed",
        "completed_runs": 5,
        "expected_runs": 5,
    }

    write_json(
        directory / "experiment_config.json",
        manifest,
    )

    write_json(
        directory / "completion.json",
        completion,
    )

    return directory


def test_valid_manifest(valid_manifest_directory):

    manifest = validator.validate_manifest(
        valid_manifest_directory
    )

    assert manifest["expected_runs"] == 5


def test_incomplete_experiment_rejected(
    valid_manifest_directory,
):

    path = valid_manifest_directory / "completion.json"

    completion = validator.read_json(path)
    completion["completed_runs"] = 4

    write_json(path, completion)

    with pytest.raises(ValueError):

        validator.validate_manifest(
            valid_manifest_directory
        )


def test_invalid_manifest_seed_rejected(
    valid_manifest_directory,
):

    path = (
        valid_manifest_directory
        / "experiment_config.json"
    )

    manifest = validator.read_json(path)
    manifest["seeds"] = [42, 43, 44, 45, 99]

    write_json(path, manifest)

    with pytest.raises(ValueError):

        validator.validate_manifest(
            valid_manifest_directory
        )


def test_invalid_evaluation_budget_rejected(
    valid_manifest_directory,
):

    path = (
        valid_manifest_directory
        / "experiment_config.json"
    )

    manifest = validator.read_json(path)
    manifest["evaluation_episodes"] = 10

    write_json(path, manifest)

    with pytest.raises(ValueError):

        validator.validate_manifest(
            valid_manifest_directory
        )


# ============================================================
# Evaluation Log Validation
# ============================================================


@pytest.fixture
def evaluation_record():

    return {
        "algorithm": "q_learning",
        "run_id": "test_run",
        "seed": 42,
        "episode": 1,
        "total_reward": 121.0,
        "steps": 12,
        "success": True,
        "batteries_collected": 2,
        "hazard_encounters": 0,
        "terminated": True,
        "truncated": False,
    }


def test_read_valid_evaluation_log(
    tmp_path,
    evaluation_record,
):

    path = write_csv(
        tmp_path / "evaluation.csv",
        validator.EVALUATION_LOG_FIELDS,
        [evaluation_record],
    )

    records = validator.read_evaluation_logs(path)

    assert records == [evaluation_record]


def test_invalid_evaluation_header(tmp_path):

    path = tmp_path / "evaluation.csv"

    path.write_text(
        "episode,reward\n1,121\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        validator.read_evaluation_logs(path)


def test_invalid_evaluation_boolean(
    tmp_path,
    evaluation_record,
):

    evaluation_record["success"] = "invalid"

    path = write_csv(
        tmp_path / "evaluation.csv",
        validator.EVALUATION_LOG_FIELDS,
        [evaluation_record],
    )

    with pytest.raises(ValueError):

        validator.read_evaluation_logs(path)


def test_empty_evaluation_log(tmp_path):

    path = write_csv(
        tmp_path / "evaluation.csv",
        validator.EVALUATION_LOG_FIELDS,
        [],
    )

    with pytest.raises(ValueError):

        validator.read_evaluation_logs(path)


def test_log_identity_mismatch(evaluation_record):

    run = {
        "algorithm": "q_learning",
        "seed": 43,
        "run_id": "test_run",
    }

    with pytest.raises(ValueError):

        validator.validate_log_identity(
            [evaluation_record],
            run,
        )


# ============================================================
# Training Log Validation
# ============================================================


@pytest.fixture
def training_validation_data():

    parameters = validator.resolve_hyperparameters(
        "q_learning"
    )

    run = {
        "algorithm": "q_learning",
        "run_id": "test_run",
        "seed": 42,
        "configuration": {
            "hyperparameters": parameters,
            "training_time_seconds": 0.5,
        },
    }

    manifest = {
        "training_episodes": 1,
    }

    record = {
        "algorithm": "q_learning",
        "run_id": "test_run",
        "seed": 42,
        "progress_unit": "episode",
        "progress_index": 1,
        "episode_reward": 121.0,
        "episode_steps": 12,
        "success": True,
        "convergence_delta": 0.1,
        "training_time_seconds": 0.4,
        "evaluation_sweeps": None,
        "policy_stable": None,
        "epsilon": 0.5,
        "mean_abs_td_error": 0.1,
        "policy_update_norm": None,
    }

    return [record], run, manifest


def test_valid_training_records(
    training_validation_data,
):

    records, run, manifest = training_validation_data

    validator.validate_training_records(
        records,
        run,
        manifest,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("progress_index", 2),
        ("progress_unit", "iteration"),
        ("episode_reward", float("nan")),
        ("episode_steps", 0),
        ("episode_steps", 101),
        ("success", "True"),
        ("training_time_seconds", -1.0),
        ("epsilon", -0.5),
        ("epsilon", 1.5),
        ("mean_abs_td_error", -0.1),
    ],
)
def test_invalid_training_record_rejected(
    training_validation_data,
    field,
    value,
):

    records, run, manifest = training_validation_data

    records[0][field] = value

    with pytest.raises(ValueError):

        validator.validate_training_records(
            records,
            run,
            manifest,
        )


def test_incorrect_training_record_count(
    training_validation_data,
):

    records, run, manifest = training_validation_data

    manifest["training_episodes"] = 2

    with pytest.raises(ValueError):

        validator.validate_training_records(
            records,
            run,
            manifest,
        )


def test_invalid_total_training_time(
    training_validation_data,
):

    records, run, manifest = training_validation_data

    run["configuration"]["training_time_seconds"] = 0.1

    with pytest.raises(ValueError):

        validator.validate_training_records(
            records,
            run,
            manifest,
        )


# ============================================================
# Metric Verification
# ============================================================


@pytest.mark.parametrize(
    "actual,expected",
    [
        ("121.0", 121.0),
        ("100", 100),
        ("True", True),
        ("False", False),
        ("", None),
        ("q_learning", "q_learning"),
        ("0.10000000001", 0.1),
    ],
)
def test_matching_metric_values(actual, expected):

    assert validator.metric_values_match(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "actual,expected",
    [
        ("120.0", 121.0),
        ("99", 100),
        ("False", True),
        ("0", None),
        ("nan", 1.0),
        ("inf", 1.0),
        ("reinforce", "q_learning"),
    ],
)
def test_mismatched_metric_values(actual, expected):

    assert not validator.metric_values_match(
        actual,
        expected,
    )


def test_metric_record_matches():

    validator.compare_metric_records(
        {
            "mean_episode_reward": "121.0",
            "success_rate_percent": "100.0",
        },
        {
            "mean_episode_reward": 121.0,
            "success_rate_percent": 100.0,
        },
        "test",
    )


def test_modified_metric_record_rejected():

    with pytest.raises(ValueError):

        validator.compare_metric_records(
            {"mean_episode_reward": "999.0"},
            {"mean_episode_reward": 121.0},
            "test",
        )


def test_missing_metric_field_rejected():

    with pytest.raises(ValueError):

        validator.compare_metric_records(
            {},
            {"mean_episode_reward": 121.0},
            "test",
        )


# ============================================================
# Aggregate JSON Verification
# ============================================================


def test_matching_nested_aggregate():

    expected = {
        "algorithm": "q_learning",
        "run_count": 5,
        "metrics": {
            "mean_episode_reward": {
                "mean": 121.0,
                "sample_std": 0.0,
                "n_runs": 5,
            }
        },
    }

    saved = json.loads(json.dumps(expected))

    validator.compare_json_values(
        saved,
        expected,
        "test",
    )


def test_modified_aggregate_mean_rejected():

    with pytest.raises(ValueError):

        validator.compare_json_values(
            {"metrics": {"mean": 999.0}},
            {"metrics": {"mean": 121.0}},
            "test",
        )


def test_modified_aggregate_std_rejected():

    with pytest.raises(ValueError):

        validator.compare_json_values(
            {"sample_std": 5.0},
            {"sample_std": 0.0},
            "test",
        )


def test_modified_aggregate_count_rejected():

    with pytest.raises(ValueError):

        validator.compare_json_values(
            {"run_count": 4},
            {"run_count": 5},
            "test",
        )


# ============================================================
# Experiment Completeness
# ============================================================


@pytest.fixture
def expected_experiment_paths(tmp_path):

    return [
        tmp_path / "metrics" / mode / experiment_id

        for mode, experiments
        in validator.EXPECTED_EXPERIMENTS.items()

        for experiment_id in experiments
    ]


def test_complete_experiment_inventory(
    expected_experiment_paths,
):

    validator.validate_experiment_inventory(
        expected_experiment_paths
    )


def test_missing_experiment_rejected(
    expected_experiment_paths,
):

    with pytest.raises(ValueError):

        validator.validate_experiment_inventory(
            expected_experiment_paths[:-1]
        )


def test_unexpected_experiment_rejected(
    expected_experiment_paths,
    tmp_path,
):

    paths = expected_experiment_paths + [
        tmp_path
        / "metrics"
        / "final"
        / "unexpected_experiment"
    ]

    with pytest.raises(ValueError):

        validator.validate_experiment_inventory(paths)


def test_incorrect_algorithm_assignment():

    manifest = {
        "mode": "final",
        "experiment_id": "pi_final_v1",
        "algorithms": ["q_learning"],
    }

    with pytest.raises(ValueError):

        validator.validate_experiment_assignment(
            manifest
        )


# ============================================================
# Final Configuration Selection
# ============================================================


@pytest.fixture
def configuration_selection_runs():

    runs = []

    for algorithm in (
        "policy_iteration",
        "q_learning",
        "reinforce",
    ):

        configuration_id = f"{algorithm}_configuration"

        for mode in ("validation", "final"):

            runs.append({
                "algorithm": algorithm,
                "mode": mode,
                "configuration_id": configuration_id,
            })

    return runs


def test_valid_final_configuration_selection(
    configuration_selection_runs,
):

    count = validator.validate_final_configuration_selection(
        configuration_selection_runs
    )

    assert count == 3


def test_unvalidated_final_configuration_rejected(
    configuration_selection_runs,
):

    configuration_selection_runs[-1][
        "configuration_id"
    ] = "unvalidated_configuration"

    with pytest.raises(ValueError):

        validator.validate_final_configuration_selection(
            configuration_selection_runs
        )


def test_missing_final_algorithm_rejected(
    configuration_selection_runs,
):

    runs = configuration_selection_runs[:-1]

    with pytest.raises(ValueError):

        validator.validate_final_configuration_selection(
            runs
        )


# ============================================================
# Dataset Completeness
# ============================================================


@pytest.fixture
def complete_dataset_runs():

    runs = []

    for mode, experiments in (
        validator.EXPECTED_EXPERIMENTS.items()
    ):

        episodes = (
            validator.VALIDATION_EPISODES
            if mode == "validation"
            else validator.EVALUATION_EPISODES
        )

        for experiment_id, algorithm in experiments.items():

            for seed in validator.EXPERIMENT_SEEDS:

                runs.append({
                    "algorithm": algorithm,
                    "mode": mode,
                    "seed": seed,
                    "run_id": (
                        f"{experiment_id}_{algorithm}_seed{seed}"
                    ),
                    "evaluation_record_count": episodes,
                })

    return runs


def test_complete_dataset(complete_dataset_runs):

    validator.validate_dataset_completeness(
        complete_dataset_runs
    )


def test_missing_dataset_run_rejected(
    complete_dataset_runs,
):

    with pytest.raises(ValueError):

        validator.validate_dataset_completeness(
            complete_dataset_runs[:-1]
        )


def test_duplicate_dataset_run_id_rejected(
    complete_dataset_runs,
):

    complete_dataset_runs[-1]["run_id"] = (
        complete_dataset_runs[0]["run_id"]
    )

    with pytest.raises(ValueError):

        validator.validate_dataset_completeness(
            complete_dataset_runs
        )


def test_missing_evaluation_episode_rejected(
    complete_dataset_runs,
):

    complete_dataset_runs[-1][
        "evaluation_record_count"
    ] -= 1

    with pytest.raises(ValueError):

        validator.validate_dataset_completeness(
            complete_dataset_runs
        )


# ============================================================
# End-to-End Results Validation
# ============================================================


def test_full_official_results_validation():

    report = validator.validate_all_manifests(
        validator.RESULTS_DIR
    )

    assert report["total"] == 15
    assert len(report["passed"]) == 15
    assert report["failed"] == []

    runs = report["validated_runs"]

    assert len(runs) == 75

    assert sum(
        run["mode"] == "validation"
        for run in runs
    ) == 60

    assert sum(
        run["mode"] == "final"
        for run in runs
    ) == 15

    assert sum(
        run["training_record_count"]
        for run in runs
    ) == 275120

    assert sum(
        run["evaluation_record_count"]
        for run in runs
    ) == 4500

    assert len(
        report["validated_aggregates"]
    ) == 15

    assert validator.validate_final_configuration_selection(
        runs
    ) == 3


def test_validator_cli_rejects_missing_results(tmp_path):

    project_root = Path(
        __file__
    ).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.validate_results",
            "--results-dir",
            str(tmp_path),
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1

    assert "Missing experiments" in (
        result.stdout + result.stderr
    )
