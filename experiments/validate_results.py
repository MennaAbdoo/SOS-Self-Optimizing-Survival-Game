
"""Validate saved S.O.S. experiment artifacts without modifying them."""

import argparse
import json
from pathlib import Path
import csv
from math import isfinite, isclose

from evaluation.plots import read_training_logs

from evaluation.metrics import (
    summarize_evaluation,
    convergence_diagnostics,
    aggregate_runs,
)

from evaluation.evaluate import EVALUATION_LOG_FIELDS

from config import (
    NUM_STATES,
    NUM_ACTIONS,
    GAMMA,
    MAX_STEPS,
)

from training.train import get_result_paths

from evaluation.evaluate import (
    get_evaluation_paths,
    get_configuration_id,
    verify_model_integrity,
)

from config import (
    RESULTS_DIR,
    EXPERIMENT_SEEDS,
    TRAIN_EPISODES,
    VALIDATION_EPISODES,
    EVALUATION_EPISODES,
)

from experiments.run_experiments import (
    validate_experiment_inputs,
    flatten_aggregate,
)

from training.train import resolve_hyperparameters


EXPECTED_EXPERIMENTS = {
    "validation": {
        "pi_val_theta_1e4": "policy_iteration",
        "pi_val_theta_1e6": "policy_iteration",
        "pi_val_theta_1e8": "policy_iteration",

        "q_base_val_v1": "q_learning",
        "q_decay0990_val_v1": "q_learning",
        "q_decay0998_val_v1": "q_learning",
        "q_lr005_val_v1": "q_learning",
        "q_lr02_val_v1": "q_learning",

        "r_lr001_val_v1": "reinforce",
        "r_lr005_val_v1": "reinforce",
        "r_lr01_val_v1": "reinforce",
        "r_lr02_val_v1": "reinforce",
    },

    "final": {
        "pi_final_v1": "policy_iteration",
        "q_learning_unified_final_v1": "q_learning",
        "reinforce_final_v1": "reinforce",
    },
}

def require(condition, message):
    """Raise an explicit validation error."""

    if not condition:
        raise ValueError(message)


def read_json(path):
    """Read a saved JSON artifact."""

    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def discover_experiments(results_dir=RESULTS_DIR):
    """Discover validation and final experiment manifests."""

    root = Path(results_dir)

    experiments = []

    for mode in ("validation", "final"):

        mode_dir = root / "metrics" / mode

        for path in sorted(
            mode_dir.glob("*/experiment_config.json")
        ):
            experiments.append(path.parent)

    return experiments


def validate_manifest(experiment_dir):
    """Validate the experiment manifest and completion record."""

    experiment_dir = Path(experiment_dir)

    manifest = read_json(
        experiment_dir / "experiment_config.json"
    )

    completion = read_json(
        experiment_dir / "completion.json"
    )

    experiment_id = manifest["experiment_id"]
    mode = manifest["mode"]
    algorithms = manifest["algorithms"]
    seeds = manifest["seeds"]

    require(
        experiment_id == experiment_dir.name,
        "Experiment ID does not match its directory.",
    )

    require(
        mode == experiment_dir.parent.name,
        "Experiment mode does not match its directory.",
    )

    validate_experiment_inputs(
        algorithms,
        seeds,
        mode,
        manifest["training_episodes"],
        manifest["evaluation_episodes"],
    )

    require(
        tuple(seeds) == tuple(EXPERIMENT_SEEDS),
        "Unexpected experiment seeds.",
    )

    require(
        manifest["training_episodes"] == TRAIN_EPISODES,
        "Unexpected training budget.",
    )

    expected_episodes = (
        VALIDATION_EPISODES
        if mode == "validation"
        else EVALUATION_EPISODES
    )

    require(
        manifest["evaluation_episodes"] == expected_episodes,
        "Unexpected evaluation episode count.",
    )

    parameters = manifest["hyperparameters"]

    require(
        set(parameters) == set(algorithms),
        "Unexpected hyperparameter groups.",
    )

    for algorithm in algorithms:

        resolved = resolve_hyperparameters(
            algorithm,
            parameters[algorithm],
        )

        require(
            parameters[algorithm] == resolved,
            f"Incomplete hyperparameters: {algorithm}",
        )

    expected_runs = len(algorithms) * len(seeds)

    require(
        manifest["expected_runs"] == expected_runs,
        "Incorrect expected run count.",
    )

    require(
        completion["experiment_id"] == experiment_id,
        "Completion experiment ID mismatch.",
    )

    require(
        completion["status"] == "completed",
        "Experiment is not completed.",
    )

    require(
        completion["completed_runs"] == expected_runs,
        "Incomplete experiment runs.",
    )

    require(
        completion["expected_runs"] == expected_runs,
        "Completion expected run count mismatch.",
    )

    return manifest


def resolve_artifact_path(results_dir, relative_path):
    """Resolve an artifact path safely inside the results directory."""

    require(
        isinstance(relative_path, str) and bool(relative_path),
        "Invalid artifact path.",
    )

    root = Path(results_dir).resolve()

    normalized = relative_path.replace("\\", "/")

    require(
        not Path(normalized).is_absolute()
        and ":" not in normalized,
        "Artifact path must be relative.",
    )

    path = (root / normalized).resolve()

    require(
        path.is_relative_to(root),
        f"Artifact path escapes results directory: {relative_path}",
    )

    require(
        path.is_file(),
        f"Missing artifact: {relative_path}",
    )

    require(
        path.stat().st_size > 0,
        f"Empty artifact: {relative_path}",
    )

    return path


def validate_run_artifact(
    artifact,
    manifest,
    results_dir=RESULTS_DIR,
):
    """Validate one run's files and configuration."""

    algorithm = artifact["algorithm"]
    seed = artifact["seed"]
    run_id = artifact["run_id"]

    mode = manifest["mode"]
    experiment_id = manifest["experiment_id"]

    require(
        algorithm in manifest["algorithms"],
        f"Unexpected algorithm: {algorithm}",
    )

    require(
        type(seed) is int and seed in manifest["seeds"],
        f"Unexpected seed: {seed}",
    )

    expected_run_id = (
        f"{experiment_id}_{algorithm}_seed{seed}"
    )

    require(
        run_id == expected_run_id,
        f"Invalid run ID: {run_id}",
    )

    training_paths = get_result_paths(
        algorithm,
        seed,
        mode,
        run_id,
        results_dir,
    )

    evaluation_paths = get_evaluation_paths(
        algorithm,
        seed,
        mode,
        run_id,
        results_dir,
    )

    expected_paths = {
        "model_path": training_paths["model"],
        "training_log_path": training_paths["training_log"],
        "config_path": training_paths["config"],
        "evaluation_log_path": evaluation_paths["evaluation_log"],
        "metrics_path": evaluation_paths["metrics"],
    }

    resolved_paths = {}

    for field, expected_path in expected_paths.items():

        actual_path = resolve_artifact_path(
            results_dir,
            artifact[field],
        )

        require(
            actual_path == expected_path.resolve(),
            f"Incorrect {field} for {run_id}",
        )

        resolved_paths[field] = actual_path

    configuration = read_json(
        resolved_paths["config_path"]
    )

    expected_configuration = {
        "algorithm": algorithm,
        "seed": seed,
        "run_id": run_id,
        "mode": mode,
        "n_states": NUM_STATES,
        "n_actions": NUM_ACTIONS,
        "gamma": GAMMA,
        "max_steps": MAX_STEPS,
        "render_mode": None,
        "hyperparameters": manifest["hyperparameters"][algorithm],
        "training_episodes": (
            None
            if algorithm == "policy_iteration"
            else manifest["training_episodes"]
        ),
    }

    for field, expected_value in expected_configuration.items():

        require(
            field in configuration,
            f"Missing configuration field: {field}",
        )

        require(
            configuration[field] == expected_value,
            f"Configuration mismatch for {run_id}: {field}",
        )

    configuration_id = get_configuration_id(
        configuration
    )

    require(
        artifact["configuration_id"] == configuration_id,
        f"Configuration ID mismatch: {run_id}",
    )

    # Verify the saved model against its recorded SHA-256.
    require(
        bool(configuration.get("model_sha256")),
        f"Missing model SHA-256: {run_id}",
    )

    verify_model_integrity(
        resolved_paths["model_path"],
        configuration["model_sha256"],
        required=True,
    )

    return {
        "algorithm": algorithm,
        "seed": seed,
        "run_id": run_id,
        "mode": mode,
        "configuration_id": configuration_id,
        "configuration": configuration,
        "paths": resolved_paths,
    }


def validate_experiment_artifacts(
    experiment_dir,
    manifest,
    results_dir=RESULTS_DIR,
):
    """Validate every expected run in one experiment."""

    experiment_dir = Path(experiment_dir)

    artifacts = read_json(
        experiment_dir / "run_artifacts.json"
    )

    require(
        isinstance(artifacts, list),
        "Run artifacts must be a list.",
    )

    require(
        len(artifacts) == manifest["expected_runs"],
        "Incorrect number of run artifacts.",
    )

    expected_pairs = {
        (algorithm, seed)
        for algorithm in manifest["algorithms"]
        for seed in manifest["seeds"]
    }

    observed_pairs = set()
    observed_run_ids = set()

    validated_runs = []

    for artifact in artifacts:

        validated = validate_run_artifact(
            artifact,
            manifest,
            results_dir,
        )

        pair = (
            validated["algorithm"],
            validated["seed"],
        )

        run_id = validated["run_id"]

        require(
            pair not in observed_pairs,
            f"Duplicate algorithm and seed: {pair}",
        )

        require(
            run_id not in observed_run_ids,
            f"Duplicate run ID: {run_id}",
        )

        observed_pairs.add(pair)
        observed_run_ids.add(run_id)

        log_validation = validate_raw_logs(
            validated,
            manifest,
        )

        validated.update(log_validation)

        validate_run_metrics(validated)

        validated_runs.append(validated)

    require(
        observed_pairs == expected_pairs,
        "Missing or unexpected algorithm/seed combinations.",
    )

    validate_experiment_run_summaries(
        experiment_dir,
        validated_runs,
    )

    return validated_runs


def parse_boolean(value):
    """Parse a Boolean value from a saved CSV file."""

    require(
        value in ("True", "False"),
        f"Invalid Boolean value: {value}",
    )

    return value == "True"


def read_evaluation_logs(path):
    """Read evaluation CSV records using their original types."""

    records = []

    integer_fields = {
        "seed",
        "episode",
        "steps",
        "batteries_collected",
        "hazard_encounters",
    }

    boolean_fields = {
        "success",
        "terminated",
        "truncated",
    }

    with Path(path).open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        require(
            tuple(reader.fieldnames or ())
            == EVALUATION_LOG_FIELDS,
            f"Invalid evaluation CSV header: {path}",
        )

        for row in reader:

            require(
                None not in row
                and all(value is not None for value in row.values()),
                f"Malformed evaluation CSV row: {path}",
            )

            record = {}

            for field, value in row.items():

                if field in integer_fields:
                    record[field] = int(value)

                elif field in boolean_fields:
                    record[field] = parse_boolean(value)

                elif field == "total_reward":
                    record[field] = float(value)

                else:
                    record[field] = value

            records.append(record)

    require(
        bool(records),
        f"Empty evaluation logs: {path}",
    )

    return records


def validate_log_identity(records, run):
    """Ensure every log record belongs to the expected run."""

    for record in records:

        for field in ("algorithm", "seed", "run_id"):

            require(
                record[field] == run[field],
                f"Log identity mismatch: "
                f"{run['run_id']} / {field}",
            )


def validate_training_records(records, run, manifest):
    """Validate training progress and algorithm diagnostics."""

    algorithm = run["algorithm"]
    run_id = run["run_id"]

    require(
        bool(records),
        f"Empty training logs: {run_id}",
    )

    validate_log_identity(records, run)

    expected_unit = (
        "iteration"
        if algorithm == "policy_iteration"
        else "episode"
    )

    parameters = run["configuration"]["hyperparameters"]

    if algorithm == "policy_iteration":

        max_iterations = parameters["max_policy_iterations"]

        require(
            1 <= len(records) <= max_iterations,
            f"Invalid policy iteration count: {run_id}",
        )

        require(
            records[-1]["policy_stable"] is True
            or len(records) == max_iterations,
            f"Policy iteration stopped prematurely: {run_id}",
        )

    else:

        require(
            len(records) == manifest["training_episodes"],
            f"Incorrect training episode count: {run_id}",
        )

    previous_time = 0.0

    for index, record in enumerate(records, start=1):

        require(
            record["progress_unit"] == expected_unit,
            f"Invalid progress unit: {run_id}",
        )

        require(
            record["progress_index"] == index,
            f"Invalid progress index: {run_id}",
        )

        require(
            record["episode_reward"] is not None
            and isfinite(record["episode_reward"]),
            f"Invalid training reward: {run_id}",
        )

        require(
            type(record["episode_steps"]) is int
            and 1 <= record["episode_steps"] <= MAX_STEPS,
            f"Invalid training steps: {run_id}",
        )

        require(
            type(record["success"]) is bool,
            f"Invalid training success flag: {run_id}",
        )

        elapsed = record["training_time_seconds"]

        require(
            elapsed is not None
            and isfinite(elapsed)
            and elapsed >= previous_time,
            f"Invalid cumulative training time: {run_id}",
        )

        previous_time = elapsed

        if algorithm == "policy_iteration":

            sweeps = record["evaluation_sweeps"]

            require(
                type(sweeps) is int
                and 1 <= sweeps <= parameters["max_eval_sweeps"],
                f"Invalid evaluation sweeps: {run_id}",
            )

            require(
                type(record["policy_stable"]) is bool,
                f"Invalid policy stability flag: {run_id}",
            )

            require(
                not record["policy_stable"]
                or index == len(records),
                f"Training continued after policy stability: {run_id}",
            )

            diagnostic_fields = ("convergence_delta",)

        elif algorithm == "q_learning":

            epsilon = record["epsilon"]

            require(
                epsilon is not None
                and isfinite(epsilon)
                and parameters["epsilon_min"] <= epsilon <= 1.0,
                f"Invalid epsilon: {run_id}",
            )

            diagnostic_fields = ("mean_abs_td_error",)

        else:

            diagnostic_fields = ("policy_update_norm",)

        for field in diagnostic_fields:

            value = record[field]

            require(
                value is not None
                and isfinite(value)
                and value >= 0,
                f"Invalid diagnostic {field}: {run_id}",
            )

    convergence_diagnostics(records)

    total_time = run["configuration"]["training_time_seconds"]

    require(
        type(total_time) in (int, float)
        and isfinite(total_time)
        and total_time >= 0,
        f"Invalid total training time: {run_id}",
    )

    require(
        total_time + 1e-9 >= previous_time,
        f"Total training time is below logged time: {run_id}",
    )


def validate_raw_logs(run, manifest):
    """Validate one run's training and evaluation logs."""

    training_records = read_training_logs(
        run["paths"]["training_log_path"]
    )

    evaluation_records = read_evaluation_logs(
        run["paths"]["evaluation_log_path"]
    )

    validate_training_records(
        training_records,
        run,
        manifest,
    )

    validate_log_identity(
        evaluation_records,
        run,
    )

    require(
        len(evaluation_records)
        == manifest["evaluation_episodes"],
        f"Incorrect evaluation episode count: {run['run_id']}",
    )

    for index, record in enumerate(
        evaluation_records,
        start=1,
    ):

        require(
            record["episode"] == index,
            f"Invalid evaluation episode order: {run['run_id']}",
        )

    # Reuse the shared metric implementation to validate
    # evaluation records and training metadata.
    summary = summarize_evaluation(
        evaluation_records,
        training_records=training_records,
        mode=run["mode"],
        configuration_id=run["configuration_id"],
    )

    # Match the unified evaluation pipeline's external timing.
    summary["total_training_time_seconds"] = float(
        run["configuration"]["training_time_seconds"]
    )

    return {
        "training_record_count": len(training_records),
        "evaluation_record_count": len(evaluation_records),
        "recalculated_metrics": summary,
    }


def read_csv_records(path):
    """Read saved CSV records with strict structure validation."""

    with Path(path).open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        fields = reader.fieldnames or []

        require(
            bool(fields)
            and len(fields) == len(set(fields))
            and all(fields),
            f"Invalid CSV header: {path}",
        )

        records = []

        for row in reader:

            require(
                None not in row
                and all(
                    value is not None
                    for value in row.values()
                ),
                f"Malformed CSV row: {path}",
            )

            records.append(row)

    require(
        bool(records),
        f"Empty CSV records: {path}",
    )

    return records


def metric_values_match(actual, expected):
    """Compare saved CSV values with recalculated metrics."""

    if expected is None:
        return actual == ""

    if type(expected) is bool:
        return actual == str(expected)

    if type(expected) is int:

        try:
            return int(actual) == expected

        except (ValueError, TypeError):
            return False

    if type(expected) is float:

        try:
            actual_number = float(actual)

        except (ValueError, TypeError):
            return False

        return (
            isfinite(actual_number)
            and isfinite(expected)
            and isclose(
                actual_number,
                expected,
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
        )

    return actual == expected


def compare_metric_records(saved, recalculated, context):
    """Verify all fields in a saved metric record."""

    require(
        set(saved) == set(recalculated),
        f"Metric fields mismatch: {context}",
    )

    for field, expected_value in recalculated.items():

        actual_value = saved[field]

        require(
            metric_values_match(
                actual_value,
                expected_value,
            ),
            f"Metric mismatch: {context} / {field}. "
            f"Saved={actual_value!r}, "
            f"Recalculated={expected_value!r}",
        )


def validate_run_metrics(run):
    """Compare saved run metrics against raw-log calculations."""

    path = run["paths"]["metrics_path"]

    saved_records = read_csv_records(path)

    require(
        len(saved_records) == 1,
        f"Expected one metrics record: {run['run_id']}",
    )

    compare_metric_records(
        saved_records[0],
        run["recalculated_metrics"],
        run["run_id"],
    )


def validate_experiment_run_summaries(
    experiment_dir,
    validated_runs,
):
    """Verify the experiment-level run summaries CSV."""

    path = Path(experiment_dir) / "run_summaries.csv"

    saved_records = read_csv_records(path)

    require(
        len(saved_records) == len(validated_runs),
        f"Incorrect run summary count: {experiment_dir}",
    )

    expected_records = {
        run["run_id"]: run["recalculated_metrics"]
        for run in validated_runs
    }

    observed_ids = set()

    for saved in saved_records:

        run_id = saved["run_id"]

        require(
            run_id in expected_records,
            f"Unexpected run summary: {run_id}",
        )

        require(
            run_id not in observed_ids,
            f"Duplicate run summary: {run_id}",
        )

        compare_metric_records(
            saved,
            expected_records[run_id],
            f"Experiment summary / {run_id}",
        )

        observed_ids.add(run_id)

    require(
        observed_ids == set(expected_records),
        f"Missing run summaries: {experiment_dir}",
    )


def compare_json_values(saved, expected, context):
    """Recursively compare saved JSON with recalculated values."""

    if isinstance(expected, dict):

        require(
            isinstance(saved, dict),
            f"Expected JSON object: {context}",
        )

        require(
            set(saved) == set(expected),
            f"JSON fields mismatch: {context}",
        )

        for field, value in expected.items():

            compare_json_values(
                saved[field],
                value,
                f"{context} / {field}",
            )

        return

    if isinstance(expected, list):

        require(
            isinstance(saved, list)
            and len(saved) == len(expected),
            f"JSON list mismatch: {context}",
        )

        for index, (actual, value) in enumerate(
            zip(saved, expected)
        ):

            compare_json_values(
                actual,
                value,
                f"{context} / {index}",
            )

        return

    if type(expected) in (int, float):

        require(
            type(saved) in (int, float)
            and isfinite(saved)
            and isfinite(expected)
            and isclose(
                saved,
                expected,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ),
            f"Numeric mismatch: {context}. "
            f"Saved={saved!r}, Expected={expected!r}",
        )

        return

    require(
        type(saved) is type(expected)
        and saved == expected,
        f"JSON value mismatch: {context}. "
        f"Saved={saved!r}, Expected={expected!r}",
    )


def recalculate_experiment_aggregates(
    validated_runs,
    manifest,
):
    """Recalculate aggregate metrics from verified run summaries."""

    aggregates = []

    for algorithm in manifest["algorithms"]:

        summaries = [
            run["recalculated_metrics"]
            for run in validated_runs
            if run["algorithm"] == algorithm
        ]

        require(
            len(summaries) == len(manifest["seeds"]),
            f"Incomplete runs for aggregation: {algorithm}",
        )

        aggregate = aggregate_runs(summaries)

        require(
            aggregate is not None,
            f"Empty aggregate metrics: {algorithm}",
        )

        require(
            aggregate["run_count"] == len(manifest["seeds"]),
            f"Incorrect aggregate run count: {algorithm}",
        )

        aggregates.append(aggregate)

    return aggregates


def validate_aggregate_json(
    experiment_dir,
    recalculated_aggregates,
):
    """Verify the saved aggregate metrics JSON."""

    path = (
        Path(experiment_dir)
        / "aggregate_metrics.json"
    )

    saved_aggregates = read_json(path)

    require(
        isinstance(saved_aggregates, list),
        f"Invalid aggregate JSON structure: {path}",
    )

    require(
        len(saved_aggregates)
        == len(recalculated_aggregates),
        f"Incorrect aggregate count: {path}",
    )

    expected_by_algorithm = {
        aggregate["algorithm"]: aggregate
        for aggregate in recalculated_aggregates
    }

    observed_algorithms = set()

    for saved in saved_aggregates:

        algorithm = saved["algorithm"]

        require(
            algorithm in expected_by_algorithm,
            f"Unexpected aggregate algorithm: {algorithm}",
        )

        require(
            algorithm not in observed_algorithms,
            f"Duplicate aggregate algorithm: {algorithm}",
        )

        compare_json_values(
            saved,
            expected_by_algorithm[algorithm],
            f"{experiment_dir.name} / {algorithm}",
        )

        observed_algorithms.add(algorithm)

    require(
        observed_algorithms == set(expected_by_algorithm),
        f"Missing aggregate algorithms: {path}",
    )


def validate_comparative_metrics(
    experiment_dir,
    recalculated_aggregates,
):
    """Verify the saved comparative metrics CSV."""

    path = (
        Path(experiment_dir)
        / "comparative_metrics.csv"
    )

    saved_records = read_csv_records(path)

    expected_records = {
        aggregate["algorithm"]: flatten_aggregate(aggregate)
        for aggregate in recalculated_aggregates
    }

    require(
        len(saved_records) == len(expected_records),
        f"Incorrect comparative metrics count: {path}",
    )

    observed_algorithms = set()

    for saved in saved_records:

        algorithm = saved["algorithm"]

        require(
            algorithm in expected_records,
            f"Unexpected comparative algorithm: {algorithm}",
        )

        require(
            algorithm not in observed_algorithms,
            f"Duplicate comparative algorithm: {algorithm}",
        )

        compare_metric_records(
            saved,
            expected_records[algorithm],
            f"Comparative metrics / "
            f"{experiment_dir.name} / {algorithm}",
        )

        observed_algorithms.add(algorithm)

    require(
        observed_algorithms == set(expected_records),
        f"Missing comparative metrics: {path}",
    )


def validate_experiment_aggregates(
    experiment_dir,
    validated_runs,
    manifest,
):
    """Recalculate and verify all experiment aggregate metrics."""

    experiment_dir = Path(experiment_dir)

    aggregates = recalculate_experiment_aggregates(
        validated_runs,
        manifest,
    )

    validate_aggregate_json(
        experiment_dir,
        aggregates,
    )

    validate_comparative_metrics(
        experiment_dir,
        aggregates,
    )

    return aggregates


def validate_experiment_inventory(experiment_dirs):
    """Ensure all expected project experiments are present."""

    expected = {
        (mode, experiment_id)
        for mode, experiments in EXPECTED_EXPERIMENTS.items()
        for experiment_id in experiments
    }

    observed = {
        (path.parent.name, path.name)
        for path in experiment_dirs
    }

    missing = expected - observed
    unexpected = observed - expected

    require(
        not missing,
        f"Missing experiments: {sorted(missing)}",
    )

    require(
        not unexpected,
        f"Unexpected experiments: {sorted(unexpected)}",
    )


def validate_experiment_assignment(manifest):
    """Verify that each experiment belongs to its expected algorithm."""

    mode = manifest["mode"]
    experiment_id = manifest["experiment_id"]

    expected_algorithm = EXPECTED_EXPERIMENTS[
        mode
    ][experiment_id]

    require(
        manifest["algorithms"] == [expected_algorithm],
        f"Incorrect algorithm assignment: {experiment_id}",
    )


def validate_final_configuration_selection(validated_runs):
    """Ensure final configurations were included in validation."""

    validation_configurations = {
        (
            run["algorithm"],
            run["configuration_id"],
        )
        for run in validated_runs
        if run["mode"] == "validation"
    }

    final_configurations = {
        (
            run["algorithm"],
            run["configuration_id"],
        )
        for run in validated_runs
        if run["mode"] == "final"
    }

    expected_algorithms = set(
        EXPECTED_EXPERIMENTS["final"].values()
    )

    observed_algorithms = {
        algorithm
        for algorithm, _ in final_configurations
    }

    require(
        observed_algorithms == expected_algorithms,
        "Incomplete final algorithm coverage.",
    )

    require(
        len(final_configurations) == len(expected_algorithms),
        "Expected one frozen configuration per algorithm.",
    )

    for algorithm, configuration_id in final_configurations:

        require(
            (algorithm, configuration_id)
            in validation_configurations,
            f"Final configuration was not validated: {algorithm}",
        )

    return len(final_configurations)


def validate_dataset_completeness(validated_runs):
    """Verify the complete project run and episode inventory."""

    expected_validation_runs = (
        len(EXPECTED_EXPERIMENTS["validation"])
        * len(EXPERIMENT_SEEDS)
    )

    expected_final_runs = (
        len(EXPECTED_EXPERIMENTS["final"])
        * len(EXPERIMENT_SEEDS)
    )

    validation_runs = [
        run for run in validated_runs
        if run["mode"] == "validation"
    ]

    final_runs = [
        run for run in validated_runs
        if run["mode"] == "final"
    ]

    require(
        len(validation_runs) == expected_validation_runs,
        "Incomplete validation runs.",
    )

    require(
        len(final_runs) == expected_final_runs,
        "Incomplete final runs.",
    )

    run_ids = [
        run["run_id"]
        for run in validated_runs
    ]

    require(
        len(run_ids) == len(set(run_ids)),
        "Duplicate run IDs across experiments.",
    )

    expected_evaluation_episodes = (
        expected_validation_runs * VALIDATION_EPISODES
        + expected_final_runs * EVALUATION_EPISODES
    )

    observed_evaluation_episodes = sum(
        run["evaluation_record_count"]
        for run in validated_runs
    )

    require(
        observed_evaluation_episodes
        == expected_evaluation_episodes,
        "Incomplete evaluation episode inventory.",
    )

def validate_all_manifests(results_dir=RESULTS_DIR):
    """Validate experiment manifests and run artifacts."""

    experiments = discover_experiments(results_dir)
    validate_experiment_inventory(experiments)

    require(
        bool(experiments),
        "No experiments were found.",
    )

    passed = []
    failed = []
    validated_runs = []
    validated_aggregates = []

    for experiment_dir in experiments:

        try:
            manifest = validate_manifest(
                experiment_dir
            )
            validate_experiment_assignment(manifest)

            runs = validate_experiment_artifacts(
                experiment_dir,
                manifest,
                results_dir,
            )

            aggregates = validate_experiment_aggregates(
                experiment_dir,
                runs,
                manifest,
            )

            passed.append(manifest)
            validated_runs.extend(runs)

            validated_aggregates.extend(
                aggregates
            )

            print(
                f"[PASS] {manifest['mode']} / "
                f"{manifest['experiment_id']} "
                f"({len(runs)} runs, all metrics verified)"
            )

        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
        ) as error:

            failed.append(
                {
                    "experiment": experiment_dir.name,
                    "error": str(error),
                }
            )

            print(
                f"[FAIL] {experiment_dir.name}: {error}"
            )
    verified_final_configurations = 0

    if not failed:

        validate_dataset_completeness(
            validated_runs
        )

        verified_final_configurations = (
            validate_final_configuration_selection(
                validated_runs
            )
        )
    validation_runs = sum(
        run["mode"] == "validation"
        for run in validated_runs
    )

    final_runs = sum(
        run["mode"] == "final"
        for run in validated_runs
    )

    print("\nResults Validation Summary")
    print("-" * 40)
    print(f"Total experiments: {len(experiments)}")
    print(f"Passed experiments: {len(passed)}")
    print(f"Failed experiments: {len(failed)}")
    print(f"Validated runs: {len(validated_runs)}")
    print(f"Validation runs: {validation_runs}")
    print(f"Final runs: {final_runs}")
    print(f"Verified model hashes: {len(validated_runs)}")
    print(f"Verified training logs: {len(validated_runs)}")
    print(f"Verified evaluation logs: {len(validated_runs)}")

    training_records = sum(
        run["training_record_count"]
        for run in validated_runs
    )

    evaluation_records = sum(
        run["evaluation_record_count"]
        for run in validated_runs
    )

    print(f"Total training records: {training_records}")
    print(f"Total evaluation episodes: {evaluation_records}")
    print(f"Verified run metrics: {len(validated_runs)}")

    print(
        f"Verified experiment run summaries: {len(passed)}"
    )
    print(
        f"Verified aggregate metrics: "
        f"{len(validated_aggregates)}"
    )

    print(
        f"Verified comparative metrics files: "
        f"{len(passed)}"
    )
    print(
        f"Verified final configuration selections: "
        f"{verified_final_configurations}"
    )

    print(
        "Dataset completeness: "
        + ("PASSED" if not failed else "FAILED")
    )
    return {
        "total": len(experiments),
        "passed": passed,
        "failed": failed,
        "validated_runs": validated_runs,
        "validated_aggregates": validated_aggregates,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Validate saved experiment results."
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
    )

    args = parser.parse_args()

    try:
        report = validate_all_manifests(args.results_dir)

    except (ValueError, OSError) as error:
        parser.exit(1, f"Validation error: {error}\n")

    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
