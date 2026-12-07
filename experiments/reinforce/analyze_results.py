"""Reproduce the REINFORCE analysis from the verified experiment artifacts."""

import argparse
import csv
import hashlib
import io
import json
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import ACTION_NAMES, GOAL_POSITION, MAX_STEPS, START_POSITION
from environment.gridworld import transition
from environment.maps import HAZARDS
from environment.state_encoder import decode_state, encode_state
from evaluation.evaluate import get_configuration_id
from evaluation.metrics import aggregate_runs, summarize_evaluation
from evaluation.plots import read_training_logs
from training.train import create_agent

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
VALIDATION = {
    "r_lr001_val_v1": 0.001,
    "r_lr005_val_v1": 0.005,
    "r_lr01_val_v1": 0.01,
    "r_lr02_val_v1": 0.02,
}
FINAL = "reinforce_final_v1"
SEEDS = (42, 43, 44, 45, 46)
WINDOW = 50
BLOCKS = {"early": (1, 500), "middle": (2251, 2750), "late": (4501, 5000)}
TRAIN_FIELDS = ("episode_reward", "success", "episode_steps", "policy_update_norm")
ACTIONS = tuple(ACTION_NAMES)
SEED_COLORS = ("#0072B2", "#D55E00", "#009E73", "#8C4F91", "#A36200")
SEED_MARKERS = ("o", "s", "^", "D", "X")
OUTPUTS = (
    RESULTS / "figures/final/reinforce_final_v1_analysis/reinforce_training_by_seed.png",
    RESULTS / "figures/final/reinforce_final_v1_analysis/reinforce_action_probabilities.png",
    RESULTS / "figures/validation/reinforce_lr_comparison/reinforce_validation_comparison.png",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def reject(value):
        raise ValueError(f"Invalid JSON number {value} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def indexed_path(entry, field):
    relative = Path(entry[field])
    path = (RESULTS / relative).resolve()
    require(not relative.is_absolute() and path.is_relative_to(RESULTS.resolve())
            and path.is_file(), f"Invalid indexed path: {entry[field]}")
    return path


def read_evaluation(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in ("seed", "episode", "steps", "batteries_collected", "hazard_encounters"):
            row[field] = int(row[field])
        for field in ("success", "terminated", "truncated"):
            row[field] = {"True": True, "False": False}[row[field]]
        row["total_reward"] = float(row["total_reward"])
    return rows


def read_batch(experiment_id, mode, rate):
    batch = RESULTS / "metrics" / mode / experiment_id
    episodes = 100 if mode == "final" else 50
    manifest = read_json(batch / "experiment_config.json")
    require(manifest == {
        "experiment_id": experiment_id, "mode": mode, "algorithms": ["reinforce"],
        "seeds": list(SEEDS), "training_episodes": 5000, "evaluation_episodes": episodes,
        "hyperparameters": {"reinforce": {"learning_rate": rate}}, "expected_runs": len(SEEDS),
    }, f"Unexpected settings in {batch}")
    completion = read_json(batch / "completion.json")
    require(completion == {
        "experiment_id": experiment_id, "status": "completed",
        "completed_runs": len(SEEDS), "expected_runs": len(SEEDS),
    }, f"Incomplete batch: {experiment_id}")
    entries = read_json(batch / "run_artifacts.json")
    require(tuple(entry["seed"] for entry in entries) == SEEDS, f"Invalid seeds in {batch}")
    runs = []
    for entry in entries:
        seed = entry["seed"]
        run_id = f"{experiment_id}_reinforce_seed{seed}"
        require(entry["run_id"] == run_id and entry["algorithm"] == "reinforce",
                f"Invalid indexed run ID: {entry['run_id']}")
        config = read_json(indexed_path(entry, "config_path"))
        require({
            "algorithm": "reinforce", "run_id": run_id, "seed": seed, "mode": mode,
            "gamma": 0.9, "max_steps": MAX_STEPS, "training_episodes": 5000,
            "render_mode": None, "hyperparameters": {"learning_rate": rate},
        }.items() <= config.items(), f"Unexpected run configuration: {run_id}")
        configuration_id = get_configuration_id(config)
        require(configuration_id == entry["configuration_id"], f"Config ID mismatch: {run_id}")
        model_path = indexed_path(entry, "model_path")
        checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()
        require(checksum == config["model_sha256"], f"Model hash mismatch: {model_path}")

        training = read_training_logs(indexed_path(entry, "training_log_path"))
        evaluation = read_evaluation(indexed_path(entry, "evaluation_log_path"))
        require(len(training) == 5000 and len(evaluation) == episodes,
                f"Invalid episode counts: {run_id}")
        summary = summarize_evaluation(evaluation, training_records=training,
                                       mode=mode, configuration_id=configuration_id)
        require((summary["seed"], summary["run_id"]) == (seed, run_id),
                f"Log identity mismatch: {run_id}")
        elapsed = config["training_time_seconds"]
        require(np.isfinite(elapsed) and elapsed >= summary["total_training_time_seconds"] > 0,
                f"Invalid training time: {run_id}")
        summary["total_training_time_seconds"] = elapsed
        with indexed_path(entry, "metrics_path").open(newline="", encoding="utf-8") as stream:
            saved = list(csv.DictReader(stream))
        require(saved == [{key: "" if value is None else str(value) for key, value in summary.items()}],
                f"Per-run metrics mismatch: {run_id}")
        require(all(isinstance(row["success"], bool) for row in training),
                f"Invalid training success flags: {run_id}")
        values = np.array([[row[field] for field in TRAIN_FIELDS] for row in training], dtype=float).T
        require(np.isfinite(values).all() and (values[3] >= 0).all()
                and ((values[2] >= 1) & (values[2] <= MAX_STEPS)).all(),
                f"Invalid training values: {run_id}")
        values[1] *= 100
        runs.append(dict(seed=seed, summary=summary, values=values, evaluation=evaluation,
                         config=config, model_path=model_path, checksum=checksum))

    aggregate = aggregate_runs(run["summary"] for run in runs)
    require([aggregate] == read_json(batch / "aggregate_metrics.json"),
            f"Aggregate metrics mismatch: {experiment_id}")
    return dict(id=experiment_id, rate=rate, runs=runs, aggregate=aggregate)


def moving_average(values):
    return np.convolve(values, np.full(WINDOW, 1 / WINDOW), mode="valid")


def training_summary(batch):
    runs = []
    for run in batch["runs"]:
        values = run["values"]
        blocks = {name: values[:, start - 1:end].mean(axis=1).tolist()
                  for name, (start, end) in BLOCKS.items()}
        late_curves = np.array([moving_average(series)[-500:] for series in values])
        above_90 = moving_average(values[1]) >= 90 - 1e-10
        sustained = int(np.flatnonzero(~above_90)[-1] + WINDOW + 1) if above_90[-1] and not above_90.all() else (
            WINDOW if above_90.all() else None
        )
        runs.append(dict(seed=run["seed"], blocks=blocks,
                         late_rolling_min=late_curves.min(axis=1).tolist(),
                         late_rolling_max=late_curves.max(axis=1).tolist(),
                         mean_update_norm=float(values[3].mean()),
                         late_peak_norm=float(values[3, -500:].max()),
                         sustained_90pct_episode=sustained))
    return {
        "columns": ["reward", "success_percent", "steps", "update_norm"],
        "episodes": BLOCKS,
        "runs": runs,
        "block_mean": {block: np.mean([run["blocks"][block] for run in runs], axis=0).tolist()
                       for block in BLOCKS},
        "block_sample_sd": {block: np.std([run["blocks"][block] for run in runs], axis=0, ddof=1).tolist()
                            for block in BLOCKS},
    }


def reachable_nonterminal_states(start):
    visited = {start}
    pending = deque([start])
    while pending:
        state = pending.popleft()
        if decode_state(state)[:2] != GOAL_POSITION:
            for action in ACTIONS:
                next_state, _, _ = transition(state, action)
                if next_state not in visited:
                    visited.add(next_state)
                    pending.append(next_state)
    return sorted(state for state in visited if decode_state(state)[:2] != GOAL_POSITION)


def trace_policy(agent, start):
    state = start
    seen = {}
    steps = []
    cycle = []
    for index in range(MAX_STEPS):
        if state in seen and not cycle:
            cycle = [step[0] for step in steps[seen[state]:]]
        seen.setdefault(state, index)
        action = agent.select_action(state, deterministic=True)
        next_state, reward, goal = transition(state, action)
        steps.append((state, action, next_state, reward))
        state = next_state
        if goal:
            break
    return dict(steps=steps, visited=list(seen), cycle=cycle, reached_goal=goal)


def policy_analysis(batch):
    start = encode_state(*START_POSITION, 0)
    states = reachable_nonterminal_states(start)
    require(len(states) == 304 and all(encode_state(*decode_state(state)) == state for state in states),
            "Unexpected reachable state space")
    agents, traces = {}, {}
    for run in batch["runs"]:
        seed = run["seed"]
        agent = create_agent("reinforce", seed=seed, hyperparameters=run["config"]["hyperparameters"])
        agent.load(run["model_path"])
        # This is the stable softmax used by stochastic training action selection.
        probabilities = np.stack([agent._softmax(agent.theta[state]) for state in states])
        require(np.isfinite(probabilities).all() and (probabilities >= 0).all()
                and np.allclose(probabilities.sum(axis=1), 1, atol=1e-12, rtol=0),
                f"Invalid probabilities for seed {seed}")
        trace = trace_policy(agent, start)
        steps = trace["steps"]
        goal = trace["reached_goal"]
        expected = (sum(step[3] for step in steps), len(steps), goal, goal, not goal,
                    decode_state(steps[-1][2])[2].bit_count(),
                    sum(decode_state(step[2])[:2] in HAZARDS for step in steps))
        fields = ("total_reward", "steps", "success", "terminated", "truncated",
                  "batteries_collected", "hazard_encounters")
        require(all(tuple(row[field] for field in fields) == expected for row in run["evaluation"]),
                f"Frozen trace disagrees with the evaluation log for seed {seed}")
        agents[seed], traces[seed] = agent, trace

    winner = traces[42]
    require(winner["reached_goal"] and all(traces[s]["cycle"] and not traces[s]["reached_goal"]
                                         for s in SEEDS[1:]), "Unexpected frozen policy outcomes")
    approaches = [state for state, _, target, _ in winner["steps"]
                  if decode_state(state)[2] != decode_state(target)[2]]
    main_cycle = traces[43]["cycle"]
    alternate_cycle = traces[44]["cycle"]
    selected = {
        start: "Start",
        approaches[0]: "First battery approach",
        main_cycle[0]: "First divergence",
        main_cycle[1]: "Cycle of seeds 43, 45, 46",
        alternate_cycle[0]: "Seed 44 cycle",
        alternate_cycle[1]: "Seed 44 cycle",
        approaches[1]: "Second battery approach",
        winner["steps"][-1][0]: "Goal approach",
    }
    require(len(selected) == 8 and set(selected) <= set(states), "Invalid decision-state selection")
    require(main_cycle == traces[45]["cycle"] == traces[46]["cycle"], "Unexpected cycle grouping")
    decision_states = []
    for state, role in selected.items():
        decision_states.append(dict(id=state, state=decode_state(state), role=role, policies=[
            dict(seed=seed, probabilities=agent._softmax(agent.theta[state]).tolist(),
                 greedy=agent.select_action(state, deterministic=True),
                 visited=state in traces[seed]["visited"]) for seed, agent in agents.items()
        ]))
    # The first repeated state and cycle suffice to describe each timeout path.
    for trace in traces.values():
        if trace["cycle"]:
            trace["steps"] = trace["steps"][:len(trace["visited"])]
    return dict(actions=ACTION_NAMES, reachable_nonterminal_states=len(states),
                states=decision_states, traces=traces)


def training_figure(batch):
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8), layout="constrained")
    for index, (axis, label) in enumerate(zip(axes, ("Reward per episode", "Success (%)", "Steps per episode"))):
        for run, color, marker in zip(batch["runs"], SEED_COLORS, SEED_MARKERS):
            curve = moving_average(run["values"][index])
            episodes = np.arange(WINDOW, curve.size + WINDOW)
            # Offset markers horizontally so coincident late traces remain identifiable.
            axis.plot(episodes, curve, color=color, linewidth=1.25, alpha=0.9,
                      marker=marker, markersize=4, markevery=(100 + 70 * (run["seed"] - SEEDS[0]), 750),
                      label=f"Seed {run['seed']}")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend(ncol=5, loc="lower right")
    axes[1].set_ylim(-4, 104)
    axes[2].set_ylim(8, 104)
    axes[2].set_xlabel("Training episode")
    axes[2].set_xlim(WINDOW, 5000)
    figure.suptitle("Final REINFORCE training by seed\nTrailing 50-episode mean")
    return figure


def probability_figure(policy):
    figure, axes = plt.subplots(2, 4, figsize=(15.2, 7.2), layout="constrained")
    figure.suptitle("Action probabilities in the five frozen REINFORCE policies\n"
                    "★ greedy action     × state not visited in that seed's greedy trace")
    for axis, item in zip(axes.flat, policy["states"]):
        values = np.array([row["probabilities"] for row in item["policies"]])
        heatmap = axis.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        row, col, mask = item["state"]
        axis.set_title(f"{item['role']}\nID {item['id']}  ({row}, {col}, {mask:03b})", fontsize=10)
        axis.set_xticks(ACTIONS, [ACTION_NAMES[action] for action in ACTIONS], fontsize=8)
        axis.set_yticks(range(len(SEEDS)), [
            f"{entry['seed']}{'' if entry['visited'] else ' ×'}" for entry in item["policies"]
        ])
        for i, entry in enumerate(item["policies"]):
            for j, value in enumerate(values[i]):
                star = "★ " if j == entry["greedy"] else ""
                label = "<0.1%" if 0 < value < 0.0005 else f"{value:.1%}"
                axis.text(j, i, f"{star}{label}", ha="center", va="center", fontsize=8,
                          color="white" if value > 0.55 else "#13202D")
    figure.colorbar(heatmap, ax=list(axes.flat), label="Softmax probability", shrink=0.78)
    figure.supxlabel("State labels use zero-based (row, column, battery mask). Rows show training seeds.")
    return figure


def validation_figure(batches, summaries):
    figure, axes = plt.subplots(1, 3, figsize=(13.4, 4.6), layout="constrained")
    indices = np.arange(len(batches))
    for axis, metric, ylabel in zip(
        axes[:2], ("mean_episode_reward", "success_rate_percent"), ("Evaluation reward per episode", "Success (%)")
    ):
        for index, (color, marker) in enumerate(zip(SEED_COLORS, SEED_MARKERS)):
            values = [batch["runs"][index]["summary"][metric] for batch in batches]
            axis.scatter(indices + (index - 2) * 0.13, values, color=color, marker=marker,
                         s=42, label=f"Seed {SEEDS[index]}", zorder=3)
        axis.set_ylabel(ylabel)
    axes[0].legend(ncol=2, loc="upper right", fontsize=8)
    axes[0].set_ylim(-110, 150)
    axes[1].set_ylim(-7, 107)
    for block, marker, color in zip(BLOCKS, ("o", "s", "^"), ("#0072B2", "#009E73", "#D55E00")):
        axes[2].plot(indices, [data["block_mean"][block][3] for data in summaries],
                     marker=marker, color=color, label=block.capitalize())
    axes[2].set_ylabel("Mean policy update norm")
    axes[2].legend(title="Training block", fontsize=8)
    for axis in axes:
        axis.set_xticks(indices, [f"{batch['rate']:g}" for batch in batches])
        axis.set_xlabel("Learning rate")
        axis.grid(axis="y", alpha=0.28)
    figure.suptitle("REINFORCE validation by learning rate\nSeed points offset within each rate to show ties")
    return figure


def write_figures(figures):
    encoded = []
    for figure in figures:
        with io.BytesIO() as buffer:
            figure.savefig(buffer, format="png", dpi=200, facecolor="white")
            encoded.append(buffer.getvalue())
        plt.close(figure)
    for path, content in zip(OUTPUTS, encoded):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-only", action="store_true", help="Print JSON without writing figures.")
    args = parser.parse_args()
    if not args.summary_only:
        for path in OUTPUTS:
            if path.exists():
                parser.error(f"Refusing to overwrite {path.relative_to(ROOT)}. Use --summary-only for verification.")

    validation = [read_batch(experiment_id, "validation", rate) for experiment_id, rate in VALIDATION.items()]
    final = read_batch(FINAL, "final", 0.005)
    policy = policy_analysis(final)
    validation_training = [training_summary(batch) for batch in validation]
    selected = validation[1]
    comparison = [
        dict(seed=run["seed"], identical_model_hash=run["checksum"] == reference["checksum"],
             identical_training_outcomes=np.array_equal(run["values"], reference["values"]))
        for run, reference in zip(final["runs"], selected["runs"])
    ]
    summary = {
        batch["id"]: dict(rate=batch["rate"], aggregate=batch["aggregate"],
                          evaluation_by_seed=[run["summary"] for run in batch["runs"]],
                          training=training)
        for batch, training in zip([*validation, final], [*validation_training, training_summary(final)])
    }
    summary["policy"] = policy
    summary["selected_validation_comparison"] = comparison
    payload = json.dumps(summary, indent=2, allow_nan=False)
    if not args.summary_only:
        write_figures((training_figure(final), probability_figure(policy),
                       validation_figure(validation, validation_training)))
    print(payload)


if __name__ == "__main__":
    main()
