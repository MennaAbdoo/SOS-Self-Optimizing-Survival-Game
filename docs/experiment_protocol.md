# S.O.S. Experimental Protocol

## 1. Objective

This protocol defines a unified, reproducible, and fair experimental
framework for comparing three reinforcement learning algorithms:

- Policy Iteration (Dynamic Programming)
- Q-Learning (Temporal-Difference Learning)
- REINFORCE (Policy Gradient)

All algorithms must operate under the same environment rules,
reward structure, state representation, and evaluation conditions.

## 2. Shared Experimental Settings

| Parameter | Value |
|---|---|
| Grid size | 7 x 7 |
| Number of states | 392 |
| Number of actions | 4 |
| Discount factor (gamma) | 0.9 |
| Independent runs | 5 |
| Random seeds | 42, 43, 44, 45, 46 |
| Training episodes | 5000 |
| Validation episodes per run | 50 |
| Final evaluation episodes per run | 100 |
| Maximum steps per episode | 100 |
| Rendering during experiments | Disabled |

Shared settings must be imported from `config.py`.
Environment rules and reward definitions must not be modified
by the experiment pipeline.

## 3. Training Protocol

Each independent run must:

1. Initialize a new agent using the designated random seed.
2. Create a separate headless training environment.
3. Train the agent using its agreed hyperparameters.
4. Measure total training time in seconds.
5. Save the trained model and training logs.
6. Record the complete experiment configuration.
7. Close the training environment.

Training time must exclude rendering, evaluation, plotting,
and model serialization.

### 3.1 Policy Iteration

Policy Iteration uses the explicit transition model of the
underlying MDP.

Training continues until policy convergence or the configured
iteration limit is reached.

Policy evaluation tolerance and iteration limits must follow
the agreed algorithm configuration.

Progress is measured using policy iterations and evaluation sweeps,
rather than training episodes.

### 3.2 Q-Learning

Q-Learning learns through direct environment interactions.

The default training budget is 5000 episodes per independent run.

Training uses epsilon-greedy action selection.
Epsilon decays once after each training episode.

The learning rate and exploration parameters are selected
during validation and frozen before final evaluation.

### 3.3 REINFORCE

REINFORCE learns through sampled episode trajectories.

The default training budget is 5000 episodes per independent run.

Training uses stochastic action selection from the learned
Softmax policy.

Policy parameters are updated using collected episode returns.
The learning rate is selected during validation and frozen
before final evaluation.

## 4. Validation Protocol

Validation experiments are used exclusively for hyperparameter
selection.

Each candidate configuration must be trained using the five
predefined experiment seeds and evaluated for 50 episodes per run.

Validation must use:

- A separate evaluation environment.
- Deterministic action selection.
- No learning or parameter updates.
- The shared environment and reward definitions.
- Separate validation result directories.

Algorithm owners are responsible for selecting and documenting
their final hyperparameters.

Selected configurations must be frozen before final experiments.

## 5. Final Evaluation Protocol

Each algorithm must be evaluated using its frozen configuration
across the five predefined experiment seeds.

Each trained model must be evaluated for 100 episodes, producing
500 final evaluation episodes per algorithm.

Evaluation must:

- Use a separate headless environment.
- Use deterministic action selection.
- Disable all learning and parameter updates.
- Respect the maximum episode length.
- Stop each episode on termination or truncation.
- Record episode-level performance metrics.

Final evaluation results must not be used for hyperparameter
selection.

Because the environment and deterministic policies may produce
identical trajectories, repeated evaluation episodes must not
be interpreted as independent training runs.

## 6. Performance Metrics

The experiment pipeline must use the shared implementations
in `evaluation/metrics.py`.

The comparative evaluation includes:

- Average undiscounted episode reward.
- Success rate.
- Average episode length.
- Average batteries collected.
- Average hazard encounters.
- Total training time.
- Performance variability across independent runs.
- Algorithm-specific convergence indicators.

Non-applicable metrics must be represented as null values,
rather than misleading numerical zeros.

Results must be aggregated across independent runs using
the mean and sample standard deviation.

## 7. Comparative Visualization

The comparative visualization pipeline must generate figures
and tables using recorded experimental results.

Required comparisons include:

- Average evaluation reward.
- Success rate.
- Average episode length.
- Battery collection.
- Hazard encounters.
- Training time.
- Performance variability.
- Learning and convergence behavior.

Policy Iteration convergence plots must remain separate from
episode-based learning curves.

All figures must include descriptive titles, axis labels,
legends where applicable, and appropriate units.

## 8. Result Organization

Validation and final experiment artifacts must be stored
separately.


```text
results/
├── models/
│   ├── validation/
│   └── final/
├── training_logs/
│   ├── validation/
│   └── final/
├── evaluation_logs/
│   ├── validation/
│   └── final/
├── metrics/
│   ├── validation/
│   └── final/
└── figures/
    ├── validation/
    └── final/
```

Each experiment must use a unique run identifier.

Artifacts must include:

- Trained models in NPZ format.
- Training logs in CSV format.
- Evaluation logs in CSV format.
- Metric summaries.
- Experiment configurations in JSON format.
- Comparative figures.

Existing experiment results must not be silently overwritten.

## 9. Reproducibility

To ensure reproducibility:

- Use the predefined experiment seeds.
- Initialize the agent RNG once per independent run.
- Create a fresh agent for each training run.
- Record all hyperparameters and experiment settings.
- Record the software environment and source-code version.
- Keep validation and final evaluation results separate.
- Use the same metric definitions for all algorithms.
- Preserve the original experiment artifacts.

Training and evaluation must run without graphical rendering.

## 10. Demonstration Protocol

Graphical demonstrations must be executed separately from
training and performance evaluation.

Demonstrations must load a trained model and execute its
deterministic policy using the shared renderer.

Closing the visualization window must stop the demonstration
without changing the environment termination flags or the
learned model parameters.

## 11. Integration and Testing

The integration pipeline must be tested using mock agents
and the real algorithm implementations.

Tests must verify:

- Agent initialization and training.
- Model saving and loading.
- Deterministic evaluation.
- Absence of learning updates during evaluation.
- Correct termination and truncation handling.
- Result file generation.
- Unique experiment identifiers.
- Metric aggregation.
- Comparative figure generation.
- End-to-end integration.

All existing and newly added tests must pass before final
pipeline delivery.

## 12. Responsibilities

Algorithm owners are responsible for algorithm implementation,
algorithm-specific validation, and final hyperparameter selection.

The System Integration and Experiments owner is responsible for:

- Unified training and evaluation pipelines.
- Experiment automation.
- Result organization and persistence.
- Comparative metrics and visualizations.
- System integration and testing.
- Demonstration execution.
- Final comparative analysis and documentation.
