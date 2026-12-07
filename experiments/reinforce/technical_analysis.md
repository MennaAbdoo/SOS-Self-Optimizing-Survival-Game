# REINFORCE technical analysis

This analysis uses the four validation batches and the frozen final batch. Each batch used seeds 42–46, 5,000 training episodes per seed, a discount factor of 0.9, and a 100-step limit. Validation used 50 greedy evaluations per policy and final used 100. Training used the stochastic policy and ran headless. Evaluation used the frozen policy's greedy action at each state.

[Validation selection record](validation_selection.md) · [Frozen configuration](reinforce_final.json) · [Final manifest](../../results/metrics/final/reinforce_final_v1/experiment_config.json) · [Final artifact index](../../results/metrics/final/reinforce_final_v1/run_artifacts.json)

## Training behavior across final seeds

The block means use episodes 1–500, 2,251–2,750, and 4,501–5,000. Each block cell is mean reward / training success / mean steps. The plot uses trailing 50-episode means calculated separately for each seed.

| Seed | Early | Middle | Late | Mean update norm, early / middle / late |
|---:|---|---|---|---|
| 42 | −199.84 / 18.0% / 93.64 | 119.32 / 99.8% / 12.44 | 120.86 / 100.0% / 12.04 | 0.17104 / 0.04066 / 0.00927 |
| 43 | −203.76 / 10.2% / 96.74 | −86.13 / 0.0% / 100.00 | −86.17 / 0.6% / 99.72 | 0.15648 / 0.01190 / 0.01590 |
| 44 | −192.41 / 6.6% / 98.15 | −86.53 / 0.0% / 100.00 | −86.06 / 0.0% / 100.00 | 0.14908 / 0.01257 / 0.00902 |
| 45 | −183.54 / 17.8% / 93.60 | −86.31 / 0.2% / 99.99 | −86.19 / 0.0% / 100.00 | 0.15290 / 0.01117 / 0.01428 |
| 46 | −186.42 / 10.6% / 96.29 | −85.65 / 0.0% / 100.00 | −84.82 / 0.0% / 100.00 | 0.13502 / 0.01151 / 0.00713 |

Seed 42's smoothed success rate stayed at or above 90% from episode 967 through the end of training. In the last 500 plotted windows, its smoothed reward ranged from 120.52 to 121.00 and its smoothed episode length ranged from 12.00 to 12.12 steps. Seeds 43–46 spent almost all late training at the 100-step cap. Their late smoothed success ranged from 0% to 2%, and only seed 43 had nonzero windows. The sample SD of the five seed mean rewards was 8.60 early, 91.89 in the middle, and 92.43 late. The late aggregate reward plateau combines a successful seed with four seeds near the timeout outcome.

The mean update norm declined from early to late for every final seed. Seeds 43 and 45 had larger late than middle means, and seed 42 still had an individual late update of 0.28222. Seed 46 had the smallest late mean norm and timed out in all 100 final evaluations. Norms measure the size of changes to the logit table. Finite-window plateaus and smaller updates provide evidence of observed stabilization. Mathematical convergence and optimality would require separate evidence.

[Per-seed training curves](../../results/figures/final/reinforce_final_v1_analysis/reinforce_training_by_seed.png) · [Raw update norms](../../results/figures/final/reinforce_final_v1/reinforce_convergence.png) · [Final run summaries](../../results/metrics/final/reinforce_final_v1/run_summaries.csv)

## Learned action probabilities and deterministic traces

I loaded the saved final models through the existing agent interface. The analysis uses the same softmax as training and checks all 304 reachable nonterminal states per model. Each vector is finite and nonnegative, with its probabilities summing to one within an absolute tolerance of `1e-12`. The analysis traces greedy action choices with the side-effect-free GridWorld transition function and checks every recorded evaluation against the trace.

State tuples are zero-based `(row, column, battery mask)`. The mask is displayed in binary. The eight states cover the shared start and battery approach, the initial policy divergence, the two types of timeout cycle, and the second battery and goal approaches of the successful policy.

| State ID | Tuple | Reason for inclusion | Seeds visiting it on their frozen greedy trace |
|---:|---|---|---|
| 0 | `(0, 0, 000)` | Start | 42–46 |
| 56 | `(1, 0, 000)` | Approach to first battery | 42–46 |
| 114 | `(2, 0, 010)` | First decision after collecting the first battery | 42–46 |
| 170 | `(3, 0, 010)` | Return leg of the cycle through state 114 | 43, 45, 46 |
| 58 | `(1, 0, 010)` | Upper route into seed 44's cycle | 44 |
| 2 | `(0, 0, 010)` | Return leg of seed 44's cycle | 44 |
| 314 | `(5, 4, 010)` | Approach to second battery | 42 |
| 379 | `(6, 5, 011)` | Approach to goal | 42 |

At states 0 and 56, all five policies put more than 99% probability on `DOWN`. At state 114 their choices diverge. The table gives the learned softmax probabilities and highlights the action selected by greedy evaluation.

| Seed | LEFT | DOWN | RIGHT | UP |
|---:|---:|---:|---:|---:|
| 42 | 0.028% | 0.096% | **99.817%** | 0.059% |
| 43 | 0.103% | **96.215%** | 0.339% | 3.343% |
| 44 | 0.359% | 0.796% | 0.387% | **98.457%** |
| 45 | 0.096% | **99.582%** | 0.246% | 0.075% |
| 46 | 0.144% | **98.509%** | 1.185% | 0.161% |

Seed 42 follows encoded states `0 → 56 → 114 → 122 → 178 → 234 → 242 → 250 → 306 → 314 → 323 → 379 → 387`. It collects batteries at positions `(2, 0)` and `(5, 5)`, encounters no hazards, and reaches `(6, 6)` in 12 steps for reward 121. Its `RIGHT` probabilities at states 314 and 379 are 99.59% and 99.41%, respectively.

Seeds 43, 45, and 46 choose `DOWN` at state 114 and `UP` at state 170, repeating `114 → 170 → 114`. Seed 44 chooses `UP` at state 114, then alternates between state 58 (`UP`) and state 2 (`DOWN`). Each unsuccessful trace collects one battery and times out after 100 steps with reward −84. Probabilities at states outside a seed's greedy trace describe the saved policy at those states. They do not establish how often a state was visited during training.

[Action probability heatmaps](../../results/figures/final/reinforce_final_v1_analysis/reinforce_action_probabilities.png) · [State encoder](../../environment/state_encoder.py) · [Environment transition](../../environment/gridworld.py) · [Agent implementation](../../agents/reinforce.py)

## Validation learning rates

| Experiment ID | Rate | Mean reward ± sample SD | Mean success ± sample SD | Mean steps | Mean update norm, early / middle / late |
|---|---:|---:|---:|---:|---|
| r_lr001_val_v1 | 0.001 | −84.00 ± 0.00 | 0.00% ± 0.00 pp | 100.00 | 0.05044 / 0.01522 / 0.00894 |
| r_lr005_val_v1 | **0.005** | **−43.00 ± 91.68** | **20.00% ± 44.72 pp** | **82.40** | 0.15291 / 0.01756 / 0.01112 |
| r_lr01_val_v1 | 0.01 | −84.00 ± 0.00 | 0.00% ± 0.00 pp | 100.00 | 0.19041 / 0.01381 / 0.01991 |
| r_lr02_val_v1 | 0.02 | −84.00 ± 0.00 | 0.00% ± 0.00 pp | 100.00 | 0.22898 / 0.04184 / 0.02930 |

The agreed criteria were frozen-policy validation success rate, then mean evaluation reward, with lower across-seed SD in success and then reward as tie-breakers. The selected rate of 0.005 led on both primary criteria and had the highest late training reward (−44.48) and success (20.12%). Seed 42 succeeded in 50/50 at this rate, and seeds 43–46 timed out in every episode. The other three rates timed out in all 50 episodes for all five seeds. The four failed seeds at 0.005 indicate substantial seed sensitivity.

Early mean update norms exceeded late means at each rate, although the 0.01 mean rose again from middle to late. The 0.02 rate had the largest early and late mean updates and the largest observed single update at 2.40523. The 0.001 rate had the smallest late mean and all its policies timed out. Update norms reflect the applied learning-rate multiplier as well as the sampled gradient.

[Validation comparison figure](../../results/figures/validation/reinforce_lr_comparison/reinforce_validation_comparison.png) · [0.001 results](../../results/metrics/validation/r_lr001_val_v1/run_summaries.csv) · [0.005 results](../../results/metrics/validation/r_lr005_val_v1/run_summaries.csv) · [0.01 results](../../results/metrics/validation/r_lr01_val_v1/run_summaries.csv) · [0.02 results](../../results/metrics/validation/r_lr02_val_v1/run_summaries.csv)

## Interpretation and reproducibility limits

**Measured.** The tabular agent learned a successful policy for seed 42 through environment interaction. The four other final policies repeatedly collected one battery and then cycled. Training reward improved even in the unsuccessful runs. Late reward plateaus and reduced update norms occurred in both successful and unsuccessful policies.

**Theoretical explanations and untested hypotheses.** The first battery provides an early reward on all five greedy routes, while the goal reward requires a longer action sequence. Discounting can weaken the contribution of delayed rewards to credit for earlier actions. The implementation estimates each episode's gradient from one sampled trajectory without a variance-reduction baseline. Differences in stochastic actions and in reaching the goal could therefore contribute to variable updates even though environment transitions are deterministic. The episode logs do not measure gradient-estimator variance or isolate how delayed rewards affect the observed cycles. No ablation tested either hypothesis. The tabular policy can represent distinct decisions for a position and battery mask, but independent state rows provide no built-in generalization across states.

**Reproducibility and scope.** All five final model SHA-256 hashes matched their corresponding selected-validation models. The training rewards, success flags, episode lengths, and update norms also matched. Seed 42 succeeded in 100/100 final episodes, and each other seed timed out in 100/100. The final protocol reused the training seeds from validation, so it checks repeatability on those seeds and does not provide an independent held-out assessment. Deterministic evaluations repeated one outcome for each policy, leaving five independently trained policies per rate. Final mean training time was 25.01 s versus 52.62 s in validation despite identical saved models. These are execution measurements, and times across computers or Python versions are not directly comparable.

The selected validation runs record source commit `d7ee24e8de3a48b5679f276a23f996e325b512a9`, and the final runs record `b74e2663e33215e85be7a74051670f0db7ba516c`. Both record `source_dirty: true`. The runner's status check includes untracked output, including the new batch manifest. Tracked source code did not change between validation and final.

[Design and update rule](../../docs/algorithm_design.md#reinforce) · [Final aggregate metrics](../../results/metrics/final/reinforce_final_v1/aggregate_metrics.json)

## Reproduce the analysis

From the repository root with the project environment active, use `python -m experiments.reinforce.analyze_results --summary-only` to print the numerical analysis. Omitting `--summary-only` generates the three figures when their paths are unused. The script rejects existing figure paths and works only from the verified artifacts.

[Analysis script](analyze_results.py)
