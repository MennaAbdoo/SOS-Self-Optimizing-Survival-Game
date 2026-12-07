# REINFORCE validation selection

The validation results support freezing the REINFORCE learning rate at `0.005`. Each candidate used training seeds 42–46, 5,000 headless training episodes per seed, and 50 deterministic evaluation episodes per trained policy. The shared settings were gamma `0.9` and a 100-step episode limit.

| Validation experiment ID | Learning rate | Mean evaluation reward ± SD | Mean evaluation success ± SD | Mean evaluation steps | Last-500 training reward | Last-500 training success |
|---|---:|---:|---:|---:|---:|---:|
| `r_lr001_val_v1` | 0.001 | −84.00 ± 0.00 | 0.00% ± 0.00 pp | 100.00 | −94.90 | 0.68% |
| `r_lr005_val_v1` | **0.005** | **−43.00 ± 91.68** | **20.00% ± 44.72 pp** | **82.40** | **−44.48** | **20.12%** |
| `r_lr01_val_v1` | 0.01 | −84.00 ± 0.00 | 0.00% ± 0.00 pp | 100.00 | −84.74 | 0.00% |
| `r_lr02_val_v1` | 0.02 | −84.00 ± 0.00 | 0.00% ± 0.00 pp | 100.00 | −84.37 | 0.04% |

The evaluation means weight each seed equally, and SD is the sample standard deviation across five seeds. The training columns are the means across seeds for the final 500 training episodes per seed.

## Per-seed evaluation

Each cell shows successful episodes out of 50 and mean evaluation reward.

| Rate | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---|---|---|---|---|---|
| 0.001 | 0/50, −84 | 0/50, −84 | 0/50, −84 | 0/50, −84 | 0/50, −84 |
| 0.005 | **50/50, 121** | 0/50, −84 | 0/50, −84 | 0/50, −84 | 0/50, −84 |
| 0.01 | 0/50, −84 | 0/50, −84 | 0/50, −84 | 0/50, −84 | 0/50, −84 |
| 0.02 | 0/50, −84 | 0/50, −84 | 0/50, −84 | 0/50, −84 | 0/50, −84 |

Seed 42 at `0.005` reached the goal in 12 steps on each evaluation episode. All unsuccessful evaluations timed out at 100 steps.

## Selection and reproducibility

Rank candidates by frozen-policy validation success rate, then mean evaluation reward. If both are equal, prefer lower across-seed sample standard deviation in success rate, then in reward. The selected candidate led on both primary measures, so no tie-break was needed. It also had the shortest mean evaluation episode and the highest late training reward and success. Four of its five trained policies timed out on every evaluation, which shows substantial sensitivity to the training seed.

Repeated deterministic evaluation episodes for a frozen policy are not independent policy samples. Each rate has five independently trained policies. The final protocol reuses the same five training seeds as validation, so final evaluation is not an independent held-out assessment on unseen seeds. Training times from different computers or Python versions are not directly comparable.

The validation configs record source commit `d7ee24e8de3a48b5679f276a23f996e325b512a9` and `source_dirty: true`. The runner writes the untracked batch manifest before checking Git status, so its check includes generated output. No tracked source code changed during validation.
