# Policy Iteration validation and final experiments (run from the repository root,
# with the project virtual environment activated and the personal branch merged with main).
#
#   git status; git fetch origin; git merge origin/main
#   python main.py experiment --help
#
# Adjust $Cfg and $Results to your machine. Every run needs a NEW experiment ID.

$Cfg     = "experiments/policy_iteration"   # folder holding the JSON files
$Results = "D:/SOS_PI/results"              # external output folder (create it first)
New-Item -ItemType Directory -Force -Path $Results | Out-Null

# 1) Validation: convergence tolerance (theta) candidates, gamma stays 0.9
foreach ($t in "1e4", "1e6", "1e8") {
    python main.py experiment --mode validation `
      --algorithms policy_iteration --seeds 42 43 44 45 46 `
      --evaluation-episodes 50 --hyperparameters "$Cfg/pi_theta_$t.json" `
      --experiment-id "pi_val_theta_$t" --plots `
      --results-dir $Results
}

# 2) Final run with the frozen settings (do not tune on these results)
python main.py experiment --mode final `
  --algorithms policy_iteration --seeds 42 43 44 45 46 `
  --training-episodes 5000 --evaluation-episodes 100 `
  --hyperparameters "$Cfg/pi_final.json" `
  --experiment-id pi_final_v1 --plots `
  --results-dir $Results

# 3) Check completion.json inside the final experiment folder and keep the whole results directory.
