#!/usr/bin/env bash
# Reproduce every number and figure in results/ (about 1.5-2 h on 2 CPU cores).
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}  # avoid OpenMP oversubscription in sklearn
cd "$(dirname "$0")"
python -m pytest -q tests
cd experiments
rm -f ../results/models.pkl ../results/e6_ablation.csv
python exp1_prediction.py      # ~10 s   stage-1 accuracy + decision-aware metric
python exp2_decisions.py       # ~15 min main comparison of predictor x planner (40 days)
python exp3_sensitivity.py     # ~45 min sensitivity, fuel-delay Pareto front, delay cost, risk aversion
python exp4_solvers.py         # ~5 min  solver validation, surrogate vs sphere, selection algorithms
python exp5_decision_tuning.py # ~15 min extension: decision-focused choice of forecast quantile
python exp6_ablation.py        # ~40 min ablation v1 -> v2 and model variants (resumable)
