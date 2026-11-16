#!/usr/bin/env bash
# Reproduce every number and figure in results/ (about 30-40 min on 2 CPU cores).
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}  # avoid OpenMP oversubscription in sklearn
cd "$(dirname "$0")"
python -m pytest -q tests
cd experiments
rm -f ../results/models.pkl
python exp1_prediction.py      # ~10 s   stage-1 accuracy + decision-aware metric
python exp2_decisions.py       # ~2 min  main comparison of predictor x planner
python exp3_sensitivity.py     # ~20 min sensitivity, fuel-delay Pareto front, risk aversion
python exp4_solvers.py         # ~4 min  solver validation and matching comparison
python exp5_decision_tuning.py # ~5 min  extension: decision-focused choice of forecast quantile
