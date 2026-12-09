#!/usr/bin/env bash
# Step 6 comparison: reads every results/predictions/pred_*.csv. Run from the repository root
# after adding or updating a model:
#   bash scripts/6_compare/run_all.sh
set -euo pipefail
d="$(dirname "$0")"
python "$d/../5_models/model_dummy.py"
python "$d/table_compare_per_fold.py"
python "$d/table_compare_summary.py"
python "$d/table_compare_pairwise.py"
python "$d/plot_compare_folds.py"
python "$d/plot_compare_roc.py"
