#!/usr/bin/env bash
# Tim's model: train (Step 5) and interpret (Step 6). Run from the repository root:
#   bash scripts/5_models/run_logreg.sh
set -euo pipefail
d="$(dirname "$0")"
python "$d/model_logreg.py"
python "$d/table_logreg_coefficients.py"
python "$d/plot_logreg_coefficients.py"
python "$d/table_logreg_confusion.py"
python "$d/plot_logreg_threshold.py"
python "$d/table_logreg_feature_sets.py"
