#!/usr/bin/env bash
# Rebuild every Step 2 (EDA) table and figure. Run from the repository root:
#   bash scripts/2_eda/run_all.sh
set -euo pipefail
d="$(dirname "$0")"
python "$d/table_personality_effects.py"
python "$d/table_demographics_by_target.py"
python "$d/table_corr_inputs.py"
python "$d/table_target_association.py"
python "$d/plot_target_levels.py"
python "$d/plot_personality_by_target.py"
python "$d/plot_demographics_by_target.py"
python "$d/plot_demographics_by_target.py" --raw --output results/figures/2_eda_demographics_by_target_raw.png
python "$d/plot_corr_inputs.py"
python "$d/plot_target_association.py"
