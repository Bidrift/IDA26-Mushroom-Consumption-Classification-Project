#!/usr/bin/env bash
# Rebuild every Step 3 (PCA) table and figure. Run from the repository root:
#   bash scripts/3_pca/run_all.sh
set -euo pipefail
d="$(dirname "$0")"
python "$d/table_pca_eigenvalues.py"
python "$d/table_pca_dimension.py"
python "$d/table_pca_loadings.py"
python "$d/table_pca_loadings.py" --set personality --output results/tables/3_pca_loadings_personality.csv
python "$d/table_pca_k_logreg.py"
python "$d/plot_pca_scree.py"
python "$d/plot_pca_scatter.py"
