"""Step 6 (comparison) - one row per model: mean and SD over the 50 outer folds.

Columns: balanced accuracy (main metric), sensitivity, specificity,
min(Se, Sp) as in Fehrman et al., and AUC. Sorted by balanced accuracy.

    python scripts/6_compare/table_compare_summary.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compare_utils import METRICS, load_predictions, model_order, per_fold  # noqa: E402

from mushrooms.common import CLEAN_CSV, FOLDS_CSV, PREDICTIONS_DIR, TABLES_DIR, ensure_parent  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred-dir", default=PREDICTIONS_DIR)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--output", default=TABLES_DIR / "6_compare_summary.csv")
    p.add_argument("--decimals", type=int, default=3)
    return p.parse_args()


def make_table(pf: pd.DataFrame) -> pd.DataFrame:
    g = pf.groupby("model")
    rows = {}
    for m in METRICS:
        rows[f"{m}_mean"], rows[f"{m}_sd"] = g[m].mean(), g[m].std()
    table = pd.DataFrame(rows).loc[model_order(pf)]
    table.insert(0, "n_folds", g.size())
    return table


def main() -> None:
    a = parse_args()
    table = make_table(per_fold(load_predictions(a.pred_dir, a.data, a.folds))).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out)
    print(table.to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
