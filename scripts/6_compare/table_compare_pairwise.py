"""Step 6 (comparison) - is model A better than model B? Every pair of models.

For each pair, per-fold difference in balanced accuracy over the same 50 outer
folds, then two paired t-tests:
  p_paired_t       plain paired t-test (too optimistic: training sets overlap)
  p_nadeau_bengio  corrected for overlapping training sets (the one to report)
  p_nb_holm        Nadeau-Bengio p adjusted with Holm for the number of pairs
Rows are ordered so that model_a is the one with the higher mean BA.

    python scripts/6_compare/table_compare_pairwise.py
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from compare_utils import load_predictions, model_order, nb_test, per_fold  # noqa: E402

from mushrooms.common import CLEAN_CSV, FOLDS_CSV, PREDICTIONS_DIR, TABLES_DIR, ensure_parent, load_folds  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred-dir", default=PREDICTIONS_DIR)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--metric", default="balanced_accuracy")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--output", default=TABLES_DIR / "6_compare_pairwise.csv")
    return p.parse_args()


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def make_table(pf: pd.DataFrame, metric: str, n_rows: int, n_splits: int, alpha: float) -> pd.DataFrame:
    wide = pf.pivot_table(index=["repeat", "fold"], columns="model", values=metric)
    n_test = n_rows / n_splits
    rows = []
    for a, b in combinations(model_order(pf), 2):
        d = (wide[a] - wide[b]).to_numpy()
        rows.append({"model_a": a, "model_b": b, f"{metric}_a": wide[a].mean(), f"{metric}_b": wide[b].mean(),
                     "diff_mean": d.mean(), "diff_sd": d.std(ddof=1), "a_wins_folds": int((d > 0).sum()),
                     "p_paired_t": stats.ttest_rel(wide[a], wide[b]).pvalue if d.std() > 0 else np.nan,
                     "p_nadeau_bengio": nb_test(d, n_rows - n_test, n_test)})
    table = pd.DataFrame(rows)
    if len(table):
        table["p_nb_holm"] = holm(table["p_nadeau_bengio"].fillna(1).to_numpy())
        table["significant"] = table["p_nb_holm"] < alpha
    return table


def main() -> None:
    a = parse_args()
    folds = load_folds(a.folds)
    pf = per_fold(load_predictions(a.pred_dir, a.data, a.folds))
    table = make_table(pf, a.metric, folds["row_id"].nunique(), folds["fold"].nunique(), a.alpha)
    pcols = ["p_paired_t", "p_nadeau_bengio", "p_nb_holm"]
    table[pcols] = table[pcols].map(lambda v: float(f"{v:.3g}") if pd.notna(v) else v)
    table = table.round({c: 4 for c in table.columns if c.endswith(("_a", "_b", "_mean", "_sd"))})
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
