"""Step 6 (Tim) - confusion matrix of the logistic regression at its tuned thresholds.

Within one repeat every person is predicted exactly once (by the fold that
left them out), so counts are summed per repeat and then averaged over the
5 repeats. Also gives sensitivity, specificity, precision (PPV), NPV,
balanced accuracy and accuracy from those counts.

    python scripts/5_models/table_logreg_confusion.py
"""
from __future__ import annotations

import argparse

import pandas as pd

from mushrooms.common import PREDICTIONS_DIR, TABLES_DIR, ensure_parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", default=PREDICTIONS_DIR / "pred_logreg.csv")
    p.add_argument("--output", default=TABLES_DIR / "5_logreg_confusion.csv")
    p.add_argument("--decimals", type=int, default=3)
    return p.parse_args()


def make_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rep, g in pred.groupby("repeat"):
        t, p = g.y_true, g.y_pred
        rows.append({"TP": ((t == 1) & (p == 1)).sum(), "FN": ((t == 1) & (p == 0)).sum(),
                     "TN": ((t == 0) & (p == 0)).sum(), "FP": ((t == 0) & (p == 1)).sum()})
    c = pd.DataFrame(rows).mean()
    out = {**c.to_dict(),
           "sensitivity": c.TP / (c.TP + c.FN), "specificity": c.TN / (c.TN + c.FP),
           "precision_PPV": c.TP / (c.TP + c.FP), "NPV": c.TN / (c.TN + c.FN),
           "accuracy": (c.TP + c.TN) / c.sum()}
    out["balanced_accuracy"] = (out["sensitivity"] + out["specificity"]) / 2
    return pd.DataFrame([out])


def main() -> None:
    a = parse_args()
    table = make_table(pd.read_csv(a.pred)).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.T.to_string(header=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
