"""Step 3 PCA (supplement) - does keeping k components lose predictive power?

Logistic regression (balanced class weights, C = 1) on the first k PCs of the
main input set, for k from each rule and for all attributes, on the shared
outer folds. Scaling and PCA are fitted on the training part of every fold.
This is a check of the dimension estimates, not the tuned Step 5 model.

    python scripts/3_pca/table_pca_k_logreg.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mushrooms.common import CLEAN_CSV, FOLDS_CSV, TABLES_DIR, TARGET, ensure_parent, iter_folds, load_clean, load_folds

sys.path.insert(0, str(Path(__file__).parent))
from pca_inputs import input_set  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--dimension", default=TABLES_DIR / "3_pca_dimension.csv", help="table from table_pca_dimension.py")
    p.add_argument("--output", default=TABLES_DIR / "3_pca_k_logreg.csv", help="output csv")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def make_table(df: pd.DataFrame, folds: pd.DataFrame, dim: pd.DataFrame) -> pd.DataFrame:
    X, y = input_set(df, "numeric").to_numpy(), df[TARGET].to_numpy()
    d = dim.set_index("input_set").loc["numeric"]
    ks = {f"{r} (k={int(d[r])})": int(d[r]) for r in ["Broken stick", "Kaiser", "Condition number (10)"]}
    ks[f"All attributes (k={X.shape[1]})"] = X.shape[1]
    rows = []
    for label, k in ks.items():
        for rep, fold, tr, te in iter_folds(folds, len(df)):
            if k == 0:   # no informative component: the model can only use the class prior
                s = np.full(len(te), y[tr].mean())
                yp = np.zeros(len(te), int)
            else:
                steps = [StandardScaler()] + ([PCA(k)] if k < X.shape[1] else []) + \
                        [LogisticRegression(class_weight="balanced", max_iter=2000)]
                clf = make_pipeline(*steps).fit(X[tr], y[tr])
                s, yp = clf.predict_proba(X[te])[:, 1], clf.predict(X[te])
            rows.append({"rule": label, "k": k, "repeat": rep, "fold": fold,
                         "balanced_accuracy": balanced_accuracy_score(y[te], yp),
                         "AUC": roc_auc_score(y[te], s) if k else 0.5})
    r = pd.DataFrame(rows)
    out = r.groupby(["rule", "k"], sort=False)[["balanced_accuracy", "AUC"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def main() -> None:
    a = parse_args()
    table = make_table(load_clean(a.data), load_folds(a.folds), pd.read_csv(a.dimension)).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
