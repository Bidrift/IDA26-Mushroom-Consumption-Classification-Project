"""Step 6 (Tim) - how much do Country and demographics matter?

Re-runs the full logistic regression procedure of model_logreg.py (same folds,
same grid, nested CV, threshold from inner out-of-fold scores) on smaller
input sets, and compares each with the full model fold by fold:
  all 12 attributes        (the Step 5 model, read from pred_logreg.csv)
  without Country          (Country may reflect how the online sample was collected)
  personality only         (the 7 personality scores)
Paired t-test over the 50 outer folds with the Nadeau-Bengio correction for
overlapping training sets.

    python scripts/5_models/table_logreg_feature_sets.py
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mushrooms.common import (CLEAN_CSV, FEATURES, FOLDS_CSV, NUMERIC_FEATURES, PREDICTIONS_DIR, TABLES_DIR,
                              TARGET, best_threshold, ensure_parent, iter_folds, load_clean, load_folds)

PERSONALITY = ["Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsivity", "SS"]
SETS = {"without Country": (NUMERIC_FEATURES, ["Ethnicity"]),
        "personality only": (PERSONALITY, [])}
GRID = {"clf__C": np.logspace(-3, 2, 11), "clf__penalty": ["l1", "l2"]}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--pred", default=PREDICTIONS_DIR / "pred_logreg.csv", help="full model predictions")
    p.add_argument("--output", default=TABLES_DIR / "5_logreg_feature_sets.csv")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def pipeline(num: list[str], cat: list[str]) -> Pipeline:
    parts = [("num", StandardScaler(), num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return Pipeline([("prep", ColumnTransformer(parts)),
                     ("clf", LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=1000))])


def fold_metrics(g: pd.DataFrame) -> pd.Series:
    t, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
    se, sp = (p[t == 1] == 1).mean(), (p[t == 0] == 0).mean()
    return pd.Series({"balanced_accuracy": (se + sp) / 2, "sensitivity": se, "specificity": sp,
                      "AUC": roc_auc_score(t, g.score)})


def run(df: pd.DataFrame, folds: pd.DataFrame, num: list[str], cat: list[str], n_jobs: int) -> pd.DataFrame:
    X, y = df[num + cat], df[TARGET].to_numpy()
    inner = StratifiedKFold(5, shuffle=True, random_state=0)
    rows = []
    for rep, fold, tr, te in iter_folds(folds, len(df)):
        gs = GridSearchCV(pipeline(num, cat), GRID, scoring="balanced_accuracy", cv=inner, n_jobs=n_jobs)
        gs.fit(X.iloc[tr], y[tr])
        s_oof = cross_val_predict(gs.best_estimator_, X.iloc[tr], y[tr], cv=inner, method="predict_proba",
                                  n_jobs=n_jobs)[:, 1]
        t = best_threshold(y[tr], s_oof)
        s = gs.predict_proba(X.iloc[te])[:, 1]
        rows.append(pd.DataFrame({"repeat": rep, "fold": fold, "y_true": y[te], "score": s, "y_pred": (s > t).astype(int)}))
    return pd.concat(rows)


def nb_test(d: np.ndarray, n_train: int, n_test: int) -> float:
    """Nadeau-Bengio corrected paired t-test p-value for fold differences d."""
    J = len(d)
    var = (1 / J + n_test / n_train) * d.var(ddof=1)
    return float(2 * stats.t.sf(abs(d.mean() / np.sqrt(var)), J - 1)) if var > 0 else float("nan")


def main() -> None:
    a = parse_args()
    df, folds = load_clean(a.data), load_folds(a.folds)
    per_fold = {"all 12 attributes": pd.read_csv(a.pred).groupby(["repeat", "fold"]).apply(fold_metrics, include_groups=False)}
    for name, (num, cat) in SETS.items():
        print(f"running: {name}")
        per_fold[name] = run(df, folds, num, cat, a.n_jobs).groupby(["repeat", "fold"]).apply(fold_metrics, include_groups=False)
    n_test = len(df) / 10
    full = per_fold["all 12 attributes"]
    rows = []
    for name, m in per_fold.items():
        row = {"input_set": name}
        for k in ["balanced_accuracy", "sensitivity", "specificity", "AUC"]:
            row[f"{k}_mean"], row[f"{k}_sd"] = m[k].mean(), m[k].std()
        d = (m["balanced_accuracy"] - full["balanced_accuracy"]).to_numpy()
        row["ba_diff_vs_full"] = d.mean()
        row["p_paired_t"] = stats.ttest_rel(m["balanced_accuracy"], full["balanced_accuracy"]).pvalue if name != "all 12 attributes" else np.nan
        row["p_nadeau_bengio"] = nb_test(d, len(df) - n_test, n_test) if name != "all 12 attributes" else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    pcols = ["p_paired_t", "p_nadeau_bengio"]
    table[pcols] = table[pcols].map(lambda v: float(f"{v:.3g}") if pd.notna(v) else v)
    table = table.round({c: a.decimals for c in table.columns if c not in pcols + ["input_set"]})
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
