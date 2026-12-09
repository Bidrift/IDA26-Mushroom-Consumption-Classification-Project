"""Step 6 (Tim) - logistic regression coefficients across the 50 outer folds.

For every outer fold the pipeline of model_logreg.py is refitted on that
fold's training part with the hyperparameters chosen there (read from
pred_logreg.csv), so the spread shows how stable each coefficient is.
Numeric attributes are standardised, so a coefficient is the change in log-odds
per 1 SD; odds_ratio = exp(mean). One-hot columns keep every level (no
reference level), so read them relative to each other, not against zero.

    python scripts/5_models/table_logreg_coefficients.py
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from mushrooms.common import (CLEAN_CSV, FEATURES, FOLDS_CSV, PREDICTIONS_DIR, TABLES_DIR, TARGET,
                              ensure_parent, iter_folds, load_clean, load_folds, make_preprocessor)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--pred", default=PREDICTIONS_DIR / "pred_logreg.csv", help="output of model_logreg.py")
    p.add_argument("--output", default=TABLES_DIR / "5_logreg_coefficients.csv")
    p.add_argument("--per-fold-output", default=TABLES_DIR / "5_logreg_coefficients_per_fold.csv")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def fold_coefficients(df: pd.DataFrame, folds: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    X, y = df[FEATURES], df[TARGET].to_numpy()
    params = pred.drop_duplicates(["repeat", "fold"]).set_index(["repeat", "fold"]).params
    rows = []
    for rep, fold, tr, _ in iter_folds(folds, len(df)):
        pr = json.loads(params.loc[(rep, fold)])
        pipe = Pipeline([("prep", make_preprocessor(scale=True)),
                         ("clf", LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=1000,
                                                    C=pr["clf__C"], penalty=pr["clf__penalty"]))])
        pipe.fit(X.iloc[tr], y[tr])
        names = pipe.named_steps["prep"].get_feature_names_out()
        rows.append(pd.DataFrame({"repeat": rep, "fold": fold, "feature": names,
                                  "coef": pipe.named_steps["clf"].coef_[0]}))
    return pd.concat(rows, ignore_index=True)


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    g = per_fold.groupby("feature").coef
    t = pd.DataFrame({
        "mean_coef": g.mean(), "sd_coef": g.std(),
        "q025": g.quantile(0.025), "q975": g.quantile(0.975),
        "share_zero": g.apply(lambda c: (c == 0).mean()),
        "share_same_sign": g.apply(lambda c: max((c > 0).mean(), (c < 0).mean())),
    })
    t["odds_ratio"] = np.exp(t.mean_coef)
    return t.reindex(t.mean_coef.abs().sort_values(ascending=False).index).reset_index()


def main() -> None:
    a = parse_args()
    per_fold = fold_coefficients(load_clean(a.data), load_folds(a.folds), pd.read_csv(a.pred))
    per_fold.round(a.decimals).to_csv(ensure_parent(a.per_fold_output), index=False)
    table = summarise(per_fold).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}\nwrote {a.per_fold_output}")


if __name__ == "__main__":
    main()
