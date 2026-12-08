"""TEMPLATE - Step 5 model: clean.csv + folds.csv in, pred_<model>.csv out.

Copy into scripts/5_models/ and rename, e.g.
    cp scripts/templates/model_template.py scripts/5_models/model_logreg.py

Edit only NAME, make_pipeline() and GRID. Run from anywhere:
    python scripts/5_models/model_logreg.py \
        --output results/predictions/pred_logreg.csv

The loop below implements shared rules 4-7: the same outer folds for everyone,
grid search and decision threshold fitted on the training part only, and one
prediction file in the agreed format:
    repeat, fold, row_id, y_true, score, y_pred, threshold, params
Use --quick to check that the script runs (first repeat only, 3 inner folds).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from mushrooms.common import (
    CLEAN_CSV, FEATURES, FOLDS_CSV, PREDICTIONS_DIR, TARGET, best_threshold,
    ensure_parent, iter_folds, load_clean, load_folds, make_preprocessor,
)

NAME = "template"  # EDIT: short model name, used in the default output file


def make_pipeline() -> Pipeline:
    """EDIT: preprocessing + model. Keep make_preprocessor() as the first step."""
    return Pipeline([
        ("prep", make_preprocessor(scale=True)),  # scale=False is fine for trees
        ("clf", LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=1000)),
    ])


GRID = {  # EDIT: hyperparameter grid; keys are <step name>__<parameter>
    "clf__C": np.logspace(-3, 2, 11),
    "clf__penalty": ["l1", "l2"],
}


def score_method(estimator) -> str:
    """predict_proba if the model has it, otherwise decision_function (e.g. SVM)."""
    return "predict_proba" if hasattr(estimator, "predict_proba") else "decision_function"


def get_scores(estimator, X) -> np.ndarray:
    method = score_method(estimator)
    s = getattr(estimator, method)(X)
    return s[:, 1] if method == "predict_proba" else s


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=CLEAN_CSV, help="clean csv (default: data/clean.csv)")
    p.add_argument("--folds", default=FOLDS_CSV, help="folds csv (default: data/folds.csv)")
    p.add_argument("--output", default=None, help="default: results/predictions/pred_<NAME>.csv")
    p.add_argument("--inner-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="seed of the inner CV")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--quick", action="store_true", help="smoke test: repeat 0 only, 3 inner folds")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    out = ensure_parent(a.output or PREDICTIONS_DIR / f"pred_{NAME}.csv")
    df, folds = load_clean(a.data), load_folds(a.folds)
    if a.quick:
        folds, a.inner_splits = folds[folds["repeat"] == 0], 3
    X, y = df[FEATURES], df[TARGET].to_numpy()
    inner = StratifiedKFold(a.inner_splits, shuffle=True, random_state=a.seed)

    rows, t0 = [], time.time()
    for rep, fold, tr, te in iter_folds(folds, len(df)):
        gs = GridSearchCV(make_pipeline(), GRID, scoring="balanced_accuracy",
                          cv=inner, n_jobs=a.n_jobs).fit(X.iloc[tr], y[tr])
        best = gs.best_estimator_
        # threshold from out-of-fold scores on the training part only (rule 6)
        method = score_method(best)
        s_oof = cross_val_predict(best, X.iloc[tr], y[tr], cv=inner, method=method, n_jobs=a.n_jobs)
        s_oof = s_oof[:, 1] if method == "predict_proba" else s_oof
        t = best_threshold(y[tr], s_oof)
        s = get_scores(best, X.iloc[te])
        params = json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in gs.best_params_.items()})
        rows.append(pd.DataFrame({
            "repeat": rep, "fold": fold, "row_id": df["row_id"].to_numpy()[te],
            "y_true": y[te], "score": s, "y_pred": (s > t).astype(int),
            "threshold": t, "params": params,
        }))
        y_te, p_te = y[te], (s > t).astype(int)
        ba = ((p_te[y_te == 1] == 1).mean() + (p_te[y_te == 0] == 0).mean()) / 2
        print(f"repeat {rep} fold {fold}: BA={ba:.3f} params={params} ({time.time() - t0:.0f}s)")

    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(out, index=False)
    ba_folds = pred.groupby(["repeat", "fold"]).apply(
        lambda g: ((g.y_pred[g.y_true == 1] == 1).mean() + (g.y_pred[g.y_true == 0] == 0).mean()) / 2,
        include_groups=False)
    print(f"\nbalanced accuracy over {len(ba_folds)} outer folds: "
          f"{ba_folds.mean():.3f} +/- {ba_folds.std():.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
