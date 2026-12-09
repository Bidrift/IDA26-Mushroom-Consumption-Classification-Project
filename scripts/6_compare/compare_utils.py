"""Helpers shared by the Step 6 comparison scripts (not a script itself).

Every model writes results/predictions/pred_<model>.csv with the columns
    repeat, fold, row_id, y_true, score, y_pred   (+ threshold, params)
load_predictions() reads all of them, checks that each one covers exactly the
shared outer folds, and fold_metrics() turns one outer fold into BA, Se, Sp and
AUC. The same code is used for every model, so the numbers are comparable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from mushrooms.common import FOLDS_CSV, CLEAN_CSV, PREDICTIONS_DIR, ROW_ID, TARGET, load_clean, load_folds

REQUIRED = ["repeat", "fold", "row_id", "y_true", "score", "y_pred"]
METRICS = ["balanced_accuracy", "sensitivity", "specificity", "min_se_sp", "AUC"]
BASELINES = ("dummy", "one_attribute")  # names starting with these are drawn as baselines

# Colour follows the model, never its rank (validated categorical slots 1-4).
MODEL_COLOURS = {"logreg": "#257de0", "tree": "#f47230", "rf": "#f47230", "forest": "#f47230",
                 "knn": "#00b894", "svm": "#00b894", "one_attribute": "#f2a600", "dummy": "#8a8883"}
SPARE = ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def model_colour(name: str, i: int = 0) -> str:
    for key, c in MODEL_COLOURS.items():
        if name.startswith(key) or key in name:
            return c
    return SPARE[i % len(SPARE)]


def load_predictions(pred_dir: str | Path = PREDICTIONS_DIR, data: str | Path = CLEAN_CSV,
                     folds: str | Path = FOLDS_CSV, only: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """{model name: prediction frame} for every pred_*.csv, validated against folds.csv."""
    y = load_clean(data)[TARGET].to_numpy()
    f = load_folds(folds)
    want = f.set_index(["repeat", ROW_ID])["fold"].sort_index()
    out = {}
    for path in sorted(Path(pred_dir).glob("pred_*.csv")):
        name = path.stem.removeprefix("pred_")
        if only and name not in only:
            continue
        p = pd.read_csv(path)
        missing = [c for c in REQUIRED if c not in p.columns]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        got = p.set_index(["repeat", "row_id"])["fold"].sort_index()
        if len(got) != len(want) or not got.index.equals(want.index) or not (got.to_numpy() == want.to_numpy()).all():
            raise ValueError(f"{path.name}: rows/folds do not match folds.csv (use the shared folds)")
        if not (p["y_true"].to_numpy() == y[p["row_id"].to_numpy()]).all():
            raise ValueError(f"{path.name}: y_true does not match clean.csv (old data?)")
        out[name] = p
    if not out:
        raise FileNotFoundError(f"no pred_*.csv in {pred_dir}")
    return out


def fold_metrics(g: pd.DataFrame) -> pd.Series:
    t, p = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
    se, sp = (p[t == 1] == 1).mean(), (p[t == 0] == 0).mean()
    return pd.Series({"balanced_accuracy": (se + sp) / 2, "sensitivity": se, "specificity": sp,
                      "min_se_sp": min(se, sp), "AUC": roc_auc_score(t, g["score"])})


def per_fold(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long table: model, repeat, fold, and every metric."""
    parts = []
    for name, p in preds.items():
        m = p.groupby(["repeat", "fold"]).apply(fold_metrics, include_groups=False).reset_index()
        m.insert(0, "model", name)
        parts.append(m)
    return pd.concat(parts, ignore_index=True)


def nb_test(d: np.ndarray, n_train: float, n_test: float) -> float:
    """Nadeau-Bengio corrected paired t-test p-value for per-fold differences d."""
    J = len(d)
    var = (1 / J + n_test / n_train) * np.var(d, ddof=1)
    return float(2 * stats.t.sf(abs(np.mean(d) / np.sqrt(var)), J - 1)) if var > 0 else float("nan")


def model_order(pf: pd.DataFrame) -> list[str]:
    """Models sorted by mean balanced accuracy, best first."""
    return pf.groupby("model")["balanced_accuracy"].mean().sort_values(ascending=False).index.tolist()
