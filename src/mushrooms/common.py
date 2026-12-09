"""Paths, column names and helpers shared by every script and notebook.

Everything that must be identical across team members lives here, so that
models trained by different people stay comparable (see the shared rules in
README.md). Change this file only after telling the group.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths (all relative to the repository root, so scripts work from any cwd)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

ORIGINAL_CSV = DATA_DIR / "original.csv"
CLEAN_CSV = DATA_DIR / "clean.csv"
FOLDS_CSV = DATA_DIR / "folds.csv"

# --------------------------------------------------------------------------
# Columns in clean.csv
# --------------------------------------------------------------------------
TARGET = "y"                      # 1 = mushroom user, 0 = non-user
TARGET_LEVEL = "Mushrooms_level"  # raw CL level 0-6, for EDA only (never a feature)
ROW_ID = "row_id"                 # 0..n-1, position in clean.csv, used by folds.csv

# Numeric attributes (ordinal codes or raw test scores)
NUMERIC_FEATURES = [
    "Age",          # 1 = 18-24 ... 6 = 65+
    "Gender",       # 1 = female, 0 = male
    "Education",    # 1 = left school before 16 ... 9 = doctorate
    "Nscore",       # NEO-FFI-R neuroticism, raw score
    "Escore",       # extraversion
    "Oscore",       # openness to experience
    "Ascore",       # agreeableness
    "Cscore",       # conscientiousness
    "Impulsivity",  # BIS-11 based score, 0-9
    "SS",           # ImpSS sensation seeking, 0-10
]
# Nominal attributes, kept as their original codes (strings); encode inside the
# model pipeline with make_preprocessor().
CATEGORICAL_FEATURES = [
    "Country",      # UK, US, CA, AU, OT (IE, NZ merged into OT: < 50 people)
    "Ethnicity",    # WH, OT (every non-white group has < 50 people)
]
# Original codes before merging small groups; for EDA only, never a feature.
RAW_CATEGORICAL = ["Country_raw", "Ethnicity_raw"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # the 12 input attributes

# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------
def load_clean(path: str | Path = CLEAN_CSV) -> pd.DataFrame:
    """Load clean.csv. Row order matters: row_id == position."""
    df = pd.read_csv(path)
    assert (df[ROW_ID].to_numpy() == np.arange(len(df))).all(), "row_id must be 0..n-1"
    return df


def load_xy(path: str | Path = CLEAN_CSV) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (X, y): X = the 12 feature columns as a DataFrame, y = 0/1 array."""
    df = load_clean(path)
    return df[FEATURES], df[TARGET].to_numpy()


def load_folds(path: str | Path = FOLDS_CSV) -> pd.DataFrame:
    """Load folds.csv: one row per (row_id, repeat) with the test fold of that row."""
    return pd.read_csv(path)


def iter_folds(folds: pd.DataFrame, n_rows: int) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (repeat, fold, train_idx, test_idx) for every outer split."""
    for (rep, fold), g in folds.groupby(["repeat", "fold"]):
        test = np.sort(g[ROW_ID].to_numpy())
        train = np.setdiff1d(np.arange(n_rows), test)
        yield int(rep), int(fold), train, test


# --------------------------------------------------------------------------
# Modelling helpers
# --------------------------------------------------------------------------
def make_preprocessor(scale: bool = True):
    """ColumnTransformer: scale numeric columns (optional), one-hot the nominal ones.

    Put it as the first step of every Pipeline so that scaling is fitted on the
    training part only (shared rule 6). Trees can use scale=False.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = StandardScaler() if scale else "passthrough"
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        [("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold t on score s that maximises balanced accuracy of (s > t)."""
    y, s = np.asarray(y), np.asarray(s)
    cands = np.unique(s)
    pos, neg = s[y == 1], s[y == 0]
    ba = [((pos > t).mean() + (neg <= t).mean()) / 2 for t in cands]
    return float(cands[int(np.argmax(ba))])


def ensure_parent(path: str | Path) -> Path:
    """Create the parent folder of an output file and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
