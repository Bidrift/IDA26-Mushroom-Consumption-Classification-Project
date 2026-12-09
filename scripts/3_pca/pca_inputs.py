"""Step 3 PCA - the three input sets, shared by every script in this folder.

  numeric      the 10 numeric attributes (main set)
  personality  the 7 personality scores only
  with_onehot  the 10 numeric attributes + one-hot Country and Ethnicity,
               one dummy dropped per attribute (UK, WH) so the dummies are not
               exactly collinear (that would add a zero eigenvalue)
Every set is standardised, i.e. PCA works on the correlation matrix.
"""
from __future__ import annotations

import pandas as pd

from mushrooms.common import NUMERIC_FEATURES

PERSONALITY = ["Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsivity", "SS"]
SETS = ["numeric", "personality", "with_onehot"]


def input_set(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "numeric":
        return df[NUMERIC_FEATURES].astype(float)
    if name == "personality":
        return df[PERSONALITY].astype(float)
    if name == "with_onehot":
        X = df[NUMERIC_FEATURES].astype(float)
        for c, drop in [("Country", "UK"), ("Ethnicity", "WH")]:
            d = pd.get_dummies(df[c], prefix=c, dtype=float).drop(columns=f"{c}_{drop}")
            X = pd.concat([X, d], axis=1)
        return X
    raise ValueError(f"unknown input set {name!r}; choose from {SETS}")
