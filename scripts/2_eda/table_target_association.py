"""Step 2 EDA - association of each of the 12 attributes with the target.

Numeric attributes: point-biserial correlation r with y (sign = direction) and
its p-value. Nominal attributes (Country, Ethnicity): Cramer's V and the
chi-square p-value (no sign). |r| and V are both on a 0-1 scale, so the table
can be sorted by 'strength'.

    python scripts/2_eda/table_target_association.py
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from mushrooms.common import (CATEGORICAL_FEATURES, CLEAN_CSV, NUMERIC_FEATURES, TABLES_DIR,
                              TARGET, ensure_parent)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=TABLES_DIR / "2_eda_target_association.csv", help="output csv")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def make_table(df: pd.DataFrame) -> pd.DataFrame:
    y = df[TARGET]
    rows = []
    for c in NUMERIC_FEATURES:
        r, p = stats.pointbiserialr(y, df[c])
        rows.append({"feature": c, "type": "numeric", "measure": "point-biserial r",
                     "value": r, "strength": abs(r), "p_value": p})
    for c in CATEGORICAL_FEATURES:
        tab = pd.crosstab(df[c], y)
        chi2, p, _, _ = stats.chi2_contingency(tab, correction=False)
        v = np.sqrt(chi2 / (tab.to_numpy().sum() * (min(tab.shape) - 1)))
        rows.append({"feature": c, "type": "nominal", "measure": "Cramer's V",
                     "value": v, "strength": v, "p_value": p})
    return pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)


def main() -> None:
    a = parse_args()
    table = make_table(pd.read_csv(a.input))
    table["p_value"] = table["p_value"].map(lambda v: float(f"{v:.3g}"))
    table = table.round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
