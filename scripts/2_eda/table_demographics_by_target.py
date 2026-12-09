"""Step 2 EDA - user share per demographic group: clean.csv in, table out.

For Age, Gender, Education, Country, Ethnicity (as used by the models) and the
original Country_raw / Ethnicity_raw codes (EDA only): number of people, users,
user share with a 95% Wilson interval, and the chi-square test p-value of the
attribute against the target.

    python scripts/2_eda/table_demographics_by_target.py
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from mushrooms.common import CLEAN_CSV, TABLES_DIR, TARGET, ensure_parent

ATTRIBUTES = ["Age", "Gender", "Education", "Country", "Ethnicity", "Country_raw", "Ethnicity_raw"]
LABELS = {
    "Age": {1: "18-24", 2: "25-34", 3: "35-44", 4: "45-54", 5: "55-64", 6: "65+"},
    "Gender": {0: "Male", 1: "Female"},
    "Education": {1: "Left <16", 2: "Left at 16", 3: "Left at 17", 4: "Left at 18", 5: "Some college",
                  6: "Prof. certificate", 7: "University degree", 8: "Masters", 9: "Doctorate"},
}
ORDER = {"Country": ["UK", "US", "CA", "AU", "OT"], "Ethnicity": ["WH", "OT"],
         "Country_raw": ["UK", "US", "CA", "AU", "IE", "NZ", "OT"],
         "Ethnicity_raw": ["WH", "AS", "BL", "BA", "WA", "WB", "OT"]}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=TABLES_DIR / "2_eda_demographics_by_target.csv", help="output csv")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def make_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ATTRIBUTES:
        p_chi = stats.chi2_contingency(pd.crosstab(df[c], df[TARGET]))[1]
        g = df.groupby(c)[TARGET].agg(["sum", "count"])
        for value in ORDER.get(c, sorted(g.index)):
            k, n = int(g.loc[value, "sum"]), int(g.loc[value, "count"])
            lo, hi = wilson(k, n)
            rows.append({"attribute": c, "code": value, "group": LABELS.get(c, {}).get(value, value),
                         "n": n, "users": k, "user_share": k / n, "ci_low": lo, "ci_high": hi,
                         "chi2_p": p_chi, "model_input": not c.endswith("_raw")})
    return pd.DataFrame(rows)


def main() -> None:
    a = parse_args()
    table = make_table(pd.read_csv(a.input)).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
