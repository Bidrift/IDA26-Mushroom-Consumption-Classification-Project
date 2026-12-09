"""Step 2 EDA - Spearman correlation among the inputs: clean.csv in, matrix out.

Uses the 10 numeric attributes plus 0/1 indicators for the two largest
countries (UK, US) and for white ethnicity, so every model input is covered
without listing every dummy. Spearman, because most columns are ordinal codes.

    python scripts/2_eda/table_corr_inputs.py
"""
from __future__ import annotations

import argparse

import pandas as pd

from mushrooms.common import CLEAN_CSV, NUMERIC_FEATURES, TABLES_DIR, ensure_parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=TABLES_DIR / "2_eda_corr_inputs.csv", help="output csv (square matrix)")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def input_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC_FEATURES].copy()
    X["Country_UK"] = (df["Country"] == "UK").astype(int)
    X["Country_US"] = (df["Country"] == "US").astype(int)
    X["Ethnicity_WH"] = (df["Ethnicity"] == "WH").astype(int)
    return X


def make_table(df: pd.DataFrame) -> pd.DataFrame:
    return input_matrix(df).corr(method="spearman")


def main() -> None:
    a = parse_args()
    table = make_table(pd.read_csv(a.input)).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out)
    upper = table.where(pd.DataFrame(
        [[i < j for j in range(len(table))] for i in range(len(table))], index=table.index, columns=table.columns))
    print("strongest pairs:\n", upper.stack().sort_values(key=abs, ascending=False).head(8).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
