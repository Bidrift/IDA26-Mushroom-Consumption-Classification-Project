"""TEMPLATE - one table: csv in, csv out.

Copy into your step folder and rename, e.g.
    cp scripts/templates/table_template.py scripts/2_eda/table_summary_by_target.py

Then edit only the parts marked EDIT. Run from anywhere:
    python scripts/2_eda/table_summary_by_target.py \
        --input data/clean.csv --output results/tables/2_eda_summary_by_target.csv

Rules: one script = one table; never hard-code paths; output name starts with
the step number. Round numbers here, not by hand in the report.
"""
from __future__ import annotations

import argparse

import pandas as pd

from mushrooms.common import CLEAN_CSV, NUMERIC_FEATURES, TABLES_DIR, TARGET, ensure_parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=TABLES_DIR / "template_table.csv",  # EDIT default name
                   help="output csv")
    p.add_argument("--decimals", type=int, default=3)
    return p.parse_args()


def make_table(df: pd.DataFrame) -> pd.DataFrame:
    """EDIT: compute and return the table."""
    return df.groupby(TARGET)[NUMERIC_FEATURES].mean().T.rename(
        columns={0: "mean_non_user", 1: "mean_user"})


def main() -> None:
    a = parse_args()
    df = pd.read_csv(a.input)
    table = make_table(df).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out)
    print(table.to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
