"""Step 3 PCA - linear dimension by the three rules: eigenvalue table in, summary out.

For each input set: number of attributes m, the dimension by Kaiser, broken
stick and condition number (10), and the share of variance each keeps.

    python scripts/3_pca/table_pca_dimension.py
"""
from __future__ import annotations

import argparse

import pandas as pd

from mushrooms.common import TABLES_DIR, ensure_parent

RULES = {"Kaiser": "kaiser", "Broken stick": "broken_stick_pass", "Condition number (10)": "condition_10"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=TABLES_DIR / "3_pca_eigenvalues.csv", help="table from table_pca_eigenvalues.py")
    p.add_argument("--output", default=TABLES_DIR / "3_pca_dimension.csv", help="output csv")
    p.add_argument("--decimals", type=int, default=3)
    return p.parse_args()


def make_table(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, g in ev.groupby("input_set", sort=False):
        g = g.sort_values("component")
        row = {"input_set": s, "m": int(g.m.iloc[0]), "first_pc_share": g.share.iloc[0]}
        for name, col in RULES.items():
            k = int(g[col].sum())
            row[name] = k
            row[f"{name} variance kept"] = g.share.iloc[:k].sum()
        rows.append(row)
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
