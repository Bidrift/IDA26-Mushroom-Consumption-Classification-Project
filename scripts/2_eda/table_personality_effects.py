"""Step 2 EDA - personality scores by target: clean.csv in, table out.

For each of the 7 personality scores: mean and SD for users and non-users,
Cohen's d (user minus non-user, pooled SD) and the Mann-Whitney U p-value.
Sorted by |d|. Used by plot_personality_by_target.py and the report.

    python scripts/2_eda/table_personality_effects.py
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from mushrooms.common import CLEAN_CSV, TABLES_DIR, TARGET, ensure_parent

PERSONALITY = ["Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsivity", "SS"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=TABLES_DIR / "2_eda_personality_effects.csv", help="output csv")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def make_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in PERSONALITY:
        a, b = df.loc[df[TARGET] == 1, c], df.loc[df[TARGET] == 0, c]
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        rows.append({"feature": c, "mean_user": a.mean(), "sd_user": a.std(),
                     "mean_non_user": b.mean(), "sd_non_user": b.std(),
                     "cohen_d": (a.mean() - b.mean()) / pooled,
                     "mannwhitney_p": stats.mannwhitneyu(a, b).pvalue})
    t = pd.DataFrame(rows)
    return t.reindex(t.cohen_d.abs().sort_values(ascending=False).index).reset_index(drop=True)


def main() -> None:
    a = parse_args()
    table = make_table(pd.read_csv(a.input)).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
