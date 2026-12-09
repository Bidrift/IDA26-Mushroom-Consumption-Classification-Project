"""Step 3 PCA - eigenvalue spectrum of every input set: clean.csv in, table out.

One row per (set, component): eigenvalue of the correlation matrix, its share
of the total (normalised to sum 1), cumulative share, the broken-stick length
l_k = (1/m) * sum_{i=k..m} 1/i, and whether the component passes each rule:
  Kaiser            eigenvalue above the mean (= 1 for a correlation matrix)
  Broken stick      every component up to k has share >= l_k
  Condition number  eigenvalue > largest / 10 (condition number of kept part <= 10)

    python scripts/3_pca/table_pca_eigenvalues.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from mushrooms.common import CLEAN_CSV, TABLES_DIR, ensure_parent

sys.path.insert(0, str(Path(__file__).parent))
from pca_inputs import SETS, input_set  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=TABLES_DIR / "3_pca_eigenvalues.csv", help="output csv")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def spectrum(X: pd.DataFrame) -> pd.DataFrame:
    Z = StandardScaler().fit_transform(X)
    pca = PCA().fit(Z)
    ev = pca.explained_variance_ * (len(Z) - 1) / len(Z)   # eigenvalues of the correlation matrix
    m = len(ev)
    share = ev / ev.sum()
    stick = np.array([(1 / np.arange(k, m + 1)).sum() / m for k in range(1, m + 1)])
    return pd.DataFrame({
        "component": np.arange(1, m + 1), "m": m, "eigenvalue": ev, "share": share,
        "cumulative_share": share.cumsum(), "broken_stick": stick,
        "kaiser": share > share.mean(),
        "broken_stick_pass": np.cumprod(share >= stick).astype(bool),
        "condition_10": ev > ev[0] / 10,
    })


def make_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([spectrum(input_set(df, s)).assign(input_set=s) for s in SETS], ignore_index=True)[
        ["input_set", "component", "m", "eigenvalue", "share", "cumulative_share", "broken_stick",
         "kaiser", "broken_stick_pass", "condition_10"]]


def main() -> None:
    a = parse_args()
    table = make_table(pd.read_csv(a.input)).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
