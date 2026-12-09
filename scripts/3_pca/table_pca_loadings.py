"""Step 3 PCA - loadings of the first components of one input set.

Loadings = eigenvector * sqrt(eigenvalue), i.e. the correlation between each
standardised attribute and the component. Signs are fixed so that the largest
|loading| of every component is positive.

    python scripts/3_pca/table_pca_loadings.py                  # main set, 4 PCs
    python scripts/3_pca/table_pca_loadings.py --set personality --output results/tables/3_pca_loadings_personality.csv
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
    p.add_argument("--output", default=TABLES_DIR / "3_pca_loadings.csv", help="output csv")
    p.add_argument("--set", default="numeric", choices=SETS)
    p.add_argument("--n-components", type=int, default=4)
    p.add_argument("--decimals", type=int, default=3)
    return p.parse_args()


def make_table(df: pd.DataFrame, set_name: str, k: int) -> pd.DataFrame:
    X = input_set(df, set_name)
    pca = PCA(k).fit(StandardScaler().fit_transform(X))
    L = pca.components_.T * np.sqrt(pca.explained_variance_)
    L = L * np.sign(L[np.abs(L).argmax(axis=0), range(k)])
    return pd.DataFrame(L, index=X.columns, columns=[f"PC{i + 1}" for i in range(k)])


def main() -> None:
    a = parse_args()
    table = make_table(pd.read_csv(a.input), a.set, a.n_components).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out)
    print(table.to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
