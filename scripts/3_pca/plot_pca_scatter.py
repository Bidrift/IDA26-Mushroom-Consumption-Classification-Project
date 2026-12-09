"""Step 3 PCA - people on the first two components of the main input set, by target.

    python scripts/3_pca/plot_pca_scatter.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from mushrooms.common import CLEAN_CSV, FIGURES_DIR, TARGET, ensure_parent

sys.path.insert(0, str(Path(__file__).parent))
from pca_inputs import SETS, input_set  # noqa: E402

COL = {0: "#2a78d6", 1: "#eb6834"}
LBL = {0: "Non-user", 1: "User"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=FIGURES_DIR / "3_pca_scatter.png", help="output image")
    p.add_argument("--set", default="numeric", choices=SETS)
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(df: pd.DataFrame, set_name: str) -> plt.Figure:
    pca = PCA(2)
    P = pca.fit_transform(StandardScaler().fit_transform(input_set(df, set_name)))
    y = df[TARGET].to_numpy()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for c in (0, 1):
        ax.scatter(P[y == c, 0], P[y == c, 1], s=10, alpha=0.45, color=COL[c], label=LBL[c],
                   edgecolor="white", linewidth=0.3)
    r = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({r[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({r[1]:.1%} of variance)")
    fig.text(0.01, -0.02, "What each component means: results/tables/3_pca_loadings.csv", fontsize=8, color="#52514e")
    ax.set_title("People on the first two principal components", loc="left")
    ax.legend(frameon=False)
    ax.grid(color="#e4e3df"); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(pd.read_csv(a.input), a.set)
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
