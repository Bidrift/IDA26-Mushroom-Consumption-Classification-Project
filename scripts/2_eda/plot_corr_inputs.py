"""Step 2 EDA - heatmap of the Spearman matrix from table_corr_inputs.py.

    python scripts/2_eda/plot_corr_inputs.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from mushrooms.common import FIGURES_DIR, TABLES_DIR, ensure_parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=TABLES_DIR / "2_eda_corr_inputs.csv", help="square correlation matrix")
    p.add_argument("--output", default=FIGURES_DIR / "2_eda_corr_inputs.png", help="output image")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(C: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6.6))
    mask = np.triu(np.ones_like(C, dtype=bool), k=1)
    sns.heatmap(C, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                annot_kws={"fontsize": 7.5}, linewidths=1, linecolor="white", square=True,
                cbar_kws={"shrink": 0.7, "label": "Spearman ρ"}, ax=ax)
    ax.set_title("Correlation among the inputs", loc="left")
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(pd.read_csv(a.input, index_col=0))
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
