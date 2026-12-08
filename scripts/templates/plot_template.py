"""TEMPLATE - one figure: csv in, image out.

Copy into your step folder and rename, e.g.
    cp scripts/templates/plot_template.py scripts/2_eda/plot_oscore_by_target.py

Then edit only the parts marked EDIT. Run from anywhere:
    python scripts/2_eda/plot_oscore_by_target.py \
        --input data/clean.csv --output results/figures/2_eda_oscore_by_target.png

Rules: one script = one figure; never hard-code paths; output name starts with
the step number (2_eda_..., 3_pca_...) so results/figures/ stays sorted.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")  # no window, works on servers and in CI
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from mushrooms.common import CLEAN_CSV, FIGURES_DIR, TARGET, ensure_parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=FIGURES_DIR / "template_plot.png",  # EDIT default name
                   help="output image (.png for slides, .pdf for the report)")
    p.add_argument("--dpi", type=int, default=200)
    # EDIT: add options your plot needs, e.g. which column to show
    p.add_argument("--column", default="Oscore", help="column to plot")
    return p.parse_args()


def make_figure(df: pd.DataFrame, column: str) -> plt.Figure:
    """EDIT: build and return the figure. Keep data loading and saving out of here."""
    df = df.assign(group=df[TARGET].map({0: "non-user", 1: "user"}))  # readable legend
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x=column, hue="group", hue_order=["non-user", "user"],
                 stat="density", common_norm=False, element="step", discrete=True, ax=ax)
    ax.set_title(f"{column} by mushroom use")
    ax.set_xlabel(column)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    sns.set_theme(style="whitegrid", context="notebook")
    df = pd.read_csv(a.input)
    fig = make_figure(df, a.column)
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
