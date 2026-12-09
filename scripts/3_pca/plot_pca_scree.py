"""Step 3 PCA - scree plots with the three rules, one panel per input set.

Bars: share of variance of each component. Lines: broken stick l_k (orange),
Kaiser mean 1/m (dashed grey), condition-number bound largest/10 (dotted purple).

    python scripts/3_pca/plot_pca_scree.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mushrooms.common import FIGURES_DIR, TABLES_DIR, ensure_parent

BAR, STICK, MUTED, PURPLE, GRID = "#2a78d6", "#eb6834", "#52514e", "#8a5cd1", "#e4e3df"
TITLES = {"numeric": "10 numeric attributes (main)", "personality": "7 personality scores",
          "with_onehot": "numeric + one-hot Country, Ethnicity"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=TABLES_DIR / "3_pca_eigenvalues.csv", help="table from table_pca_eigenvalues.py")
    p.add_argument("--dimension", default=TABLES_DIR / "3_pca_dimension.csv", help="table from table_pca_dimension.py")
    p.add_argument("--output", default=FIGURES_DIR / "3_pca_scree.png", help="output image")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(ev: pd.DataFrame, dim: pd.DataFrame) -> plt.Figure:
    sets = list(dict.fromkeys(ev.input_set))
    widths = [int(ev[ev.input_set == s].m.iloc[0]) + 2 for s in sets]
    fig, axes = plt.subplots(1, len(sets), figsize=(15, 4.3), gridspec_kw={"width_ratios": widths})
    d = dim.set_index("input_set")
    for ax, s in zip(axes, sets):
        g = ev[ev.input_set == s].sort_values("component")
        m = int(g.m.iloc[0])
        ax.bar(g.component, g.share, color=BAR, width=0.7, edgecolor="white", linewidth=2, label="share of variance")
        ax.plot(g.component, g.broken_stick, color=STICK, marker="o", ms=4, lw=2, label="broken stick")
        ax.axhline(1 / m, color=MUTED, ls="--", lw=1.2, label="Kaiser: mean = 1/m")
        ax.axhline(g.share.iloc[0] / 10, color=PURPLE, ls=":", lw=1.6, label="condition number: largest / 10")
        ax.set_xticks(g.component)
        ax.set_xlabel("principal component")
        r = d.loc[s]
        ax.set_title(f"{TITLES.get(s, s)}\nKaiser {int(r['Kaiser'])} · broken stick {int(r['Broken stick'])} · "
                     f"condition {int(r['Condition number (10)'])}", loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("share of total variance")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(pd.read_csv(a.input), pd.read_csv(a.dimension))
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
