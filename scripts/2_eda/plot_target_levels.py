"""Step 2 EDA - how many people are at each Mushrooms level CL0-CL6.

Bars coloured by the target they fall into (CL0-CL1 non-user, CL2-CL6 user),
so the figure explains the decade-based cut.

    python scripts/2_eda/plot_target_levels.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from mushrooms.common import CLEAN_CSV, FIGURES_DIR, TARGET, TARGET_LEVEL, ensure_parent

NON_USER, USER, INK, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#e4e3df"
LEVELS = ["CL0\nnever", "CL1\n>10 years", "CL2\nlast decade", "CL3\nlast year",
          "CL4\nlast month", "CL5\nlast week", "CL6\nlast day"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--output", default=FIGURES_DIR / "2_eda_target_levels.png", help="output image")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(df: pd.DataFrame) -> plt.Figure:
    counts = df[TARGET_LEVEL].value_counts().reindex(range(7), fill_value=0)
    target_of = df.groupby(TARGET_LEVEL)[TARGET].max().reindex(range(7)).fillna(1)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(counts.index, counts.values, width=0.75, edgecolor="white", linewidth=2,
           color=[USER if target_of[i] == 1 else NON_USER for i in counts.index])
    for i, v in counts.items():
        ax.text(i, v + 15, str(v), ha="center", fontsize=9, color=INK)
    y = df[TARGET]
    ax.legend(handles=[Patch(color=NON_USER, label=f"non-user (y = 0): {int((1 - y).sum())}, {1 - y.mean():.1%}"),
                       Patch(color=USER, label=f"user (y = 1): {int(y.sum())}, {y.mean():.1%}")], frameon=False)
    ax.set_xticks(range(7), LEVELS, fontsize=8.5)
    ax.set_ylabel("respondents")
    ax.set_title(f"Last use of magic mushrooms (n = {len(df)})", loc="left")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(pd.read_csv(a.input))
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
