"""Step 2 EDA - strength of each attribute's link with the target.

Reads table_target_association.py output: point-biserial r for numeric
attributes (signed), Cramer's V for Country/Ethnicity (unsigned, grey).

    python scripts/2_eda/plot_target_association.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mushrooms.common import FIGURES_DIR, TABLES_DIR, ensure_parent

NON_USER, USER, MUTED, GRID = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=TABLES_DIR / "2_eda_target_association.csv", help="association table")
    p.add_argument("--output", default=FIGURES_DIR / "2_eda_target_association.png", help="output image")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(t: pd.DataFrame) -> plt.Figure:
    t = t.sort_values("strength").reset_index(drop=True)
    colors = [MUTED if ty == "nominal" else (USER if v > 0 else NON_USER) for ty, v in zip(t.type, t.value)]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(t.index, t.value, color=colors, height=0.7, edgecolor="white", linewidth=2)
    for i, r in t.iterrows():
        txt = f"{r.value:+.2f}" if r.type == "numeric" else f"V = {r.value:.2f}"
        if r.p_value >= 0.001:
            txt += f"  (p = {r.p_value:.2g})"
        ax.text(r.value + (0.01 if r.value >= 0 else -0.01), i, txt, va="center",
                ha="left" if r.value >= 0 else "right", fontsize=8.5)
    ax.set_yticks(t.index, t.feature)
    ax.axvline(0, color=MUTED, lw=0.8)
    lim = max(0.6, t.value.abs().max() + 0.15)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("point-biserial r with y (numeric) or Cramér's V (nominal)")
    ax.set_title("How strongly each attribute is linked to mushroom use\n"
                 "orange: higher value, more users · blue: higher value, fewer users · grey: nominal",
                 loc="left", fontsize=10)
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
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
