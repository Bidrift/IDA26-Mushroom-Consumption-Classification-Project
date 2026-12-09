"""Step 6 (Tim) - logistic regression coefficients with their spread over 50 folds.

Dot = mean coefficient (log-odds per 1 SD, or for a one-hot group), line =
2.5-97.5 percentile over the outer folds. Orange: more likely a user.

    python scripts/5_models/plot_logreg_coefficients.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mushrooms.common import FIGURES_DIR, TABLES_DIR, ensure_parent

UP, DOWN, MUTED, GRID = "#eb6834", "#2a78d6", "#52514e", "#e4e3df"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=TABLES_DIR / "5_logreg_coefficients.csv")
    p.add_argument("--output", default=FIGURES_DIR / "5_logreg_coefficients.png")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(t: pd.DataFrame) -> plt.Figure:
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(t) + 1.4))
    for i, r in t.iterrows():
        col = UP if r.mean_coef > 0 else DOWN
        ax.plot([r.q025, r.q975], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.scatter(r.mean_coef, i, color=col, s=40, zorder=3, edgecolor="white", linewidth=1)
        ax.text(max(r.q975, r.mean_coef) + 0.05, i, f"OR {r.odds_ratio:.2f}", va="center", fontsize=8, color=MUTED)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(t.index, t.feature)
    ax.set_xlabel("coefficient (change in log-odds of being a user; numeric: per 1 SD)")
    ax.set_title("Logistic regression: what pushes the prediction towards 'user'\n"
                 "dot = mean over 50 outer folds, line = 95% of folds", loc="left", fontsize=10)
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
