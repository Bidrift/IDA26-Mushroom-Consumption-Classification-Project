"""Step 6 (Tim) - how sensitivity and specificity trade off with the threshold.

Out-of-fold scores of each repeat (every person scored once) give one curve
per repeat; the lines show the mean over the 5 repeats. The shaded band marks
the range of thresholds the model actually chose on its training parts.

    python scripts/5_models/plot_logreg_threshold.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mushrooms.common import FIGURES_DIR, PREDICTIONS_DIR, ensure_parent

SE, SP, BA, MUTED, GRID = "#eb6834", "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", default=PREDICTIONS_DIR / "pred_logreg.csv")
    p.add_argument("--output", default=FIGURES_DIR / "5_logreg_threshold.png")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(pred: pd.DataFrame) -> plt.Figure:
    grid = np.linspace(0.05, 0.95, 181)
    se, sp = [], []
    for _, g in pred.groupby("repeat"):
        pos, neg = g.score[g.y_true == 1].to_numpy(), g.score[g.y_true == 0].to_numpy()
        se.append([(pos > t).mean() for t in grid]); sp.append([(neg <= t).mean() for t in grid])
    se, sp = np.mean(se, axis=0), np.mean(sp, axis=0)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lo, hi = pred.threshold.min(), pred.threshold.max()
    ax.axvspan(lo, hi, color=GRID, alpha=0.8, lw=0)
    ax.text((lo + hi) / 2, 0.03, "thresholds\nchosen", ha="center", fontsize=8, color=MUTED)
    ax.plot(grid, se, color=SE, lw=2, label="sensitivity (users found)")
    ax.plot(grid, sp, color=SP, lw=2, label="specificity (non-users cleared)")
    ax.plot(grid, (se + sp) / 2, color=BA, lw=1.5, ls="--", label="balanced accuracy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 1.02)
    ax.set_xlabel("threshold on the predicted probability of being a user")
    ax.set_title("Moving the threshold trades found users for false alarms", loc="left", pad=24)
    ax.grid(color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(pd.read_csv(a.pred))
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
