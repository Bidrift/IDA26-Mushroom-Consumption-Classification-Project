"""Step 6 (comparison) - mean ROC curve of every model.

A ROC curve per outer fold (scores are only comparable within a fold), then the
true-positive rate averaged over the 50 folds at each false-positive rate. The
dot marks the mean (1 - Sp, Se) actually reached with each model's chosen thresholds.

    python scripts/6_compare/plot_compare_roc.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).parent))
from compare_utils import load_predictions, model_colour, model_order, per_fold  # noqa: E402

from mushrooms.common import CLEAN_CSV, FIGURES_DIR, FOLDS_CSV, PREDICTIONS_DIR, ensure_parent  # noqa: E402

MUTED, GRID = "#52514e", "#e4e3df"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred-dir", default=PREDICTIONS_DIR)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--output", default=FIGURES_DIR / "6_compare_roc.png")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def mean_roc(p, grid):
    tprs = []
    for _, g in p.groupby(["repeat", "fold"]):
        fpr, tpr, _ = roc_curve(g.y_true, g.score)
        t = np.interp(grid, fpr, tpr); t[0] = 0.0
        tprs.append(t)
    return np.mean(tprs, axis=0)


def make_figure(preds) -> plt.Figure:
    pf = per_fold(preds)
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    for i, m in enumerate(model_order(pf)):
        c = model_colour(m, i)
        auc = pf.loc[pf.model == m, "AUC"].mean()
        ax.plot(grid, mean_roc(preds[m], grid), color=c, lw=2, label=f"{m} (AUC {auc:.3f})")
        se, sp = pf.loc[pf.model == m, ["sensitivity", "specificity"]].mean()
        ax.scatter([1 - sp], [se], s=60, color=c, edgecolor="white", lw=2, zorder=4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.set_xlabel("false-positive rate (1 - specificity)")
    ax.set_ylabel("true-positive rate (sensitivity)")
    ax.set_title("Mean ROC over 50 outer folds\n(dot = chosen threshold)", loc="left")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(load_predictions(a.pred_dir, a.data, a.folds))
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
