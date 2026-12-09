"""Step 6 (comparison) - balanced accuracy of every model on each of the 50 outer folds.

One row per model (best on top): a dot per fold, a box for the spread, and the
mean as a label. The dashed line at 0.5 is guessing.

    python scripts/6_compare/plot_compare_folds.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_utils import load_predictions, model_colour, model_order, per_fold  # noqa: E402

from mushrooms.common import CLEAN_CSV, FIGURES_DIR, FOLDS_CSV, PREDICTIONS_DIR, ensure_parent  # noqa: E402

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred-dir", default=PREDICTIONS_DIR)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--metric", default="balanced_accuracy")
    p.add_argument("--output", default=FIGURES_DIR / "6_compare_folds.png")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(pf, metric: str) -> plt.Figure:
    order = model_order(pf)[::-1]  # best on top
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.7 * len(order)))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = pf.loc[pf.model == m, metric].to_numpy()
        c = model_colour(m, i)
        ax.boxplot(v, positions=[i], vert=False, widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=MUTED, lw=1), medianprops=dict(color=MUTED, lw=1),
                   whiskerprops=dict(color=MUTED, lw=1), capprops=dict(color=MUTED, lw=1))
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=16, color=c, alpha=0.75, lw=0, zorder=3)
        ax.text(max(v.max(), 0.5) + 0.01, i, f"mean {v.mean():.3f}", va="center", fontsize=9, color=INK)
    ax.axvline(0.5, color=MUTED, ls="--", lw=1)
    ax.set_yticks(range(len(order)), order)
    lo = min(0.45, pf[metric].min() - 0.02)
    ax.set_xlim(lo, min(1.0, pf[metric].max() + 0.09))
    ax.set_xlabel(f"{metric.replace('_', ' ')} on one outer fold (dashed line: guessing)")
    ax.set_title(f"Every model on the same 50 outer folds", loc="left")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(per_fold(load_predictions(a.pred_dir, a.data, a.folds)), a.metric)
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
