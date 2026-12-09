"""Step 2 EDA - share of users in each demographic group with 95% intervals.

Reads the table from table_demographics_by_target.py. One panel per attribute;
--raw shows the original Country/Ethnicity codes (before merging small groups)
instead of the merged ones used by the models.

    python scripts/2_eda/plot_demographics_by_target.py
    python scripts/2_eda/plot_demographics_by_target.py --raw \
        --output results/figures/2_eda_demographics_by_target_raw.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mushrooms.common import FIGURES_DIR, TABLES_DIR, ensure_parent

USER, INK, MUTED, GRID = "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
NAMES = {"UK": "UK", "US": "USA", "CA": "Canada", "AU": "Australia", "IE": "Ireland", "NZ": "New Zealand",
         "WH": "White", "AS": "Asian", "BL": "Black", "BA": "Mixed black/asian", "WA": "Mixed white/asian",
         "WB": "Mixed white/black"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=TABLES_DIR / "2_eda_demographics_by_target.csv",
                   help="table from table_demographics_by_target.py")
    p.add_argument("--output", default=FIGURES_DIR / "2_eda_demographics_by_target.png", help="output image")
    p.add_argument("--raw", action="store_true", help="show original Country/Ethnicity codes")
    p.add_argument("--overall", type=float, default=None, help="overall user share (default: from Gender rows)")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(t: pd.DataFrame, raw: bool, overall: float | None) -> plt.Figure:
    attrs = ["Age", "Gender", "Education"] + (["Country_raw", "Ethnicity_raw"] if raw else ["Country", "Ethnicity"])
    if overall is None:
        g = t[t.attribute == "Gender"]
        overall = g.users.sum() / g.n.sum()
    widths = [len(t[t.attribute == c]) + 1 for c in attrs]
    fig, axes = plt.subplots(1, len(attrs), figsize=(16, 4.6), gridspec_kw={"width_ratios": widths})
    for ax, c in zip(axes, attrs):
        s = t[t.attribute == c].reset_index(drop=True)
        ax.bar(s.index, s.user_share, color=USER, width=0.7, edgecolor="white", linewidth=2)
        ax.errorbar(s.index, s.user_share, yerr=[s.user_share - s.ci_low, s.ci_high - s.user_share],
                    fmt="none", ecolor=INK, lw=1, capsize=2)
        ax.axhline(overall, color=MUTED, ls="--", lw=1)
        labels = [f"{NAMES.get(g, g)} ({n})" for g, n in zip(s.group, s.n)]
        ax.set_xticks(s.index, labels, rotation=45, ha="right", fontsize=8)
        name = c.replace("_raw", " (original codes)")
        p = s.chi2_p.iloc[0]
        ax.set_title(f"{name}\nchi² " + ("p < 0.001" if p < 0.001 else f"p = {p:.2g}"), fontsize=10, loc="left")
        ax.set_ylim(0, 1); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("share of users")
    fig.text(0.5, -0.07, f"Bars: share of users with 95% Wilson interval; (n) = people in the group; "
             f"dashed line: overall share {overall:.2f}.", ha="center", color=MUTED, fontsize=9)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(pd.read_csv(a.input), a.raw, a.overall)
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
