"""Step 2 EDA - distribution of the 7 personality scores, users vs non-users.

Split violins, one panel per score, in the order of the effects table
(largest |Cohen's d| first); d is printed in each panel title.

    python scripts/2_eda/plot_personality_by_target.py
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from mushrooms.common import CLEAN_CSV, FIGURES_DIR, TABLES_DIR, TARGET, ensure_parent

NON_USER, USER, MUTED, GRID = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"
NAMES = {"Nscore": "Neuroticism", "Escore": "Extraversion", "Oscore": "Openness",
         "Ascore": "Agreeableness", "Cscore": "Conscientiousness",
         "Impulsivity": "Impulsivity", "SS": "Sensation seeking"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=CLEAN_CSV, help="input csv (default: data/clean.csv)")
    p.add_argument("--effects", default=TABLES_DIR / "2_eda_personality_effects.csv",
                   help="table from table_personality_effects.py")
    p.add_argument("--output", default=FIGURES_DIR / "2_eda_personality_by_target.png", help="output image")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def make_figure(df: pd.DataFrame, eff: pd.DataFrame) -> plt.Figure:
    df = df.assign(group=df[TARGET].map({0: "Non-user", 1: "User"}), x="")
    fig, axes = plt.subplots(1, len(eff), figsize=(2.2 * len(eff), 3.9))
    for ax, (_, r) in zip(axes, eff.iterrows()):
        sns.violinplot(data=df, x="x", y=r.feature, hue="group", hue_order=["Non-user", "User"],
                       split=True, inner="quart", linewidth=0.8, cut=0, legend=False,
                       palette={"Non-user": NON_USER, "User": USER}, ax=ax)
        ax.set_title(f"{NAMES[r.feature]}\nd = {r.cohen_d:+.2f}", fontsize=10, loc="left")
        ax.set_xlabel(""); ax.set_ylabel("raw score" if ax is axes[0] else "")
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
    fig.legend(handles=[Patch(color=NON_USER, label="Non-user"), Patch(color=USER, label="User")],
               frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.07))
    fig.text(0.5, -0.03, "Sorted by |Cohen's d| (user minus non-user, pooled SD). Dashed lines: quartiles. "
             "Scales differ: NEO-FFI-R 12-60, impulsivity 0-9, sensation seeking 0-10.",
             ha="center", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    return fig


def main() -> None:
    a = parse_args()
    fig = make_figure(pd.read_csv(a.input), pd.read_csv(a.effects))
    out = ensure_parent(a.output)
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
