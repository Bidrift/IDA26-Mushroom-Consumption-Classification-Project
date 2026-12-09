"""Step 5 baseline - a model that ignores every attribute: pred_dummy.csv.

Score = share of users in the training part (the same for everyone), so it
cannot rank people: balanced accuracy 0.5 and AUC 0.5 on every fold. Any real
model must beat it. Same folds and output format as the other models.

    python scripts/5_models/model_dummy.py
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from mushrooms.common import (CLEAN_CSV, FOLDS_CSV, PREDICTIONS_DIR, TARGET, best_threshold, ensure_parent,
                              iter_folds, load_clean, load_folds)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--output", default=PREDICTIONS_DIR / "pred_dummy.csv")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    df, folds = load_clean(a.data), load_folds(a.folds)
    y = df[TARGET].to_numpy()
    rows = []
    for rep, fold, tr, te in iter_folds(folds, len(df)):
        prior = y[tr].mean()
        t = best_threshold(y[tr], np.full(len(tr), prior))
        s = np.full(len(te), prior)
        rows.append(pd.DataFrame({"repeat": rep, "fold": fold, "row_id": df["row_id"].to_numpy()[te],
                                  "y_true": y[te], "score": s, "y_pred": (s > t).astype(int),
                                  "threshold": t, "params": json.dumps({})}))
    out = ensure_parent(a.output)
    pd.concat(rows, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
