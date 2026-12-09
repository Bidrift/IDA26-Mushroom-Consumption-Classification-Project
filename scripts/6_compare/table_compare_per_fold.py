"""Step 6 (comparison) - every model's metrics on every outer fold.

Reads all results/predictions/pred_*.csv and writes one row per
(model, repeat, fold): balanced accuracy, Se, Sp, min(Se, Sp), AUC.

    python scripts/6_compare/table_compare_per_fold.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compare_utils import load_predictions, per_fold  # noqa: E402

from mushrooms.common import CLEAN_CSV, FOLDS_CSV, PREDICTIONS_DIR, TABLES_DIR, ensure_parent  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred-dir", default=PREDICTIONS_DIR)
    p.add_argument("--data", default=CLEAN_CSV)
    p.add_argument("--folds", default=FOLDS_CSV)
    p.add_argument("--output", default=TABLES_DIR / "6_compare_per_fold.csv")
    p.add_argument("--decimals", type=int, default=4)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    table = per_fold(load_predictions(a.pred_dir, a.data, a.folds)).round(a.decimals)
    out = ensure_parent(a.output)
    table.to_csv(out, index=False)
    print(table.groupby("model").size().to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
