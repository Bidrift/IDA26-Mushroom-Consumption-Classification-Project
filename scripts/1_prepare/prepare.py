"""Step 1 - Prepare: data/original.csv -> data/clean.csv + data/folds.csv.

What it does (reasons in docs/preprocessing.md):
  1. Drops Semer over-claimers (anyone reporting use of the fictitious drug).
  2. Turns the coded attributes into numbers (Ag3 -> 3, S39 -> 39, I4 -> 4, ...);
     Country and Ethnicity keep their codes, but groups with fewer than
     --min-group people are merged into OT (other); the original codes stay in
     Country_raw / Ethnicity_raw for EDA only.
  3. Builds the binary target y from Mushrooms: y = 1 if level >= --cut
     (default 2: decade-based, the main definition of Fehrman et al.).
  4. Keeps only the 12 attributes (no other drug columns: they leak the answer).
  5. Writes stratified 10-fold x 5 repeats with a fixed seed to folds.csv.

Run from the repository root:
    python scripts/1_prepare/prepare.py
    python scripts/1_prepare/prepare.py --cut 1        # 'ever used' target instead
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from mushrooms.common import (
    CLEAN_CSV, FEATURES, FOLDS_CSV, ORIGINAL_CSV, ROW_ID, TABLES_DIR, TARGET,
    TARGET_LEVEL, ensure_parent,
)

CL_MEANING = {
    0: "never used", 1: "used over a decade ago", 2: "used in last decade",
    3: "used in last year", 4: "used in last month", 5: "used in last week",
    6: "used in last day",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=ORIGINAL_CSV, help="raw csv (default: data/original.csv)")
    p.add_argument("--clean-out", default=CLEAN_CSV, help="output clean csv")
    p.add_argument("--folds-out", default=FOLDS_CSV, help="output folds csv")
    p.add_argument("--balance-out", default=TABLES_DIR / "1_target_balance.csv",
                   help="output table: class balance for every possible cut")
    p.add_argument("--cut", type=int, choices=range(1, 7), default=2,
                   help="user = Mushrooms level >= CUT; default 2 (decade-based)")
    p.add_argument("--min-group", type=int, default=50,
                   help="Country/Ethnicity groups smaller than this are merged into OT")
    p.add_argument("--n-splits", type=int, default=10)
    p.add_argument("--n-repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def strip_code(s: pd.Series, prefix: str) -> pd.Series:
    """'Ag3' -> 3, 'SS07' -> 7, 'CL5' -> 5. Fails loudly on anything unexpected."""
    out = s.str.removeprefix(prefix)
    ok = out.str.fullmatch(r"\d+")
    assert ok.all(), f"unexpected codes in {s.name}: {sorted(set(s[~ok]))}"
    return out.astype(int)


def main() -> None:
    a = parse_args()
    raw = pd.read_csv(a.input, dtype=str)
    print(f"read {a.input}: {raw.shape[0]} rows x {raw.shape[1]} columns")

    # 1. Semer over-claimers
    semer = strip_code(raw["Semer"], "CL")
    df = raw[semer == 0].reset_index(drop=True)
    print(f"dropped {int((semer > 0).sum())} Semer over-claimers -> {len(df)} rows")

    # 2. Decode attributes
    clean = pd.DataFrame({ROW_ID: np.arange(len(df)), "ID": df["ID"].astype(int)})
    clean["Age"] = strip_code(df["Age"], "Ag")
    clean["Gender"] = df["Gender"].map({"F": 1, "M": 0})
    clean["Education"] = strip_code(df["Education"], "Ed")
    for c in ["Country", "Ethnicity"]:
        clean[c + "_raw"] = df[c]
        counts = df[c].value_counts()
        small = sorted(counts[counts < a.min_group].index)
        clean[c] = df[c].where(~df[c].isin(small), "OT")
        print(f"{c}: merged into OT (< {a.min_group} people): {small} -> "
              f"{clean[c].value_counts().to_dict()}")
    for c in ["Nscore", "Escore", "Oscore", "Ascore", "Cscore"]:
        clean[c] = strip_code(df[c], "S")
    clean["Impulsivity"] = strip_code(df["Impulsivity"], "I")
    clean["SS"] = strip_code(df["SS"], "SS")
    assert clean[FEATURES].notna().all().all(), "missing values after decoding"

    # 3. Target: show every cut for the report, use --cut (default 2)
    level = strip_code(df["Mushrooms"], "CL")
    rows = []
    for cut in range(1, 7):
        n_pos = int((level >= cut).sum())
        rows.append({"cut": cut, "user_means": f"CL{cut}-CL6 ({CL_MEANING[cut]} or more recent)",
                     "n_user": n_pos, "n_non_user": len(level) - n_pos,
                     "user_share": round(n_pos / len(level), 3)})
    balance = pd.DataFrame(rows)
    cut = a.cut
    balance["chosen"] = balance.cut == cut
    print("\nclass balance for each cut (user = level >= cut):")
    print(balance.to_string(index=False))
    balance.to_csv(ensure_parent(a.balance_out), index=False)

    clean[TARGET_LEVEL] = level
    clean[TARGET] = (level >= cut).astype(int)
    print(f"\ntarget: y = 1 if Mushrooms >= CL{cut}; users {clean[TARGET].sum()} / {len(clean)}"
          f" ({clean[TARGET].mean():.1%})")

    # 4. Keep only id, the 12 attributes, the raw nominal codes (EDA only) and the target
    clean = clean[[ROW_ID, "ID", *FEATURES, "Country_raw", "Ethnicity_raw", TARGET_LEVEL, TARGET]]
    clean.to_csv(ensure_parent(a.clean_out), index=False)
    print(f"wrote {a.clean_out}: {clean.shape[0]} rows x {clean.shape[1]} columns")

    # 5. Shared folds
    rskf = RepeatedStratifiedKFold(n_splits=a.n_splits, n_repeats=a.n_repeats, random_state=a.seed)
    fold_rows = []
    for k, (_, test) in enumerate(rskf.split(clean[FEATURES], clean[TARGET])):
        rep, fold = divmod(k, a.n_splits)
        fold_rows.append(pd.DataFrame({ROW_ID: test, "repeat": rep, "fold": fold}))
    folds = pd.concat(fold_rows).sort_values(["repeat", ROW_ID]).reset_index(drop=True)
    assert len(folds) == len(clean) * a.n_repeats
    folds.to_csv(ensure_parent(a.folds_out), index=False)
    print(f"wrote {a.folds_out}: {a.n_repeats} repeats x {a.n_splits} folds, seed {a.seed}")


if __name__ == "__main__":
    main()
