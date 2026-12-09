# IDA26 – Who uses magic mushrooms?

Binary classification: predict whether a person has used magic mushrooms from 12 attributes
(demographics + personality scores) in the Fehrman et al. drug consumption data (1877 people after cleaning).
Target: used in the last decade (CL2–CL6) vs not, 36.6 % users.

Deadlines: presentation 14 or 17 Dec 2026 (15 + 5 min) · PDF report on Canvas by 20 Dec 2026 23:59.

## Setup (once)

```bash
git clone <repo-url> && cd IDA26-Mushroom-Consumption-Classification-Project
python3 -m venv .venv                 # Python 3.10 or newer
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt       # pinned versions + the project package (editable)
```

`pip install -r requirements.txt` also installs `src/mushrooms` in editable mode, so
`from mushrooms.common import ...` works in every script and notebook, from any folder.
In Jupyter / VS Code pick the `.venv` interpreter as the kernel.

## Folder layout

```
data/
  original.csv            raw download, never edited
  clean.csv               step 1 output: 12 attributes + target y        (committed)
  folds.csv               step 1 output: shared CV folds                 (committed)
src/mushrooms/
  common.py               paths, column lists, loaders, shared helpers   (change only after telling the group)
scripts/
  templates/              copy these to start a new script
    plot_template.py        csv in -> figure out
    table_template.py       csv in -> csv out
    model_template.py       clean.csv + folds.csv in -> pred_<model>.csv out
  1_prepare/prepare.py    Yassine   original.csv -> clean.csv + folds.csv
  2_eda/                  Tim       EDA figures and tables
  3_pca/                  Tim       Kaiser, broken stick, condition number 10, scree plot
  4_one_attribute/        Pun       best threshold rule per attribute (baseline)
  5_models/               everyone  one model each
  6_compare/              Tim       metrics + paired t-tests over all pred files
notebooks/
  template.ipynb          copy to <step>_<topic>_<name>.ipynb; for exploring only
results/
  figures/                <step>_<name>.png / .pdf
  tables/                 <step>_<name>.csv
  predictions/            pred_<model>.csv
docs/
  preprocessing.md        every step 1 choice and its reason
```

## Working conventions

1. **Scripts make the results, notebooks explore.** Every figure or table used in the slides or
   report comes from a script in `scripts/<step>/`, so anyone can rebuild it with one command.
2. **Start from a template.** Copy one from `scripts/templates/`, rename it, and edit only the parts
   marked `EDIT`. Every script takes `--input` / `--output` (models: `--data`, `--folds`, `--output`),
   so nothing is hard-coded.
3. **Name outputs by step:** `results/figures/2_eda_oscore_by_target.png`,
   `results/tables/4_one_attribute_baseline.csv`, `results/predictions/pred_logreg.csv`.
4. **Load data through `mushrooms.common`** (`load_clean()`, `load_folds()`, `FEATURES`, `TARGET`), not
   with your own column lists.
5. **Clear notebook outputs before committing.** Commit small, on your own branch, merge to `main`.

Examples:

```bash
cp scripts/templates/plot_template.py scripts/2_eda/plot_oscore_by_target.py
python scripts/2_eda/plot_oscore_by_target.py --input data/clean.csv \
    --output results/figures/2_eda_oscore_by_target.png --column Oscore

cp scripts/templates/model_template.py scripts/5_models/model_logreg.py   # edit NAME, pipeline, GRID
python scripts/5_models/model_logreg.py --quick      # smoke test: 1 repeat, ~10 s
python scripts/5_models/model_logreg.py              # full run: 5 x 10 outer folds
```

## Shared rules (so the models are comparable)

| # | Rule | Where it lives |
|---|------|----------------|
| 1 | Target: `y = 1` if Mushrooms ≥ CL2 (decade-based, as in Fehrman et al.), 36.6 % users | `clean.csv` |
| 2 | Semer over-claimers removed (8 people) | `clean.csv` |
| 3 | Inputs: the 12 attributes only, never other drugs, `Mushrooms_level` or the `*_raw` columns. Country/Ethnicity groups under 50 people are merged into `OT` | `FEATURES` in `common.py` |
| 4 | One set of folds: stratified 10-fold × 5 repeats, seed 42 | `folds.csv` |
| 5 | Main metric balanced accuracy; also report sensitivity, specificity, AUC | comparison script |
| 6 | Tuning, scaling, one-hot encoding and the decision threshold are fitted on the training part only (nested CV) | `model_template.py` |
| 7 | One prediction file per model: `repeat, fold, row_id, y_true, score, y_pred, threshold, params` | `model_template.py` |
| 8 | One comparison script computes all metrics and paired t-tests (Nadeau–Bengio correction) | `scripts/6_compare/` |

## Compare the models

Save your predictions as `results/predictions/pred_<model>.csv` (rule 7), then run

```bash
bash scripts/6_compare/run_all.sh
```

It picks up every `pred_*.csv`, refuses files that do not use the shared folds or the current
`clean.csv`, and adds a dummy baseline (BA = 0.5). Name the one-attribute baseline
`pred_one_attribute.csv`. Outputs: `6_compare_summary.csv` (mean ± SD per model),
`6_compare_pairwise.csv` (every pair: BA difference, paired t-test, Nadeau–Bengio p, Holm-adjusted),
`6_compare_per_fold.csv`, and figures `6_compare_folds.png`, `6_compare_roc.png`.

## Rebuild the data

```bash
python scripts/1_prepare/prepare.py            # decade-based target (CL2), groups < 50 merged
python scripts/1_prepare/prepare.py --cut 1    # 'ever used' target, for a sensitivity check
```

## Data source

Fehrman, E., Egan, V., Mirkes, E. M. *Drug consumption, collected online March 2011 to March 2012,
English-speaking countries.* University of Leicester,
[figshare](https://figshare.le.ac.uk/collections/Drug_consumption_collected_online_in_2011-2012/4337687), CC BY 4.0.
