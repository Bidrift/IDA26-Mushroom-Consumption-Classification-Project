# Step 1 – Data preparation

`scripts/1_prepare/prepare.py` turns `data/original.csv` into `data/clean.csv` and
`data/folds.csv`. Running it again gives the same files byte for byte (fixed seed).

```bash
python scripts/1_prepare/prepare.py
```

## Source

Fehrman et al., *Drug consumption (quantified)*, collected online 2011–2012
([figshare collection](https://figshare.le.ac.uk/collections/Drug_consumption_collected_online_in_2011-2012/4337687)),
CC BY 4.0. The file used here is the version with category codes (`Ag3`, `Ed6`, `S39`, `CL0`…),
not the UCI version with CatPCA-quantified real numbers.

Raw file: 1885 respondents × 32 columns (ID, 12 attributes, 19 drugs). No missing values, no duplicate IDs.

## Steps and reasons

| # | Step | Result | Reason |
|---|------|--------|--------|
| 1 | Drop anyone who reports using **Semer** (any level above CL0) | 8 rows removed, 1877 left | Semer is a fictitious drug included to catch over-claimers. Their other answers are not trustworthy (shared rule 2). |
| 2 | Decode ordinal codes to integers: `Age` Ag1–Ag6 → 1–6, `Education` Ed1–Ed9 → 1–9 | integer columns | Both are ordered categories; integers keep the order so linear models, kNN and threshold rules can use it. |
| 3 | Decode test scores: `Nscore`…`Cscore` S12–S60 → 12–60, `Impulsivity` I0–I9 → 0–9, `SS` SS00–SS10 → 0–10 | integer columns | These are raw questionnaire scores, so the number is meaningful as it is. No scaling here: scaling is fitted inside each training fold (shared rule 6). |
| 4 | `Gender` F/M → 1/0 | integer column | Binary, so a 0/1 code loses nothing. |
| 5 | `Country` and `Ethnicity` kept as codes; groups with **fewer than 50 people merged into `OT`** (Country: IE 20, NZ 5 → OT; Ethnicity: AS, BA, BL, WA, WB → OT). Original codes kept in `Country_raw`, `Ethnicity_raw` | string columns: Country UK 1044, US 551, OT 143, CA 87, AU 52; Ethnicity WH 1715, OT 162 | Nominal, with no order, one-hot encoded inside each model pipeline by `make_preprocessor()`. With 3–20 people a group has only a handful of people per training fold, so its coefficient or split is noise. The rule depends only on group size, fixed before looking at mushroom use, so it does not use the target. Cost: non-white groups that differ from each other are pooled; their separate rates stay visible in EDA through the `_raw` columns. |
| 6 | Keep only the 12 attributes; drop the other 18 drug columns | 12 inputs | Other drug use is strongly linked to mushroom use and would not be known when screening a new person, so using it would leak the answer (shared rule 3). |
| 7 | Binary target `y` from `Mushrooms`: decade-based, CL2–CL6 = user | see below | The task is binary classification; the decade cut is the main definition of Fehrman et al. |
| 8 | Stratified 10-fold CV repeated 5 times, seed 42 → `folds.csv` | 50 outer splits | One shared set of folds so every model is tested on exactly the same rows and paired t-tests are valid (shared rule 4). Stratification keeps the user share at 36.4–36.7 % in every fold. |

## Target choice

`y = 1` if the respondent used mushrooms **in the last decade** (CL2–CL6), `y = 0` if never or
more than a decade ago (CL0–CL1). This is the decade-based definition used as the main one by
Fehrman et al. (the group agreed on it on 9 Dec). The six possible cuts:

| Cut | User means | Users | Non-users | User share |
|-----|------------|------:|----------:|-----------:|
| CL1 | used at least once (ever) | 895 | 982 | 47.7 % |
| **CL2** | **used in the last decade** | **687** | **1190** | **36.6 %** |
| CL3 | used in the last year | 428 | 1449 | 22.8 % |
| CL4 | used in the last month | 156 | 1721 | 8.3 % |
| CL5 | used in the last week | 42 | 1835 | 2.2 % |
| CL6 | used in the last day | 3 | 1874 | 0.2 % |

(After removing the 8 Semer over-claimers. Also saved as `results/tables/1_target_balance.csv`.)

36.6 % users is a mild imbalance; balanced accuracy (shared rule 5) and the threshold tuned on
the training part (rule 6) handle it. CL1 ("ever used", the most balanced cut) can be used as a
sensitivity check with `python scripts/1_prepare/prepare.py --cut 1`; everything downstream reads
`y` from `clean.csv`, so no other code changes.

## Output files

`data/clean.csv` – 1877 rows, one per respondent:

| Column | Type | Meaning |
|--------|------|---------|
| `row_id` | int | 0…1876, position in the file; `folds.csv` refers to it |
| `ID` | int | ID in the original file |
| `Age` | 1–6 | 18–24, 25–34, 35–44, 45–54, 55–64, 65+ |
| `Gender` | 0/1 | 1 = female, 0 = male |
| `Education` | 1–9 | left school before 16, at 16, at 17, at 18, some college no degree, professional certificate, university degree, masters, doctorate |
| `Nscore` `Escore` `Oscore` `Ascore` `Cscore` | int | NEO-FFI-R neuroticism, extraversion, openness, agreeableness, conscientiousness |
| `Impulsivity` | 0–9 | BIS-11 based impulsivity |
| `SS` | 0–10 | ImpSS sensation seeking |
| `Country` | str | UK, US, CA, AU, OT (other, incl. IE and NZ) |
| `Ethnicity` | str | WH white, OT other (all non-white groups) |
| `Country_raw` | str | original code: UK, US, CA, AU, IE, NZ, OT. **EDA only, not a feature** |
| `Ethnicity_raw` | str | original code: WH, AS, BL, BA, WA, WB, OT. **EDA only, not a feature** |
| `Mushrooms_level` | 0–6 | raw CL level. **For EDA only, never a model input** (it is the answer) |
| `y` | 0/1 | target |

`data/folds.csv` – 9385 rows (1877 × 5 repeats): `row_id, repeat, fold`. For each repeat, `fold`
is the outer test fold of that row. Use `mushrooms.common.iter_folds()` to loop over the 50 splits.
