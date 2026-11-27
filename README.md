# AgriPak Farms - Low-Yield Risk Prediction

Machine Learning Internship, **Task 01 (Week 1)**: repository setup, data cleaning,
reproducible train/test split, Logistic Regression baseline, and a first leakage check.

AgriPak Farms wants a model that flags fields at risk of a low yield **before harvest**
so the team can act in time. This repository is the foundation that every later week builds on.

## Results at a glance

| Item | Result |
|---|---|
| Dataset | 50,000 field records, 9 features + target `low_yield_risk` |
| Split | Stratified 80/20 (40,000 train / 10,000 test), seed 42 |
| Baseline accuracy | **0.9187** (majority-class guess = 0.65) |
| Baseline precision | **0.8886** |
| Baseline recall | **0.8777** |
| Baseline F1 | **0.8831** |
| Columns flagged for leakage (\|corr\| > 0.9) | **None** |

## Repository structure

```
agripak-low-yield-risk/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── data/
│   ├── raw/crop_data.csv          # original data, never edited
│   └── processed/                 # clean data + train.csv + test.csv (generated)
├── src/
│   └── pipeline.py                # load -> clean -> split -> baseline -> leakage scan
├── notebooks/                     # exploration (empty this week)
├── tests/
│   └── test_pipeline.py           # cleaning, split reproducibility, leakage detector
└── reports/                       # metrics, leakage report, chart (generated)
```

## How to run

```bash
git clone <repo-url>
cd agripak-low-yield-risk
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/pipeline.py          # runs everything, prints a JSON summary
pytest -q                       # optional: run the tests
```

Outputs: `data/processed/{crop_data_clean,train,test}.csv`, `reports/summary.json`,
`reports/leakage_report.csv`, `reports/correlations.png`.
Running the script twice produces byte-identical split files (verified).

## The data

| Column | Type | Meaning |
|---|---|---|
| region | category (4) | Farm region: East, North, South, West |
| soil_type | category (6) | Chalky, Clay, Loam, Peaty, Sandy, Silt |
| crop | category (6) | Barley, Cotton, Maize, Rice, Soybean, Wheat |
| rainfall_mm | float | Rainfall, 100-1000 mm |
| temperature_c | float | Temperature, 15-40 C |
| fertilizer_used | 0/1 | Fertilizer applied |
| irrigation_used | 0/1 | Irrigation applied |
| weather_condition | category (3) | Cloudy, Rainy, Sunny |
| days_to_harvest | int | Days until harvest, 60-149 |
| **low_yield_risk** | 0/1 | **Target**: 1 = field at risk of low yield (35% of rows) |

## Cleaning decisions

Every decision is applied in `clean()` in `src/pipeline.py` and counted in `reports/summary.json`.

| # | Decision | Why | Rows affected on this dataset |
|---|---|---|---|
| 1 | Column names lower-cased and trimmed | Avoids silent mismatches | 0 |
| 2 | Text columns trimmed and converted to Title Case; blanks become missing | `"sunny "` and `"Sunny"` must be one category | 0 |
| 3 | Numeric columns converted with `to_numeric(errors="coerce")` | Fixes numbers stored as text; bad entries become missing instead of crashing | 0 |
| 4 | Rows with a missing target are dropped | A row with no label cannot train or evaluate a model | 0 |
| 5 | Values outside plausible ranges (rainfall 0-5000 mm, temperature -30 to 60 C, harvest days 1-400) set to missing | Catches sensor and typing errors | 0 |
| 6 | Binary flags and target must be 0/1 | Guards against invalid codes | 0 |
| 7 | Exact duplicate rows dropped | Duplicates can land in both train and test and inflate scores | 0 |
| 8 | Missing feature values are **imputed inside the model pipeline** (median for numbers, most frequent for categories) | Fitting imputers on the training set only prevents test-set information leaking into training | 0 missing |
| 9 | Dtypes fixed: categories as `category`, flags as integers, target as int | Consistent types for every later week | all |

**Honest note:** this particular file was already clean (no missing values, no duplicates,
no out-of-range values), so the cleaning steps removed nothing. They are in place and tested
on deliberately dirty data, so the pipeline stays safe when new data arrives in later weeks.

## Train/test split

80/20, stratified on `low_yield_risk`, `random_state=42`. Class balance is 35% at-risk in the full
data, the training set and the test set. The saved files `data/processed/train.csv` and `test.csv`
are identical on every run. Zero feature rows are shared between train and test.

## Baseline model

Logistic Regression (`max_iter=1000`). Numeric features are median-imputed and standardised;
binary flags are passed through; categoricals are one-hot encoded. Metrics are on the **held-out
test set** (10,000 rows, positive class = at-risk):

| Metric | Score |
|---|---|
| Accuracy | 0.9187 |
| Precision | 0.8886 |
| Recall | 0.8777 |
| F1 | 0.8831 |

For context, always predicting "not at risk" gives 0.65 accuracy, so the model learns real signal.
Recall matters most for this use case: a missed at-risk field is costlier than a false alarm,
so Week 2 should look at recall-oriented tuning and the decision threshold.

## Leakage findings

Method: correlation of every feature with `low_yield_risk` (categoricals one-hot encoded so each
category gets its own correlation). Threshold: absolute correlation above 0.9.
Full table: `reports/leakage_report.csv`, chart: `reports/correlations.png`.

**Result: no column exceeds 0.9, so nothing is flagged as leakage.**

| Feature | Correlation | Verdict and reason |
|---|---|---|
| rainfall_mm | -0.636 | **Genuine predictor.** Strongest signal, but well below 0.9. Less rain means higher risk, which is agronomically sensible. |
| fertilizer_used | -0.334 | **Genuine predictor.** Fertilizer lowers risk, a plausible and actionable relationship. |
| irrigation_used | -0.266 | **Genuine predictor.** Irrigation lowers risk, also plausible and actionable. |
| temperature_c | -0.069 | Weak genuine predictor. |
| days_to_harvest | 0.003 | No linear relationship. Not leakage (corr ~0). |
| crop, region, soil_type, weather_condition | all below 0.01 | No linear relationship with the target. Not leakage. |

Additional checks and caveats:

1. **Timing check on `rainfall_mm` (to confirm with AgriPak).** Rainfall is the model's main driver.
   If it is the *total for the whole season, measured at harvest*, it would not be available when the
   model must warn the team early. That is a deployment-timing issue rather than statistical leakage,
   but it should be confirmed before the model is promised to the client.
2. **Correlation catches only linear, single-column leaks.** It would miss a leaked column that is a
   non-linear or combined transformation of the target. The 0.92 test accuracy being far below a
   "too perfect" score is reassuring, and no identical rows cross the split.
3. **Weak features.** crop, region, soil type, weather and days_to_harvest show almost no
   relationship with the target in this data. Worth asking the client whether this is expected;
   it may mean important drivers (soil quality, pest data, planting date) are not yet collected.

## Next steps (Week 2 candidates)

- Compare against tree-based models and tune the decision threshold for recall.
- Check feature interactions (for example rainfall x irrigation).
- Confirm with AgriPak when each feature becomes available relative to the prediction date.

## License

MIT, see `LICENSE`.
