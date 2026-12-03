# stroke-risk-score

Learning a **simple integer points score** for stroke risk (in the style of
CHA₂DS₂-VASc) and testing whether it holds up against a black-box model, judged
the way a clinician would judge it: calibration and net benefit, not accuracy.

> Portfolio project. Not a clinical tool and not for medical use.

## Why not accuracy?
Only 4.9% of patients (249 / 5,110) had a stroke, so a model that always says
"no stroke" scores 95.1% accuracy. This project reports discrimination (AUROC,
AUPRC), calibration (calibration curves, Brier score) and clinical usefulness
(decision curve analysis), with bootstrapped confidence intervals because there
are so few positive cases.

## Plan
1. Repo setup ✅
2. EDA and data-quality audit ✅
3. Preprocessing and a fixed train/test split ✅
4. Baselines: age-only, logistic regression, gradient boosting ✅
5. Learned integer points score ✅
6. Evaluation: discrimination, calibration, decision curves, bootstrap CIs
7. Write-up of results and limitations

## Data
Kaggle "Stroke Prediction Dataset" (fedesoriano), 5,110 patients, 10 features:
age, gender, hypertension, heart disease, ever married, work type, residence
type, average glucose level, BMI, smoking status. Target: `stroke`.

Download it and save it as `data/raw/healthcare-dataset-stroke-data.csv`
(the `data/` folder is not tracked by git).

## Data-quality findings (step 2)
Full tables: [`results/eda_summary.md`](results/eda_summary.md).

| Finding | Number | Decision |
|---|---|---|
| Missing BMI | 201 rows; stroke rate 19.9% vs 4.3% when present | Impute **and** add a `bmi_missing` indicator: the missingness is informative |
| Smoking status "Unknown" | 1,544 rows, 682 of them under 18 | Keep as its own category |
| Strokes under 40 | 8 of 249 (2 under 18) | Age will dominate; report performance by age band |
| "Other" gender | 1 row | Drop |
| BMI > 60 | 13 rows | Cap at 60 |
| Duplicate IDs | 0 | — |

Confounding: ever-married patients have a stroke rate of 6.6% against 1.7%
for never-married ones, almost entirely because they are older. The score should
use few, clinically defensible variables.

![Stroke rate by age](results/figures/stroke_rate_by_age.png)

## Preprocessing and split (step 3)
- **Cleaning before the split** (row-by-row, nothing learned): drop the "Other"
  gender row, add `bmi_missing`, cap BMI at 60 → 5,109 rows.
- **Fixed split:** stratified 75/25, seed 42, saved as
  [`splits/split.csv`](splits/split.csv) (patient id → train/test) so every
  model is trained and tested on exactly the same patients.

  | Set | Rows | Strokes | Rate |
  |---|---|---|---|
  | Train | 3,831 | 187 | 4.88% |
  | Test | 1,278 | 62 | 4.85% |

- **Fitted preprocessing after the split** (`stroke.features`): median BMI
  imputation and one-hot encoding are fitted on the training set only.
  Scaling is optional: off for tree models and for the points score, so
  thresholds stay in real units (years, mg/dL).
- The test set holds only 62 strokes, so every test metric is reported with a
  bootstrap confidence interval.

## Baselines (step 4)
Tuned with 5-fold stratified cross-validation on the **training set only**.
No class weighting or SMOTE, because both distort predicted probabilities.
Test-set probabilities are saved to `results/predictions/` and are not scored
until step 6.

| Model | CV AUROC (± SD) | CV AUPRC | CV Brier |
|---|---|---|---|
| Age only (logistic) | 0.835 ± 0.024 | 0.165 | 0.0430 |
| Logistic regression, all features | 0.849 ± 0.029 | 0.218 | 0.0427 |
| Gradient boosting, all features | 0.851 ± 0.026 | 0.228 | 0.0421 |

A random model has an AUPRC of 0.049, the prevalence.

- **Age alone does most of the work.** The other nine features add about 0.015
  AUROC, less than the fold-to-fold spread.
- **The black box doesn't beat the linear model.** The tuned boosting model
  sits at the simplest corner of its grid (depth 2, 100 trees).
- **The extra features help most on AUPRC** (0.165 → 0.22), i.e. in ranking
  the high-risk patients.

Full table: [`results/baselines_cv.csv`](results/baselines_cv.csv).

## Points score (step 5)
Framingham-style method, scikit-learn only:
1. Turn features into readable yes/no items at fixed thresholds (cumulative age
   bands 45/55/65/75; glucose 140/200 mg/dL; BMI ≥ 30; hypertension; heart
   disease; smoking; sex).
2. Pick the k most useful items with a lasso (L1) logistic path.
3. Refit, scale the coefficients so the largest equals `max_points`, round to
   integers.
4. Map total points to risk with a one-variable logistic regression.

`k` and `max_points` are chosen by 5-fold CV on the training set: the smallest
score within 0.005 AUROC of the best.

**Clinical score** (`points_clinical`, the main result):

| Risk factor | Points |
|---|---|
| Age ≥ 45 | +5 |
| Age ≥ 55 | +1 |
| Age ≥ 65 | +1 |
| Age ≥ 75 | +1 |
| Glucose ≥ 140 mg/dL | +1 |

| Total points | 0 | 1 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| Predicted risk | 0.2% | 0.4% | 3.5% | 6.0% | 10.1% | 16.4% | 25.7% |

CV AUROC 0.838 ± 0.029, Brier 0.0429.

**A data-collection artefact.** "BMI not recorded" was the second-strongest
item after age. It describes how the data was gathered, not something a
clinician could score, so it is excluded from the clinical score. A second
score that is allowed to use it (`points_full`: the same items plus "BMI not
recorded" +3) reaches a CV AUROC of 0.851, matching the black-box baselines.
A quick check suggests most of the baselines' gain over age alone comes from
this indicator; step 6 tests it on the test set.

**Hypertension and heart disease were offered but not selected.** Their high
crude stroke rates (13% and 17%) are mostly explained by age.

Full score cards with patient counts: [`results/points_score_card.md`](results/points_score_card.md).
CV grid: [`results/points_score_cv.csv`](results/points_score_cv.csv).

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
$env:PYTHONPATH = "src"
python -m stroke.eda           # step 2: audit + figures -> results/
python -m stroke.data          # step 3: writes splits/split.csv
python -m stroke.baselines     # step 4: CV table + test predictions -> results/
python -m stroke.points_score  # step 5: score cards + test predictions -> results/
pytest -q                      # tests
```

## Repo layout
```
data/raw/             dataset (not tracked)
splits/               fixed train/test split (patient ids)
notebooks/            exploration
src/stroke/           package code (eda, data, features, baselines, points_score)
tests/                pytest tests
results/              figures, metrics tables, score cards, test-set predictions
models/               fitted models (not tracked; rebuilt by running the steps)
```