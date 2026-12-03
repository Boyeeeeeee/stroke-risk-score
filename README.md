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
3. Preprocessing and a fixed train/test split
4. Baselines: logistic regression, gradient boosting / EBM
5. Learned integer points score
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

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
$env:PYTHONPATH = "src"
python -m stroke.eda        # step 2: audit + figures -> results/
```

## Repo layout
```
data/raw/        dataset (not tracked)
notebooks/       exploration
src/stroke/      package code (eda.py)
tests/           pytest tests
results/         figures and metrics tables
```