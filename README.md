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
2. EDA and data-quality audit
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

Known issues, examined in step 2: 201 missing BMI values, 30% "Unknown" smoking
status, a single "Other" gender row, and strokes recorded in young children.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Repo layout
```
data/raw/        dataset (not tracked)
notebooks/       exploration
src/stroke/      package code
tests/           pytest tests
results/         figures and metrics tables
```