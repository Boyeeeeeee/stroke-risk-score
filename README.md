# stroke-risk-score

**Can a 5-item points card for stroke risk keep up with machine-learning
models?** I learned an integer points score (in the style of CHA₂DS₂-VASc)
from 5,110 patient records and compared it with logistic regression and
gradient boosting on held-out patients. I judged them the way a clinician
would: by calibration and net benefit, not accuracy.

> Portfolio project on a public Kaggle dataset. Not a clinical tool and not for
> medical use.

## Result in brief
On 1,278 held-out patients (62 strokes):

- **The 5-item card is well calibrated.** Its total predicted risk matches the
  observed stroke count (observed/expected 0.98).
- **It gives almost the same net benefit as the black-box models** at every
  risk threshold between 2% and 20%, the range where a clinician would act.
- **It gives up about 0.02 AUROC** (0.821 against 0.845 for logistic
  regression). Most of the loss comes from cutting age into four bands: a
  model using continuous age alone scores 0.838.
- **Accuracy would have hidden all of this.** With a 4.9% stroke rate, always
  predicting "no stroke" scores 95.1%.

## The score

| Risk factor | Points |
|---|---|
| Age ≥ 45 | +5 |
| Age ≥ 55 | +1 |
| Age ≥ 65 | +1 |
| Age ≥ 75 | +1 |
| Glucose ≥ 140 mg/dL | +1 |

| Total points | 0 | 1 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| Predicted stroke risk | 0.2% | 0.4% | 3.5% | 6.0% | 10.1% | 16.4% | 25.7% |

Hypertension, heart disease, BMI, smoking and sex were all offered to the
selection step. None made the card: in this dataset their apparent effect is
mostly explained by age.

## Test-set results
95% confidence intervals from 2,000 bootstrap resamples of test patients.

| Model | AUROC | AUPRC | Brier | Observed/expected | Calibration slope |
|---|---|---|---|---|---|
| Age only (logistic) | 0.838 (0.789–0.883) | 0.197 | 0.0415 | 1.01 | 1.05 |
| **Points score (5 items)** | 0.821 (0.767–0.875) | 0.174 | 0.0419 | 0.98 | 0.81 (0.58–1.24) |
| Logistic regression (10 features) | **0.845** (0.796–0.891) | **0.257** | **0.0407** | 0.99 | 1.02 |
| Gradient boosting (10 features) | 0.838 (0.790–0.885) | 0.214 | 0.0418 | 1.01 | 1.04 |

A random model has an AUPRC of 0.049, the prevalence. Paired AUROC gaps
against the points score: logistic regression +0.023 (+0.003 to +0.047),
boosting +0.017 (+0.001 to +0.035), age only +0.017 (−0.000 to +0.036). Full
tables: [`results/test_metrics.csv`](results/test_metrics.csv),
[`results/test_auroc_vs_clinical_score.csv`](results/test_auroc_vs_clinical_score.csv).

| Decision curves | Calibration |
|---|---|
| ![Decision curves](results/figures/decision_curves.png) | ![Calibration](results/figures/calibration.png) |

At a 10% risk threshold, net benefit is 0.019 for logistic regression, 0.017
for age only and 0.014 for the points score. All models beat "treat everyone"
and "treat no one" ([`results/test_net_benefit.csv`](results/test_net_benefit.csv)).

## Method
1. **Data audit** (`stroke.eda`). See the data notes below.
2. **Fixed split** (`stroke.data`). Stratified 75/25, saved as patient IDs in
   [`splits/split.csv`](splits/split.csv) so every model sees the same patients.
   Row-by-row cleaning happens before the split; anything learned from data
   (BMI imputation, encoding) is fitted on the training set only.
3. **Baselines** (`stroke.baselines`). Age-only logistic regression, full
   logistic regression and gradient boosting, tuned by 5-fold CV on the
   training set.
4. **Points score** (`stroke.points_score`). Yes/no items at pre-set clinical
   thresholds → lasso selects k items → refit → scale and round coefficients to
   integers → one-variable logistic regression maps points to risk. The number
   of items and the points range are chosen by CV: the smallest score within
   0.005 AUROC of the best.
5. **Evaluation** (`stroke.evaluate`). Every model scored once on the test set:
   AUROC, AUPRC, Brier, observed/expected, calibration slope, paired bootstrap
   comparisons and decision curves.

## Design decisions
- **No SMOTE and no class weighting.** Both push predicted probabilities away
  from real risk, and calibrated probabilities are what a clinician uses. A
  test enforces this.
- **Probability metrics, not accuracy.** At 4.9% prevalence, accuracy rewards
  doing nothing.
- **Bootstrap confidence intervals on everything.** With 62 test strokes, a
  single AUROC number overstates certainty; differences of 0.01–0.02 are within
  the noise.
- **"BMI not recorded" left out of the clinical score.** Patients with no BMI
  recorded had a 19.9% stroke rate against 4.3%, which makes it a strong
  predictor in cross-validation. But it describes how the data was gathered, not
  a risk factor a clinician could score. A comparison score that was allowed to
  use it scored no better on the test set (0.821), and removing it from the
  black-box models didn't hurt them (0.840 / 0.844).
- **The score was not revised after seeing the test set.** Test results showed
  that banding age costs discrimination. Any revision made in response would be
  judged on patients that influenced it, inflating its numbers. The result is
  reported as it stands; a finer age scale is listed under future work.
- **Scikit-learn only for the score.** The dedicated library (FasterRisk)
  depends on an old pandas that no longer builds. The rounding method used here
  is the standard Framingham-style approach, and every step can be inspected.

## Limitations
- **One dataset of unknown origin, no external validation.** The Kaggle
  dataset's source isn't documented. The score may not transfer to any real
  population.
- **Not a prognostic score.** The data is a single snapshot that records whether
  a stroke occurred, with no follow-up period. CHA₂DS₂-VASc predicts risk over
  a time horizon; this score only ranks patients within this dataset.
- **Small number of events.** 249 strokes in total and 62 in the test set give
  wide confidence intervals; most model differences are not significant.
- **Coarse age bands.** The pre-set 45/55/65/75 cut-points lose information
  compared with continuous age (0.821 vs 0.838 AUROC).
- **Unclear variable definitions.** "Average glucose level" has no stated
  measurement method or period, and smoking status is "Unknown" for 30% of
  patients.
- **Not checked across subgroups.** Calibration hasn't been checked separately
  by sex, age band or urban/rural residence.
- **Selection isn't clinical judgement.** Hypertension and heart disease not
  making the card is a property of this dataset, not evidence that they don't
  matter.

## Future work
- **Finer age scale** (for example a point per decade from 45), chosen by
  cross-validation and judged on fresh data, not this test set.
- **External validation** on a documented cohort with follow-up.
- **Subgroup calibration** by sex, age band and residence.
- **Comparison with optimisation-based score learners** (FasterRisk, RiskSLIM)
  once their dependencies install cleanly.

## Data notes
Kaggle "Stroke Prediction Dataset" (fedesoriano): 5,110 patients, 10 features,
249 strokes (4.9%). Full audit: [`results/eda_summary.md`](results/eda_summary.md).

| Finding | Number | Decision |
|---|---|---|
| Missing BMI | 201 rows; stroke rate 19.9% vs 4.3% when present | Impute and add a `bmi_missing` indicator |
| Smoking status "Unknown" | 1,544 rows, 682 of them under 18 | Keep as its own category |
| Strokes under 40 | 8 of 249 (2 under 18) | Age dominates |
| "Other" gender | 1 row | Drop |
| BMI > 60 | 13 rows | Cap at 60 |
| Duplicate IDs | 0 | — |

Ever-married patients have a 6.6% stroke rate against 1.7% for never-married
ones, almost entirely because they are older. That's a reminder to keep the
score to clinically defensible variables.

Cross-validation results on the training set (all models, full grids):
[`results/baselines_cv.csv`](results/baselines_cv.csv),
[`results/points_score_cv.csv`](results/points_score_cv.csv). Score cards with
patient counts per points total: [`results/points_score_card.md`](results/points_score_card.md).

## Reproduce
Download the dataset from Kaggle and save it as
`data/raw/healthcare-dataset-stroke-data.csv` (not tracked by git).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:PYTHONPATH = "src"
python -m stroke.eda           # data audit + figures
python -m stroke.data          # fixed train/test split
python -m stroke.baselines     # CV-tuned baselines + test predictions
python -m stroke.points_score  # points score + test predictions
python -m stroke.evaluate      # test metrics, ablation, figures (1-3 min)
pytest -q                      # 16 tests
```

## Repo layout
```
data/raw/             dataset (not tracked)
splits/               fixed train/test split (patient ids)
src/stroke/           eda, data, features, baselines, points_score, evaluate
tests/                pytest tests
results/              figures, metrics tables, score cards, test-set predictions
models/               fitted models (not tracked; rebuilt by running the steps)
```