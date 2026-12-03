# Stroke points scores (fitted on the training set)

## points_clinical

| Risk factor | Points |
|---|---|
| Age ≥ 45 | +5 |
| Age ≥ 55 | +1 |
| Age ≥ 65 | +1 |
| Age ≥ 75 | +1 |
| Glucose ≥ 140 mg/dL | +1 |

| Total points | Predicted risk | Train patients | Observed strokes |
|---|---|---|---|
| 0 | 0.2% | 1750 | 3 |
| 1 | 0.4% | 143 | 1 |
| 5 | 3.5% | 501 | 18 |
| 6 | 6.0% | 530 | 30 |
| 7 | 10.1% | 401 | 41 |
| 8 | 16.4% | 398 | 70 |
| 9 | 25.7% | 108 | 24 |

Chosen by CV: k=5, max_points=5, CV AUROC 0.838 ± 0.029, CV Brier 0.0429

## points_full

| Risk factor | Points |
|---|---|
| Age ≥ 45 | +5 |
| Age ≥ 55 | +1 |
| Age ≥ 65 | +1 |
| Age ≥ 75 | +1 |
| Glucose ≥ 140 mg/dL | +1 |
| BMI not recorded | +3 |

| Total points | Predicted risk | Train patients | Observed strokes |
|---|---|---|---|
| 0 | 0.2% | 1708 | 2 |
| 1 | 0.4% | 138 | 1 |
| 3 | 1.1% | 42 | 1 |
| 4 | 1.9% | 5 | 0 |
| 5 | 3.2% | 488 | 18 |
| 6 | 5.3% | 511 | 24 |
| 7 | 8.7% | 374 | 32 |
| 8 | 13.9% | 377 | 55 |
| 9 | 21.6% | 117 | 27 |
| 10 | 31.9% | 27 | 9 |
| 11 | 44.3% | 34 | 15 |
| 12 | 57.5% | 10 | 3 |

Chosen by CV: k=6, max_points=5, CV AUROC 0.851 ± 0.027, CV Brier 0.0420