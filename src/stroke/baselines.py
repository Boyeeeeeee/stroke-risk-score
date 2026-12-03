"""
Models
- age_only : logistic regression on age alone (how much does anything beyond age add?)
- logreg   : L2 logistic regression on all features
- hgb      : histogram gradient boosting (the black-box benchmark)

No class weighting and no SMOTE: both distort predicted probabilities, and
calibrated probabilities are the point of this project.


Run from the repo root:
    python -m stroke.baselines
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from stroke.data import ROOT, SEED, TARGET, load_split
from stroke.features import FEATURES, build_preprocessor

PRED_DIR = ROOT / "results" / "predictions"
MODEL_DIR = ROOT / "models"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"auroc": "roc_auc", "auprc": "average_precision", "brier": "neg_brier_score"}


def model_specs() -> dict:
    """name -> (pipeline, feature columns, parameter grid)."""
    return {
        "age_only": (
            Pipeline([("clf", LogisticRegression(max_iter=1000))]),
            ["age"],
            {},
        ),
        "logreg": (
            Pipeline([("pre", build_preprocessor(scale=True)),
                      ("clf", LogisticRegression(max_iter=2000))]),
            FEATURES,
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
        ),
        "hgb": (
            Pipeline([("pre", build_preprocessor(scale=False)),
                      ("clf", HistGradientBoostingClassifier(random_state=SEED))]),
            FEATURES,
            {"clf__learning_rate": [0.03, 0.1],
             "clf__max_depth": [2, 3],
             "clf__max_iter": [100, 300],
             "clf__min_samples_leaf": [20, 50]},
        ),
    }


def fit_one(pipe, cols, grid, train: pd.DataFrame) -> GridSearchCV:
    """Grid search refit on AUROC; Brier and AUPRC recorded for the chosen setting."""
    search = GridSearchCV(pipe, grid, scoring=SCORING, refit="auroc", cv=CV, n_jobs=-1)
    return search.fit(train[cols], train[TARGET])


def main() -> None:
    train, test = load_split()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    rows = []
    for name, (pipe, cols, grid) in model_specs().items():
        search = fit_one(pipe, cols, grid, train)
        i = search.best_index_
        cv = search.cv_results_
        rows.append({
            "model": name,
            "cv_auroc": round(cv["mean_test_auroc"][i], 3),
            "cv_auroc_sd": round(cv["std_test_auroc"][i], 3),
            "cv_auprc": round(cv["mean_test_auprc"][i], 3),
            "cv_brier": round(-cv["mean_test_brier"][i], 4),
            "best_params": search.best_params_ or "-",
        })
        joblib.dump(search.best_estimator_, MODEL_DIR / f"{name}.joblib")
        pd.DataFrame({
            "id": test["id"],
            "y_true": test[TARGET],
            "p_stroke": search.predict_proba(test[cols])[:, 1],
        }).to_csv(PRED_DIR / f"{name}.csv", index=False)

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "baselines_cv.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nPrevalence (AUPRC of a random model): {train[TARGET].mean():.3f}")
    print("Wrote results/baselines_cv.csv and results/predictions/*.csv")


if __name__ == "__main__":
    main()