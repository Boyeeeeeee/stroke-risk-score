"""

Method (scikit-learn only, every step inspectable):
1. Binarise features at pre-specified, clinically readable thresholds.
   Age bands are cumulative, so points add up as age rises.
2. Select the k most useful indicators with an L1 (lasso) logistic path.
3. Refit a logistic regression on those k indicators.
4. Scale the coefficients so the largest is worth `max_points`, then round
   to integers (the Framingham-style points method). Indicators that round
   to 0 are dropped.
5. Map total points -> stroke risk with a one-variable logistic regression.

k and max_points are chosen by 5-fold CV on the training set only: the
smallest score whose CV AUROC is within 0.005 of the best.

Two variants are learned:
- points_clinical : excludes "BMI not recorded" (a data-collection artefact,
                    not a risk factor a clinician could score)
- points_full     : may use every indicator, for comparison

Run from the repo root:
    python -m stroke.points_score
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import l1_min_c

from stroke.data import ROOT, SEED, TARGET, load_split

RESULTS = ROOT / "results"
K_GRID = [3, 4, 5, 6, 7, 8]
MAX_POINTS_GRID = [3, 5, 8]
TOLERANCE = 0.005
ARTEFACT = "BMI not recorded"
VARIANTS = {"points_clinical": [ARTEFACT], "points_full": []}  # name -> excluded


def binarise(df: pd.DataFrame) -> pd.DataFrame:
    """Readable yes/no indicators. Missing BMI never counts as obese."""
    smoke = df["smoking_status"]
    return pd.DataFrame({
        "Age ≥ 45": df["age"] >= 45,
        "Age ≥ 55": df["age"] >= 55,
        "Age ≥ 65": df["age"] >= 65,
        "Age ≥ 75": df["age"] >= 75,
        "Hypertension": df["hypertension"] == 1,
        "Heart disease": df["heart_disease"] == 1,
        "Glucose ≥ 140 mg/dL": df["avg_glucose_level"] >= 140,
        "Glucose ≥ 200 mg/dL": df["avg_glucose_level"] >= 200,
        "BMI ≥ 30": df["bmi"].fillna(0) >= 30,
        ARTEFACT: df["bmi_missing"] == 1,
        "Current smoker": smoke == "smokes",
        "Former smoker": smoke == "formerly smoked",
        "Male": df["gender"] == "Male",
    }).astype(int)


def _l1_logistic(c: float) -> LogisticRegression:
    """L1 logistic regression; the keyword changed in scikit-learn 1.8."""
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, C=c, solver="liblinear", max_iter=1000)
    return LogisticRegression(penalty="l1", C=c, solver="liblinear", max_iter=1000)


def select_features(X: pd.DataFrame, y: pd.Series, k: int) -> list[str]:
    """Walk the L1 path from strongest penalty; keep the first k features to enter."""
    c0 = l1_min_c(X, y, loss="log")
    order: list[str] = []
    for c in c0 * np.logspace(0, 4, 60):
        coef = _l1_logistic(c).fit(X, y).coef_[0]
        for name in X.columns[np.argsort(-np.abs(coef))]:
            if coef[X.columns.get_loc(name)] != 0 and name not in order:
                order.append(name)
        if len(order) >= k:
            break
    return order[:k]


@dataclass
class PointsScore:
    points: dict            # indicator -> integer points (zeros dropped)
    calibrator: LogisticRegression

    def total(self, X: pd.DataFrame) -> np.ndarray:
        return sum((X[f].to_numpy() * p for f, p in self.points.items()),
                   np.zeros(len(X), dtype=int))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(self.total(X).reshape(-1, 1))[:, 1]


def fit_points_score(X: pd.DataFrame, y: pd.Series, k: int, max_points: int) -> PointsScore:
    feats = select_features(X, y, k)
    beta = LogisticRegression(C=1.0, max_iter=1000).fit(X[feats], y).coef_[0]
    raw = np.round(beta * max_points / np.abs(beta).max()).astype(int)
    kept = {f: int(p) for f, p in zip(feats, raw) if p != 0}
    points = {f: kept[f] for f in X.columns if f in kept}   # card in a natural order
    score = PointsScore(points, LogisticRegression(C=1e6, max_iter=1000))
    score.calibrator.fit(score.total(X).reshape(-1, 1), y)
    return score


def cross_validate(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for k in K_GRID:
        for m in MAX_POINTS_GRID:
            auc, brier = [], []
            for tr, va in cv.split(X, y):
                s = fit_points_score(X.iloc[tr], y.iloc[tr], k, m)
                p = s.predict_proba(X.iloc[va])
                auc.append(roc_auc_score(y.iloc[va], p))
                brier.append(brier_score_loss(y.iloc[va], p))
            rows.append({"k": k, "max_points": m, "cv_auroc": np.mean(auc),
                         "cv_auroc_sd": np.std(auc), "cv_brier": np.mean(brier)})
    return pd.DataFrame(rows)


def choose(cv: pd.DataFrame) -> pd.Series:
    """Smallest k (then fewer max points) within TOLERANCE of the best CV AUROC."""
    ok = cv[cv["cv_auroc"] >= cv["cv_auroc"].max() - TOLERANCE]
    return ok.sort_values(["k", "max_points"]).iloc[0]


def score_card(name: str, score: PointsScore, X: pd.DataFrame, y: pd.Series) -> str:
    lines = [f"## {name}", "", "| Risk factor | Points |", "|---|---|"]
    lines += [f"| {f} | {p:+d} |" for f, p in score.points.items()]
    totals = score.total(X)
    lines += ["", "| Total points | Predicted risk | Train patients | Observed strokes |",
              "|---|---|---|---|"]
    for t in sorted(np.unique(totals)):
        mask = totals == t
        risk = score.calibrator.predict_proba([[t]])[0, 1]
        lines.append(f"| {t} | {risk * 100:.1f}% | {mask.sum()} | {int(y[mask].sum())} |")
    return "\n".join(lines)


def main() -> None:
    train, test = load_split()
    ytr = train[TARGET]
    cv_tables, cards = [], ["# Stroke points scores (fitted on the training set)"]

    for name, excluded in VARIANTS.items():
        Xtr = binarise(train).drop(columns=excluded)
        cv = cross_validate(Xtr, ytr)
        best = choose(cv)
        cv_tables.append(cv.assign(variant=name))

        score = fit_points_score(Xtr, ytr, int(best.k), int(best.max_points))
        cards += ["", score_card(name, score, Xtr, ytr), "",
                  f"Chosen by CV: k={int(best.k)}, max_points={int(best.max_points)}, "
                  f"CV AUROC {best.cv_auroc:.3f} ± {best.cv_auroc_sd:.3f}, "
                  f"CV Brier {best.cv_brier:.4f}"]

        pd.DataFrame({
            "id": test["id"],
            "y_true": test[TARGET],
            "p_stroke": score.predict_proba(binarise(test).drop(columns=excluded)),
        }).to_csv(RESULTS / "predictions" / f"{name}.csv", index=False)

    pd.concat(cv_tables).round(4).to_csv(RESULTS / "points_score_cv.csv", index=False)
    card = "\n".join(cards)
    (RESULTS / "points_score_card.md").write_text(card, encoding="utf-8")
    print(card)
    print("\nWrote results/points_score_card.md, results/points_score_cv.csv, "
          "results/predictions/points_clinical.csv, results/predictions/points_full.csv")


if __name__ == "__main__":
    main()