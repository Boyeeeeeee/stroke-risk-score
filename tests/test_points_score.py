import numpy as np
import pandas as pd
import pytest

from stroke.points_score import ARTEFACT, binarise, choose, fit_points_score


def toy_patients(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.uniform(20, 90, n),
        "hypertension": rng.integers(0, 2, n),
        "heart_disease": rng.integers(0, 2, n),
        "avg_glucose_level": rng.uniform(60, 260, n),
        "bmi": rng.uniform(18, 45, n),
        "bmi_missing": 0,
        "smoking_status": rng.choice(["never smoked", "smokes", "formerly smoked"], n),
        "gender": rng.choice(["Male", "Female"], n),
    })
    logit = -7 + 0.07 * df["age"] + 0.8 * df["hypertension"]
    df["stroke"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def test_age_bands_are_cumulative():
    X = binarise(toy_patients(50))
    assert (X["Age ≥ 75"] <= X["Age ≥ 65"]).all()
    assert (X["Age ≥ 65"] <= X["Age ≥ 55"]).all()


def test_missing_bmi_is_not_obese():
    df = toy_patients(5)
    df.loc[0, "bmi"] = np.nan
    assert binarise(df).loc[0, "BMI ≥ 30"] == 0


def test_points_are_bounded_integers_and_risk_rises_with_points():
    df = toy_patients()
    X, y = binarise(df).drop(columns=ARTEFACT), df["stroke"]
    s = fit_points_score(X, y, k=4, max_points=5)
    assert all(isinstance(p, int) and 0 < abs(p) <= 5 for p in s.points.values())
    assert ARTEFACT not in s.points
    totals = np.arange(0, 15).reshape(-1, 1)
    risk = s.calibrator.predict_proba(totals)[:, 1]
    assert (np.diff(risk) > 0).all()
    p = s.predict_proba(X)
    assert ((p > 0) & (p < 1)).all()


def test_choose_prefers_smaller_score_within_tolerance():
    cv = pd.DataFrame({"k": [3, 6, 8], "max_points": [3, 3, 3],
                       "cv_auroc": [0.80, 0.849, 0.852], "cv_auroc_sd": 0.02,
                       "cv_brier": 0.04})
    assert choose(cv)["k"] == 6