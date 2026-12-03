"""Fitted preprocessing, shared by every model so comparisons are fair.

Fit on the training set only; transform train and test with the fitted object.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "avg_glucose_level", "bmi"]
BINARY = ["hypertension", "heart_disease", "bmi_missing"]
CATEGORICAL = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
FEATURES = NUMERIC + BINARY + CATEGORICAL


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Median-impute BMI, optionally scale numerics, one-hot the categoricals.

    scale=False is for tree models and for the points score, where raw units
    (years, mg/dL) keep the thresholds readable.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )