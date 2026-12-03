import numpy as np
import pandas as pd
import pytest

from stroke.data import BMI_CAP, RAW, TARGET, clean, load_split, make_split
from stroke.features import FEATURES, build_preprocessor


@pytest.fixture
def toy():
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "gender": ["Male", "Female", "Other", "Female"],
        "bmi": [25.0, np.nan, 30.0, 80.0],
        "stroke": [0, 1, 0, 0],
    })


def test_clean_drops_other_gender(toy):
    assert "Other" not in clean(toy)["gender"].values


def test_clean_flags_missing_bmi(toy):
    out = clean(toy)
    assert out.loc[out["id"] == 2, "bmi_missing"].item() == 1
    assert out.loc[out["id"] == 1, "bmi_missing"].item() == 0


def test_clean_caps_bmi(toy):
    assert clean(toy)["bmi"].max() == BMI_CAP


def test_clean_does_not_modify_input(toy):
    before = toy.copy()
    clean(toy)
    pd.testing.assert_frame_equal(toy, before)


needs_data = pytest.mark.skipif(not RAW.exists(), reason="dataset not downloaded")


@needs_data
def test_split_is_disjoint_complete_and_stratified():
    train, test = load_split()
    assert set(train["id"]).isdisjoint(test["id"])
    assert len(train) + len(test) == 5109
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.005


@needs_data
def test_split_is_reproducible():
    from stroke.data import load_clean
    df = load_clean()
    pd.testing.assert_frame_equal(make_split(df), make_split(df))


@needs_data
def test_preprocessor_fits_on_train_and_has_no_nans():
    train, test = load_split()
    pre = build_preprocessor().fit(train[FEATURES])
    assert not np.isnan(pre.transform(test[FEATURES])).any()