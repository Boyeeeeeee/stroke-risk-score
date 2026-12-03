import numpy as np
import pytest

from stroke.baselines import fit_one, model_specs
from stroke.data import RAW, TARGET, load_split

needs_data = pytest.mark.skipif(not RAW.exists(), reason="dataset not downloaded")


def test_no_class_weighting():
    # class weighting distorts probabilities; calibration is the point here
    for pipe, _, _ in model_specs().values():
        assert getattr(pipe.named_steps["clf"], "class_weight", None) is None


@needs_data
def test_logreg_beats_chance_and_outputs_probabilities():
    train, test = load_split()
    pipe, cols, _ = model_specs()["logreg"]
    search = fit_one(pipe, cols, {"clf__C": [0.1]}, train)
    p = search.predict_proba(test[cols])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert search.best_score_ > 0.75
    # an uncalibrated / reweighted model would drift far from the base rate
    assert abs(p.mean() - train[TARGET].mean()) < 0.02