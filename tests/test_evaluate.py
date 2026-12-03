import numpy as np

from stroke.evaluate import calibration_slope, metrics, net_benefit


def test_net_benefit_by_hand():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.6, 0.1, 0.05])
    # threshold 0.5 treats patients 0 and 2: TP = 1/5, FP = 1/5, weight = 1
    assert np.isclose(net_benefit(y, p, 0.5), 1 / 5 - 1 / 5)
    # treat nobody -> net benefit 0
    assert net_benefit(y, p, 0.99) == 0


def test_well_calibrated_predictions_score_as_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.4, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    m = metrics(y, p)
    assert abs(m["o_e"] - 1) < 0.05
    assert abs(m["cal_slope"] - 1) < 0.1


def test_overconfident_predictions_have_slope_below_one():
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.02, 0.3, 20000)
    y = (rng.uniform(size=true_p.size) < true_p).astype(int)
    logit = np.log(true_p / (1 - true_p))
    overconfident = 1 / (1 + np.exp(-(2 * logit + 2.5)))   # spread too wide
    assert calibration_slope(y, overconfident) < 0.8