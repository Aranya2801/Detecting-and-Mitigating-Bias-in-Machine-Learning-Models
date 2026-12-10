import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

from biasaudit.datasets import make_synthetic
from biasaudit.metrics import fairness_summary, rates
from biasaudit.mitigation import (DisparateImpactRemover, GroupThresholdOptimizer, PrejudiceRemover,
                                  RejectOptionClassifier, Reweighing)
from biasaudit.mitigation.inprocessing import ExponentiatedGradient


@pytest.fixture(scope="module")
def biased():
    ds, _ = make_synthetic(n=4000, bias="label", strength=0.4, seed=3)
    X = (ds.X - ds.X.mean()) / ds.X.std()
    return X, ds.y, ds.sensitive["group"].to_numpy()


def test_reweighing_makes_label_independent_of_group(biased):
    _, y, s = biased
    w = Reweighing().fit_transform(y, s)
    weighted_rate = {g: np.sum(w[(s == g) & (y == 1)]) / np.sum(w[s == g]) for g in np.unique(s)}
    rates_ = list(weighted_rate.values())
    assert rates_[0] == pytest.approx(rates_[1])
    assert rates_[0] == pytest.approx(y.mean())


def test_dir_full_repair_aligns_distributions(biased):
    X, _, s = biased
    Xr = DisparateImpactRemover(1.0).fit_transform(X, s)
    before = ks_2samp(X.zip_score[s == "minority"], X.zip_score[s == "majority"]).statistic
    after = ks_2samp(Xr.zip_score[s == "minority"], Xr.zip_score[s == "majority"]).statistic
    assert before > 0.5
    assert after < 0.05


def test_dir_zero_repair_is_identity(biased):
    X, _, s = biased
    Xr = DisparateImpactRemover(0.0).fit_transform(X, s)
    pd.testing.assert_frame_equal(X, Xr)


def test_dir_skips_binary_columns():
    X = pd.DataFrame({"dummy": [0, 1] * 50, "cont": np.arange(100.0)})
    s = np.array(["a"] * 50 + ["b"] * 50)
    out = DisparateImpactRemover().fit_transform(X, s)
    assert (out.dummy == X.dummy).all()


def test_prejudice_remover_gradient(biased):
    X, y, s = biased
    pr = PrejudiceRemover(eta=3.0)
    Xb = pr._add_bias(X.to_numpy()[:300])
    groups = [s[:300] == g for g in np.unique(s)]
    w = np.random.default_rng(0).normal(scale=0.3, size=Xb.shape[1])
    err = check_grad(lambda v: pr._objective(v, Xb, y[:300], groups)[0],
                     lambda v: pr._objective(v, Xb, y[:300], groups)[1], w)
    assert err < 1e-3


def test_prejudice_remover_eta_zero_is_logistic_regression(biased):
    X, y, s = biased
    pr = PrejudiceRemover(eta=0.0, l2=1.0).fit(X, y, s)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(X, y)
    np.testing.assert_allclose(pr.coef_[:-1], lr.coef_.ravel(), atol=1e-3)


def test_prejudice_remover_reduces_parity_gap(biased):
    X, y, s = biased
    gaps = []
    for eta in (0.0, 20.0):
        pred = PrejudiceRemover(eta=eta).fit(X, y, s).predict(X)
        gaps.append(abs(fairness_summary(y, pred, s, "majority").statistical_parity_difference))
    assert gaps[1] < gaps[0] - 0.05


@pytest.mark.parametrize("constraint,keys", [("equalized_odds", ["tpr", "fpr"]),
                                             ("equal_opportunity", ["tpr"])])
def test_threshold_optimizer_equalises_expected_rates(biased, constraint, keys):
    X, y, s = biased
    scores = LogisticRegression().fit(X, y).predict_proba(X)[:, 1]
    opt = GroupThresholdOptimizer(constraint).fit(scores, y, s)
    p = opt.predict_proba(scores, s)
    for key in keys:
        vals = []
        for g in np.unique(s):
            m = s == g
            mask = (y[m] == 1) if key == "tpr" else (y[m] == 0)
            vals.append(p[m][mask].mean())
        assert vals[0] == pytest.approx(vals[1], abs=1e-6)


def test_threshold_optimizer_demographic_parity(biased):
    X, y, s = biased
    scores = LogisticRegression().fit(X, y).predict_proba(X)[:, 1]
    p = GroupThresholdOptimizer("demographic_parity").fit(scores, y, s).predict_proba(scores, s)
    assert p[s == "minority"].mean() == pytest.approx(p[s == "majority"].mean(), abs=1e-6)


def test_threshold_optimizer_tolerance_trades_accuracy(biased):
    X, y, s = biased
    scores = LogisticRegression().fit(X, y).predict_proba(X)[:, 1]
    acc = []
    for tol in (0.0, 0.2):
        p = GroupThresholdOptimizer("equalized_odds", tolerance=tol).fit(scores, y, s).predict_proba(scores, s)
        acc.append(np.mean(np.where(y == 1, p, 1 - p)))
    assert acc[1] >= acc[0]


def test_reject_option_moves_toward_parity(biased):
    X, y, s = biased
    scores = LogisticRegression().fit(X, y).predict_proba(X)[:, 1]
    base = (scores >= 0.5).astype(int)
    roc = RejectOptionClassifier("majority", bound=0.05).fit(scores, y, s)
    pred = roc.predict(scores, s)
    before = abs(fairness_summary(y, base, s, "majority").statistical_parity_difference)
    after = abs(fairness_summary(y, pred, s, "majority").statistical_parity_difference)
    assert after < before
    assert roc.feasible_ and after <= 0.05 + 1e-9


def test_exponentiated_gradient_wrapper(biased):
    X, y, s = biased
    eg = ExponentiatedGradient(LogisticRegression(), "demographic_parity", eps=0.02).fit(X, y, s)
    pred = eg.predict(X)
    assert set(np.unique(pred)) <= {0, 1}
    assert abs(fairness_summary(y, pred, s, "majority").statistical_parity_difference) < 0.06
    assert eg.predict_proba(X).shape == (len(y), 2)
    assert rates(y, pred)["accuracy"] > 0.6
