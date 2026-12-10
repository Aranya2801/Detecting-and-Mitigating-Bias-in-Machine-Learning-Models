import numpy as np
import pytest
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

from biasaudit.metrics import bootstrap_ci, consistency, fairness_summary, group_table, rates


def test_rates_by_hand():
    y = [1, 1, 0, 0, 1, 0]
    p = [1, 0, 0, 1, 1, 0]
    r = rates(y, p)
    assert r["tpr"] == pytest.approx(2 / 3)
    assert r["fpr"] == pytest.approx(1 / 3)
    assert r["selection_rate"] == pytest.approx(0.5)
    assert r["ppv"] == pytest.approx(2 / 3)


def test_summary_small_example():
    # group a: selection 3/4, group b: selection 1/4
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    p = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    s = np.array(["a"] * 4 + ["b"] * 4)
    fs = fairness_summary(y, p, s, privileged="a")
    assert fs.statistical_parity_difference == pytest.approx(0.25 - 0.75)
    assert fs.disparate_impact == pytest.approx(1 / 3)
    assert fs.equal_opportunity_difference == pytest.approx(0.5 - 1.0)
    assert fs.fpr_difference == pytest.approx(0.0 - 0.5)
    assert fs.equalized_odds_difference == pytest.approx(0.5)
    assert fs.worst_group == "b"


@pytest.mark.parametrize("seed", range(5))
def test_agrees_with_fairlearn(seed):
    rng = np.random.default_rng(seed)
    n = 2000
    s = rng.choice(["x", "y"], size=n, p=[0.7, 0.3])
    y = rng.integers(0, 2, n)
    p = (rng.random(n) < np.where(s == "x", 0.6, 0.4)).astype(int)
    fs = fairness_summary(y, p, s, privileged="x")
    assert abs(fs.statistical_parity_difference) == pytest.approx(
        demographic_parity_difference(y, p, sensitive_features=s))
    assert fs.equalized_odds_difference == pytest.approx(
        equalized_odds_difference(y, p, sensitive_features=s))


def test_multigroup_picks_worst():
    s = np.array(["p"] * 10 + ["u1"] * 10 + ["u2"] * 10)
    y = np.ones(30, dtype=int)
    p = np.array([1] * 10 + [1] * 8 + [0] * 2 + [1] * 3 + [0] * 7)
    fs = fairness_summary(y, p, s, privileged="p")
    assert fs.worst_group == "u2"
    assert fs.statistical_parity_difference == pytest.approx(-0.7)


def test_unknown_privileged_value():
    with pytest.raises(ValueError):
        fairness_summary([0, 1], [0, 1], ["a", "b"], privileged="c")


def test_group_table_rows():
    t = group_table([1, 0, 1, 0], [1, 0, 0, 0], ["a", "a", "b", "b"])
    assert list(t.index) == ["a", "b"]
    assert t.loc["a", "accuracy"] == 1.0


def test_consistency_constant_predictions():
    X = np.random.default_rng(0).normal(size=(100, 3))
    assert consistency(X, np.ones(100)) == pytest.approx(1.0)


def test_bootstrap_interval_contains_point():
    rng = np.random.default_rng(1)
    s = rng.choice(["a", "b"], size=500)
    y = rng.integers(0, 2, 500)
    p = rng.integers(0, 2, 500)
    point, lo, hi = bootstrap_ci(y, p, s, "a", "statistical_parity_difference", n_boot=200)
    assert lo <= point <= hi
    assert hi - lo < 0.3
