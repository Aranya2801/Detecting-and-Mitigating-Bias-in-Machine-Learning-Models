import numpy as np
import pandas as pd
import pytest

from biasaudit.datasets import load_adult, load_german, make_synthetic
from biasaudit.detection import disparity_attribution, intersectional_audit, label_bias, proxy_scan
from biasaudit.pipeline import METHODS, run_method, split


def test_clean_synthetic_world_has_equal_base_rates():
    ds, y_clean = make_synthetic(n=20000, bias="none", seed=0)
    s = ds.sensitive.group.to_numpy()
    assert abs(y_clean[s == "minority"].mean() - y_clean[s == "majority"].mean()) < 0.03
    assert (ds.y == y_clean).all()


def test_label_bias_lowers_minority_rate_only():
    ds, y_clean = make_synthetic(n=20000, bias="label", strength=0.5, seed=0)
    s = ds.sensitive.group.to_numpy()
    assert (ds.y[s == "majority"] == y_clean[s == "majority"]).all()
    assert ds.y[s == "minority"].mean() < 0.6 * y_clean[s == "minority"].mean() + 0.02


def test_selection_bias_drops_rows():
    ds, _ = make_synthetic(n=10000, bias="selection", strength=0.5, seed=0)
    assert len(ds) < 10000


def test_label_bias_detected():
    ds, _ = make_synthetic(n=5000, bias="label", strength=0.4, seed=0)
    out = label_bias(ds.y, ds.sensitive.group)
    assert out["p_value"] < 1e-6
    assert out["max_gap"] > 0.1


def test_proxy_scan_finds_zip_score():
    ds, _ = make_synthetic(n=3000, seed=0)
    table, auc = proxy_scan(ds.X, ds.sensitive.group)
    assert table.feature.iloc[0] == "zip_score"
    assert auc > 0.8


def test_intersectional_audit_shape():
    rng = np.random.default_rng(0)
    sens = pd.DataFrame({"a": rng.choice(["x", "y"], 400), "b": rng.choice(["u", "v"], 400)})
    out = intersectional_audit(rng.integers(0, 2, 400), rng.integers(0, 2, 400), sens)
    assert set(out.attributes) == {"a", "b", "a x b"}
    assert len(out) == 2 + 2 + 4


def test_disparity_attribution_blames_proxy():
    ds, _ = make_synthetic(n=3000, seed=0)
    s = ds.sensitive.group.to_numpy()
    # a model that literally thresholds the proxy
    out = disparity_attribution(lambda X: (X.zip_score < 0.5).astype(int), ds.X, s, "majority")
    assert out.feature.iloc[0] == "zip_score"
    assert out.attrs["baseline_spd"] < -0.5


ADULT_ROWS = [
    "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K",
    "50, Self-emp-not-inc, 83311, Bachelors, 13, Married-civ-spouse, Exec-managerial, Husband, White, Male, 0, 0, 13, United-States, >50K",
    "38, Private, 215646, HS-grad, 9, Divorced, Handlers-cleaners, Not-in-family, Black, Female, 0, 0, 40, ?, <=50K",
]


def test_adult_parser(tmp_path):
    train = tmp_path / "adult.data"
    test = tmp_path / "adult.test"
    train.write_text("\n".join(ADULT_ROWS[:2]) + "\n")
    test.write_text("|1x3 Cross validator\n" + ADULT_ROWS[0].replace("<=50K", "<=50K.") + "\n"
                    + ADULT_ROWS[2] + "\n")
    ds = load_adult(train, test)
    assert len(ds) == 3  # the row with "?" is dropped
    assert ds.y.tolist() == [0, 1, 0]
    assert "sex" not in ds.X.columns and "race" not in ds.X.columns
    assert ds.privileged == {"sex": "Male", "race": "White"}


def test_german_parser(tmp_path):
    rows = [
        "A11 6 A34 A43 1169 A65 A75 4 A93 A101 4 A121 67 A143 A152 2 A173 1 A192 A201 1",
        "A12 48 A32 A43 5951 A61 A73 2 A92 A101 2 A121 22 A143 A152 1 A173 1 A191 A201 2",
    ]
    p = tmp_path / "german.data"
    p.write_text("\n".join(rows) + "\n")
    ds = load_german(p)
    assert ds.y.tolist() == [1, 0]
    assert ds.sensitive.sex.tolist() == ["Male", "Female"]
    assert ds.sensitive.age.tolist() == ["over_25", "25_or_under"]
    assert "age" not in ds.X.columns


@pytest.mark.parametrize("method", list(METHODS))
def test_every_method_runs(method):
    ds, _ = make_synthetic(n=1500, bias="label", strength=0.3, seed=1)
    s = ds.sensitive.group.to_numpy()
    sp = split(ds.X, ds.y, s, seed=0)
    pred, _ = run_method(method, sp, "majority", model="lr")
    assert len(pred) == len(sp.y_test)
    assert set(np.unique(pred)) <= {0, 1}
