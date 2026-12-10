"""Dataset loaders.

Every loader returns a :class:`Dataset` with label 1 = favourable outcome and
the sensitive attributes kept *out* of ``X`` (they live in ``sensitive``).
Files are downloaded from the original sources on first use and cached in
``data/raw`` (override with the BIASAUDIT_DATA environment variable).
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("BIASAUDIT_DATA", Path(__file__).resolve().parents[1] / "data" / "raw"))

SOURCES = {
    "compas-scores-two-years.csv":
        "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
    "adult.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
    "adult.test": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
    "german.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
}


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    sensitive: pd.DataFrame
    privileged: dict
    extra: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)

    def describe(self) -> str:
        lines = [f"{self.name}: {len(self)} rows, {self.X.shape[1]} features, "
                 f"favourable rate {self.y.mean():.3f}"]
        for col, priv in self.privileged.items():
            counts = self.sensitive[col].value_counts().to_dict()
            lines.append(f"  {col}: privileged={priv!r}  groups={counts}")
        return "\n".join(lines)


def _fetch(fname: str) -> Path:
    path = DATA_DIR / fname
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SOURCES[fname]}")
        urllib.request.urlretrieve(SOURCES[fname], path)
    return path


# --------------------------------------------------------------------------- COMPAS

def load_compas(path: str | Path | None = None, two_races: bool = True) -> Dataset:
    """ProPublica's two-year recidivism data, filtered the same way they did.

    Favourable label: did *not* reoffend within two years.
    Privileged groups: Caucasian for race, Female for sex (women get lower
    risk scores in this data, so they are the advantaged group here).
    ``extra["decile_score"]`` holds the real COMPAS score so the deployed
    tool can be audited next to our own models. It is never used as a feature.
    """
    df = pd.read_csv(path or _fetch("compas-scores-two-years.csv"))
    df = df[(df.days_b_screening_arrest.between(-30, 30)) & (df.is_recid != -1)
            & (df.c_charge_degree != "O") & (df.score_text != "N/A")].copy()
    if two_races:
        df = df[df.race.isin(["African-American", "Caucasian"])]

    stay = (pd.to_datetime(df.c_jail_out) - pd.to_datetime(df.c_jail_in)).dt.days.clip(lower=0)
    X = pd.DataFrame({
        "age": df.age,
        "priors_count": df.priors_count,
        "juv_fel_count": df.juv_fel_count,
        "juv_misd_count": df.juv_misd_count,
        "juv_other_count": df.juv_other_count,
        "felony_charge": (df.c_charge_degree == "F").astype(int),
        "log_jail_days": np.log1p(stay.fillna(0)),
    }).reset_index(drop=True)
    sens = df[["race", "sex"]].reset_index(drop=True)
    y = (1 - df.two_year_recid).to_numpy()
    return Dataset("compas", X, y, sens, {"race": "Caucasian", "sex": "Female"},
                   extra={"decile_score": df.decile_score.to_numpy()})


# --------------------------------------------------------------------------- Adult

ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
              "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
              "hours_per_week", "native_country", "income"]


def load_adult(data_path=None, test_path=None) -> Dataset:
    """UCI Adult (train and test files concatenated; split it yourself).

    Favourable label: income > 50K. Privileged: Male, White.
    ``relationship`` is kept as a feature on purpose. It contains Husband and
    Wife, so it is an almost perfect proxy for sex, which the proxy scan
    should (and does) catch.
    """
    kw = dict(names=ADULT_COLS, skipinitialspace=True, na_values="?")
    train = pd.read_csv(data_path or _fetch("adult.data"), **kw)
    test = pd.read_csv(test_path or _fetch("adult.test"), skiprows=1, **kw)
    df = pd.concat([train, test], ignore_index=True).dropna()
    df["income"] = df.income.str.rstrip(".")
    df["native_country"] = np.where(df.native_country == "United-States", "US", "non-US")

    num = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    cat = ["workclass", "marital_status", "occupation", "relationship", "native_country"]
    X = pd.concat([df[num].astype(float), pd.get_dummies(df[cat], drop_first=True, dtype=int)], axis=1)
    sens = pd.DataFrame({
        "sex": df.sex.to_numpy(),
        "race": np.where(df.race == "White", "White", "Non-white"),
    })
    y = (df.income == ">50K").astype(int).to_numpy()
    return Dataset("adult", X.reset_index(drop=True), y, sens, {"sex": "Male", "race": "White"})


# --------------------------------------------------------------------------- German credit

GERMAN_COLS = ["checking", "duration", "credit_history", "purpose", "amount", "savings",
               "employment", "installment_rate", "personal_status", "other_debtors",
               "residence_since", "property", "age", "other_installments", "housing",
               "existing_credits", "job", "people_liable", "telephone", "foreign_worker", "label"]


def load_german(path=None) -> Dataset:
    """Statlog German credit. Favourable: good credit risk.

    Sex is decoded from ``personal_status`` (A92 and A95 are female). Age is
    binarised at 25, following Kamiran & Calders; older applicants are the
    privileged group. Both raw columns are dropped from X.
    """
    df = pd.read_csv(path or _fetch("german.data"), sep=" ", header=None, names=GERMAN_COLS)
    sex = np.where(df.personal_status.isin(["A92", "A95"]), "Female", "Male")
    age_group = np.where(df.age > 25, "over_25", "25_or_under")

    num = ["duration", "amount", "installment_rate", "residence_since", "existing_credits", "people_liable"]
    cat = ["checking", "credit_history", "purpose", "savings", "employment", "other_debtors",
           "property", "other_installments", "housing", "job", "telephone", "foreign_worker"]
    X = pd.concat([df[num].astype(float), pd.get_dummies(df[cat], drop_first=True, dtype=int)], axis=1)
    sens = pd.DataFrame({"sex": sex, "age": age_group})
    y = (df.label == 1).astype(int).to_numpy()
    return Dataset("german", X, y, sens, {"sex": "Male", "age": "over_25"})


# --------------------------------------------------------------------------- synthetic

def make_synthetic(n: int = 10000, bias: str = "none", strength: float = 0.0,
                   minority_frac: float = 0.3, seed: int = 0) -> tuple[Dataset, np.ndarray]:
    """A world where the *true* label does not depend on group, then a biased copy.

    Both groups draw a latent ability q ~ N(0, 1); the clean label is
    1[q + noise > 0], so base rates are equal by construction. Five observed
    features are noisy readings of q, one feature (``zip_score``) carries only
    group membership, and two are pure noise.

    ``bias`` controls what goes wrong in the *observed* data, at a given
    ``strength`` in [0, 1):

      label        historical bias: a fraction of the minority group's
                   positive labels are recorded as 0
      selection    under-representation: that fraction of minority positives
                   never make it into the data at all
      measurement  the features under-measure q for the minority group by
                   ``strength`` standard deviations (applies at test time too,
                   since the same measuring process is used in deployment)

    Returns (observed dataset, clean labels aligned with the observed rows).
    """
    rng = np.random.default_rng(seed)
    group = (rng.random(n) < minority_frac).astype(int)  # 1 = minority, unprivileged
    q = rng.normal(size=n)
    y_clean = (q + 0.5 * rng.normal(size=n) > 0).astype(int)

    shift = strength * group if bias == "measurement" else 0.0
    feats = {f"x{i}": q - shift + rng.normal(scale=0.8 + 0.2 * i, size=n) for i in range(1, 6)}
    feats["zip_score"] = group + rng.normal(scale=0.6, size=n)
    feats["noise1"] = rng.normal(size=n)
    feats["noise2"] = rng.normal(size=n)
    X = pd.DataFrame(feats)

    y_obs = y_clean.copy()
    keep = np.ones(n, dtype=bool)
    flip = (group == 1) & (y_clean == 1) & (rng.random(n) < strength)
    if bias == "label":
        y_obs[flip] = 0
    elif bias == "selection":
        keep = ~flip
    elif bias not in ("none", "measurement"):
        raise ValueError(f"unknown bias {bias!r}")

    sens = pd.DataFrame({"group": np.where(group == 1, "minority", "majority")})
    ds = Dataset(f"synthetic-{bias}-{strength:g}", X[keep].reset_index(drop=True), y_obs[keep],
                 sens[keep].reset_index(drop=True), {"group": "majority"})
    return ds, y_clean[keep]


LOADERS = {"compas": load_compas, "adult": load_adult, "german": load_german}


def load(name: str, **kw) -> Dataset:
    try:
        return LOADERS[name](**kw)
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(LOADERS)}") from None
