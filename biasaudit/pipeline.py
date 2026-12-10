"""Glue: split the data, train a base model, apply one mitigation method.

Everything in experiments/ and the CLI goes through ``run_method`` so that
every method sees exactly the same splits and the same base learner.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .mitigation import (DisparateImpactRemover, ExponentiatedGradient, GroupThresholdOptimizer,
                         PrejudiceRemover, RejectOptionClassifier, Reweighing)

METHODS = {
    "baseline": "no mitigation",
    "reweighing": "pre: Kamiran & Calders 2012",
    "dir": "pre: Feldman et al. 2015, repair level 1.0",
    "prejudice_remover": "in: Kamishima et al. 2012 (logistic model only)",
    "eg_dp": "in: Agarwal et al. 2018, demographic parity",
    "eg_eo": "in: Agarwal et al. 2018, equalized odds",
    "threshold_eo": "post: Hardt et al. 2016, equalized odds",
    "reject_option": "post: Kamiran et al. 2012, SPD bound 0.05",
}


def make_model(kind: str, seed: int = 0):
    if kind == "lr":
        return LogisticRegression(max_iter=2000)
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                              max_leaf_nodes=15, random_state=seed)
    raise ValueError(f"unknown model {kind!r}")


@dataclass
class Split:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    s_train: np.ndarray
    s_val: np.ndarray
    s_test: np.ndarray
    idx_test: np.ndarray


def split(X: pd.DataFrame, y, s, seed: int = 0, sizes=(0.6, 0.2, 0.2)) -> Split:
    """Train/validation/test split stratified on label x group."""
    y = np.asarray(y)
    s = np.asarray(s)
    strata = pd.Series(s).astype(str) + "_" + pd.Series(y).astype(str)
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, train_size=sizes[0], stratify=strata, random_state=seed)
    va, te = train_test_split(rest, test_size=sizes[2] / (sizes[1] + sizes[2]),
                              stratify=strata.iloc[rest], random_state=seed)
    X = X.reset_index(drop=True)
    return Split(X.iloc[tr], X.iloc[va], X.iloc[te], y[tr], y[va], y[te],
                 s[tr], s[va], s[te], te)


def _scale(train, *others):
    sc = StandardScaler().fit(train)
    return [sc.transform(train)] + [sc.transform(o) for o in others]


def run_method(method: str, sp: Split, privileged, model: str = "lr", seed: int = 0,
               **params) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit ``method`` on the split and return (test decisions, test scores or None).

    ``params`` override the defaults of the method, which is how the
    trade-off sweeps work (eta for prejudice_remover, eps for eg_*,
    repair_level for dir, tolerance for threshold_eo, bound for reject_option).
    ``aware=True`` adds the sensitive attribute to the features.
    """
    if method == "dir":
        dir_ = DisparateImpactRemover(repair_level=params.get("repair_level", 1.0))
        Xtr = dir_.fit_transform(sp.X_train, sp.s_train)
        Xva, Xte = dir_.transform(sp.X_val, sp.s_val), dir_.transform(sp.X_test, sp.s_test)
    else:
        Xtr, Xva, Xte = sp.X_train, sp.X_val, sp.X_test
    if params.get("aware", False):
        # give the learner the group as a feature (one indicator per non-privileged group)
        groups = [g for g in np.unique(sp.s_train) if g != privileged]
        Xtr, Xva, Xte = [X.assign(**{f"is_{g}": (s == g).astype(int) for g in groups})
                         for X, s in ((Xtr, sp.s_train), (Xva, sp.s_val), (Xte, sp.s_test))]
    Xtr, Xva, Xte = _scale(Xtr, Xva, Xte)

    if method in ("baseline", "dir", "threshold_eo", "reject_option"):
        clf = make_model(model, seed).fit(Xtr, sp.y_train)
        if method in ("baseline", "dir"):
            return clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
        val_scores = clf.predict_proba(Xva)[:, 1]
        test_scores = clf.predict_proba(Xte)[:, 1]
        if method == "threshold_eo":
            post = GroupThresholdOptimizer("equalized_odds", tolerance=params.get("tolerance", 0.0),
                                           random_state=seed)
            post.fit(val_scores, sp.y_val, sp.s_val)
            return post.predict(test_scores, sp.s_test), post.predict_proba(test_scores, sp.s_test)
        post = RejectOptionClassifier(privileged, bound=params.get("bound", 0.05))
        post.fit(val_scores, sp.y_val, sp.s_val)
        return post.predict(test_scores, sp.s_test), None

    if method == "reweighing":
        w = Reweighing().fit_transform(sp.y_train, sp.s_train)
        clf = make_model(model, seed).fit(Xtr, sp.y_train, sample_weight=w)
        return clf.predict(Xte), clf.predict_proba(Xte)[:, 1]

    if method == "prejudice_remover":
        if model != "lr":
            raise ValueError("prejudice_remover is a logistic model; use model='lr'")
        pr = PrejudiceRemover(eta=params.get("eta", 5.0)).fit(Xtr, sp.y_train, sp.s_train)
        return pr.predict(Xte), pr.predict_proba(Xte)[:, 1]

    if method in ("eg_dp", "eg_eo"):
        cons = "demographic_parity" if method == "eg_dp" else "equalized_odds"
        eg = ExponentiatedGradient(make_model(model, seed), constraint=cons,
                                   eps=params.get("eps", 0.02), random_state=seed)
        eg.fit(Xtr, sp.y_train, sp.s_train)
        return eg.predict(Xte), eg.predict_proba(Xte)[:, 1]

    raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
