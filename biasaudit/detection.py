"""Looking for bias in the data and in a trained model.

Three questions this file tries to answer:

1. Are the labels themselves skewed across groups?          -> label_bias
2. Can the model recover the sensitive attribute anyway?     -> proxy_scan
3. Which features push the model's decisions apart?         -> disparity_attribution
   and which intersections of groups are worst off?         -> intersectional_audit
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier

from .metrics import rates


def label_bias(y, sensitive) -> dict:
    """Base rate of the favourable label per group plus a chi-squared test."""
    y = np.asarray(y).astype(int)
    s = np.asarray(sensitive)
    ct = pd.crosstab(s, y)
    chi2, p, _, _ = chi2_contingency(ct)
    base = pd.Series(y).groupby(s).mean()
    return {
        "base_rates": base.to_dict(),
        "max_gap": float(base.max() - base.min()),
        "chi2": float(chi2),
        "p_value": float(p),
    }


def proxy_scan(X: pd.DataFrame, sensitive, seed: int = 0) -> tuple[pd.DataFrame, float]:
    """How much does each feature tell us about the sensitive attribute?

    Returns a per-feature table (mutual information and single-feature AUC) and
    the cross-validated AUC of predicting the attribute from *all* features.
    That last number is the useful one: if it is well above 0.5, dropping the
    sensitive column ("fairness through unawareness") does not hide it.
    """
    s = pd.Series(np.asarray(sensitive))
    if s.nunique() != 2:
        # one-vs-rest against the most common group keeps the AUC readable
        s = (s == s.mode().iloc[0])
    s = pd.factorize(s)[0]

    mi = mutual_info_classif(X.values, s, random_state=seed)
    single_auc = []
    for col in X.columns:
        v = X[col].to_numpy(dtype=float)
        auc = roc_auc_score(s, v) if np.std(v) > 0 else 0.5
        single_auc.append(max(auc, 1 - auc))  # direction does not matter for a proxy

    table = pd.DataFrame({"feature": X.columns, "mutual_info": mi, "auc": single_auc})
    table = table.sort_values("mutual_info", ascending=False).reset_index(drop=True)

    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    proba = cross_val_predict(clf, X.values, s, cv=5, method="predict_proba")[:, 1]
    return table, float(roc_auc_score(s, proba))


def intersectional_audit(y_true, y_pred, sensitive_df: pd.DataFrame, min_size: int = 30) -> pd.DataFrame:
    """Rates for every combination of sensitive attributes (pairs and singles).

    Subgroups smaller than ``min_size`` are dropped; their rates are mostly noise.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    overall_sr = y_pred.mean()
    cols = list(sensitive_df.columns)
    rows = []
    for k in range(1, len(cols) + 1):
        for combo in combinations(cols, k):
            keys = sensitive_df[list(combo)].astype(str).agg(" & ".join, axis=1).to_numpy()
            for key in np.unique(keys):
                m = keys == key
                if m.sum() < min_size:
                    continue
                r = rates(y_true[m], y_pred[m])
                rows.append({"attributes": " x ".join(combo), "group": key, **r,
                             "selection_gap": r["selection_rate"] - overall_sr})
    out = pd.DataFrame(rows)
    return out.sort_values("selection_gap").reset_index(drop=True)


def disparity_attribution(predict_fn, X: pd.DataFrame, sensitive, privileged,
                          n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """Permutation test for "which feature carries the gap".

    For each feature we shuffle it across *all* rows, which cuts its link with
    the sensitive attribute while keeping its marginal distribution, and
    measure how much the statistical parity difference moves. A feature whose
    shuffling shrinks |SPD| a lot is where the model's disparity lives.

    ``predict_fn`` takes a DataFrame and returns 0/1 decisions.
    """
    rng = np.random.default_rng(seed)
    s = np.asarray(sensitive)
    priv = s == privileged

    def spd(pred):
        return pred[~priv].mean() - pred[priv].mean()

    base = spd(np.asarray(predict_fn(X)))
    rows = []
    for col in X.columns:
        vals = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            vals.append(spd(np.asarray(predict_fn(Xp))))
        after = float(np.mean(vals))
        rows.append({"feature": col, "spd_after_shuffle": after,
                     "abs_spd_reduction": abs(base) - abs(after)})
    out = pd.DataFrame(rows).sort_values("abs_spd_reduction", ascending=False)
    out.attrs["baseline_spd"] = float(base)
    return out.reset_index(drop=True)

