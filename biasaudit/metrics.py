"""Group fairness metrics.

Convention used everywhere in this repo: label 1 is the *favourable* outcome
(gets the loan, earns >50K, does not reoffend). A "selection" is a positive
prediction. Differences are always  unprivileged - privileged, so a negative
SPD means the unprivileged group is selected less often.

When the sensitive attribute has more than two values, every non-privileged
group is compared with the privileged one and the comparison with the largest
absolute gap is reported. That is a deliberately pessimistic summary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def _as_array(a) -> np.ndarray:
    return np.asarray(a).ravel()


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def rates(y_true, y_pred) -> dict[str, float]:
    """Confusion-matrix rates for a single group."""
    y_true = _as_array(y_true).astype(int)
    y_pred = _as_array(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n = tp + fp + tn + fn
    return {
        "n": n,
        "base_rate": _safe_div(tp + fn, n),
        "selection_rate": _safe_div(tp + fp, n),
        "accuracy": _safe_div(tp + tn, n),
        "tpr": _safe_div(tp, tp + fn),
        "fpr": _safe_div(fp, fp + tn),
        "fnr": _safe_div(fn, tp + fn),
        "ppv": _safe_div(tp, tp + fp),
        "npv": _safe_div(tn, tn + fn),
        # Berk et al. "treatment equality": ratio of false negatives to false positives
        "fn_fp_ratio": _safe_div(fn, fp),
    }


def group_table(y_true, y_pred, sensitive) -> pd.DataFrame:
    """One row per group with the rates above."""
    y_true, y_pred, sensitive = map(_as_array, (y_true, y_pred, sensitive))
    rows = {}
    for g in pd.unique(sensitive):
        m = sensitive == g
        rows[g] = rates(y_true[m], y_pred[m])
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true, y_prob = _as_array(y_true), _as_array(y_prob)
    bins = np.clip((y_prob * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_prob[m].mean() - y_true[m].mean())
    return float(ece)


def consistency(X, y_pred, n_neighbors: int = 5) -> float:
    """Individual fairness score from Zemel et al. (2013).

    1 - mean |yhat_i - mean(yhat of the k nearest neighbours of i)|.
    1.0 means similar people always get the same decision. X should already be
    scaled, otherwise the distance is dominated by whichever column is largest.
    """
    X = np.asarray(X, dtype=float)
    y_pred = _as_array(y_pred).astype(float)
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    return float(1.0 - np.mean(np.abs(y_pred - y_pred[idx].mean(axis=1))))


@dataclass
class FairnessSummary:
    accuracy: float
    balanced_accuracy: float
    statistical_parity_difference: float
    disparate_impact: float
    equal_opportunity_difference: float
    fpr_difference: float
    average_odds_difference: float
    equalized_odds_difference: float
    predictive_parity_difference: float
    treatment_equality_ratio: float
    ece_gap: float | None = None
    worst_group: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def fairness_summary(y_true, y_pred, sensitive, privileged, y_prob=None) -> FairnessSummary:
    """Compute the headline metrics for one sensitive attribute.

    Parameters
    ----------
    privileged : value of ``sensitive`` that marks the privileged group.
    y_prob : optional scores, used only for the calibration gap.
    """
    y_true, y_pred, sensitive = map(_as_array, (y_true, y_pred, sensitive))
    if privileged not in set(sensitive):
        raise ValueError(f"privileged value {privileged!r} not found in sensitive attribute")

    table = group_table(y_true, y_pred, sensitive)
    priv = table.loc[privileged]
    others = table.drop(index=privileged)
    if others.empty:
        raise ValueError("need at least one unprivileged group")

    # pick the unprivileged group with the largest selection-rate gap
    gaps = (others["selection_rate"] - priv["selection_rate"]).abs()
    worst = gaps.idxmax()
    unpriv = others.loc[worst]

    d_tpr = unpriv["tpr"] - priv["tpr"]
    d_fpr = unpriv["fpr"] - priv["fpr"]

    ece_gap = None
    if y_prob is not None:
        y_prob = _as_array(y_prob)
        eces = {g: expected_calibration_error(y_true[sensitive == g], y_prob[sensitive == g])
                for g in table.index}
        ece_gap = float(max(eces.values()) - min(eces.values()))

    tpr_all = rates(y_true, y_pred)
    return FairnessSummary(
        accuracy=tpr_all["accuracy"],
        balanced_accuracy=0.5 * (tpr_all["tpr"] + 1 - tpr_all["fpr"]),
        statistical_parity_difference=float(unpriv["selection_rate"] - priv["selection_rate"]),
        disparate_impact=_safe_div(unpriv["selection_rate"], priv["selection_rate"]),
        equal_opportunity_difference=float(d_tpr),
        fpr_difference=float(d_fpr),
        average_odds_difference=float(0.5 * (d_tpr + d_fpr)),
        equalized_odds_difference=float(max(abs(d_tpr), abs(d_fpr))),
        predictive_parity_difference=float(unpriv["ppv"] - priv["ppv"]),
        treatment_equality_ratio=_safe_div(unpriv["fn_fp_ratio"], priv["fn_fp_ratio"]),
        ece_gap=ece_gap,
        worst_group=str(worst),
    )


def bootstrap_ci(y_true, y_pred, sensitive, privileged, metric: str,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI for one field of :class:`FairnessSummary`.

    Resampling is stratified by group so small groups don't vanish from a
    resample. Returns (point estimate, lower, upper).
    """
    y_true, y_pred, sensitive = map(_as_array, (y_true, y_pred, sensitive))
    rng = np.random.default_rng(seed)
    point = getattr(fairness_summary(y_true, y_pred, sensitive, privileged), metric)
    groups = [np.flatnonzero(sensitive == g) for g in pd.unique(sensitive)]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        stats[b] = getattr(fairness_summary(y_true[idx], y_pred[idx], sensitive[idx], privileged), metric)
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)
