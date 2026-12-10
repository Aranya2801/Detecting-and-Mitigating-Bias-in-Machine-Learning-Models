"""Post-processing: keep the trained model, change how its scores become decisions."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from ..metrics import fairness_summary


def _roc_points(scores, y, n_thresholds):
    """(threshold, fpr, tpr) for the rule  score >= t,  including the two trivial rules."""
    qs = np.unique(np.quantile(scores, np.linspace(0, 1, n_thresholds)))
    thr = np.concatenate([[-np.inf], qs, [np.inf]])
    pos, neg = y == 1, y == 0
    tpr = np.array([np.mean(scores[pos] >= t) if pos.any() else 0.0 for t in thr])
    fpr = np.array([np.mean(scores[neg] >= t) if neg.any() else 0.0 for t in thr])
    return thr, fpr, tpr


class GroupThresholdOptimizer:
    """Randomised group-specific thresholds, Hardt, Price & Srebro (2016).

    For every group we take a grid of thresholds on the score and let the
    decision rule be a *mixture* of them, so each group can reach any point on
    the convex hull of its ROC curve. A small LP then picks the mixtures that
    minimise the number of training errors subject to the constraint:

      equalized_odds     TPR and FPR equal across groups
      equal_opportunity  TPR equal across groups
      demographic_parity selection rate equal across groups

    ``tolerance`` relaxes each equality to |gap| <= tolerance; sweeping it
    traces out the accuracy/fairness trade-off.

    Fit this on a held-out validation split, not on the data the scoring model
    was trained on (its scores there are over-confident).
    """

    def __init__(self, constraint: str = "equalized_odds", tolerance: float = 0.0,
                 n_thresholds: int = 60, random_state: int = 0):
        if constraint not in {"equalized_odds", "equal_opportunity", "demographic_parity"}:
            raise ValueError(f"unknown constraint {constraint!r}")
        self.constraint = constraint
        self.tolerance = tolerance
        self.n_thresholds = n_thresholds
        self.random_state = random_state

    def fit(self, scores, y, sensitive):
        scores = np.asarray(scores, dtype=float)
        y = np.asarray(y).astype(int)
        s = np.asarray(sensitive)
        self.groups_ = list(np.unique(s))

        roc = {}
        for g in self.groups_:
            m = s == g
            roc[g] = _roc_points(scores[m], y[m], self.n_thresholds)

        # variable layout: one block of mixture weights per group
        sizes = [len(roc[g][0]) for g in self.groups_]
        offsets = np.cumsum([0] + sizes)
        n_var = offsets[-1]

        # objective: expected errors = FP + FN = n0 * FPR - n1 * TPR + const
        c = np.zeros(n_var)
        rows_eq, b_eq = [], []
        feats = {}
        for i, g in enumerate(self.groups_):
            m = s == g
            n1, n0 = np.sum(y[m] == 1), np.sum(y[m] == 0)
            _, fpr, tpr = roc[g]
            sl = slice(offsets[i], offsets[i + 1])
            c[sl] = n0 * fpr - n1 * tpr
            row = np.zeros(n_var)
            row[sl] = 1.0
            rows_eq.append(row)
            b_eq.append(1.0)
            sel = (n1 * tpr + n0 * fpr) / max(n1 + n0, 1)
            feats[g] = {"tpr": tpr, "fpr": fpr, "sel": sel}

        wanted = {"equalized_odds": ["tpr", "fpr"], "equal_opportunity": ["tpr"],
                  "demographic_parity": ["sel"]}[self.constraint]

        # tie every group to the first one
        rows_ub, b_ub = [], []
        ref = self.groups_[0]
        for i, g in enumerate(self.groups_[1:], start=1):
            for key in wanted:
                row = np.zeros(n_var)
                row[offsets[0]:offsets[1]] = feats[ref][key]
                row[offsets[i]:offsets[i + 1]] = -feats[g][key]
                if self.tolerance == 0:
                    rows_eq.append(row)
                    b_eq.append(0.0)
                else:
                    rows_ub += [row, -row]
                    b_ub += [self.tolerance, self.tolerance]

        res = linprog(c, A_ub=np.array(rows_ub) if rows_ub else None,
                      b_ub=np.array(b_ub) if b_ub else None,
                      A_eq=np.array(rows_eq), b_eq=np.array(b_eq),
                      bounds=(0, None), method="highs")
        if not res.success:
            raise RuntimeError(f"threshold LP failed: {res.message}")

        self.rules_ = {}
        for i, g in enumerate(self.groups_):
            w = np.clip(res.x[offsets[i]:offsets[i + 1]], 0, None)
            w = w / w.sum()
            keep = w > 1e-9
            self.rules_[g] = (roc[g][0][keep], w[keep])
        return self

    def predict_proba(self, scores, sensitive):
        """Probability that the randomised rule outputs 1."""
        scores = np.asarray(scores, dtype=float)
        s = np.asarray(sensitive)
        p = np.zeros(len(scores))
        for g, (thr, w) in self.rules_.items():
            m = s == g
            p[m] = (scores[m][:, None] >= thr[None, :]) @ w
        unseen = ~np.isin(s, list(self.rules_))
        if unseen.any():
            raise ValueError(f"groups not seen during fit: {set(s[unseen])}")
        return p

    def predict(self, scores, sensitive):
        rng = np.random.default_rng(self.random_state)
        p = self.predict_proba(scores, sensitive)
        return (rng.random(len(p)) < p).astype(int)


class RejectOptionClassifier:
    """Kamiran, Karim & Zhang (2012).

    Near the decision boundary the model is unsure anyway. Inside a band of
    half-width ``margin`` around the threshold, give the favourable outcome to
    the unprivileged group and the unfavourable one to the privileged group;
    outside the band keep the model's decision.

    ``fit`` grid-searches threshold and margin on validation data: the best
    balanced accuracy among settings that keep the chosen metric within
    ``bound``; if nothing qualifies, the setting with the smallest gap.
    """

    def __init__(self, privileged, metric: str = "statistical_parity_difference",
                 bound: float = 0.05, thresholds=None, margins=None):
        self.privileged = privileged
        self.metric = metric
        self.bound = bound
        self.thresholds = np.linspace(0.3, 0.7, 17) if thresholds is None else np.asarray(thresholds)
        self.margins = np.linspace(0.0, 0.3, 31) if margins is None else np.asarray(margins)

    def _decide(self, scores, s, threshold, margin):
        pred = (scores >= threshold).astype(int)
        band = np.abs(scores - threshold) <= margin
        priv = s == self.privileged
        pred[band & priv] = 0
        pred[band & ~priv] = 1
        return pred

    def fit(self, scores, y, sensitive):
        scores = np.asarray(scores, dtype=float)
        s = np.asarray(sensitive)
        best, fallback = None, None
        for t in self.thresholds:
            for mgn in self.margins:
                pred = self._decide(scores, s, t, mgn)
                if pred.min() == pred.max():
                    continue
                fs = fairness_summary(y, pred, s, self.privileged)
                gap = abs(getattr(fs, self.metric))
                if gap <= self.bound and (best is None or fs.balanced_accuracy > best[0]):
                    best = (fs.balanced_accuracy, t, mgn)
                if fallback is None or gap < fallback[0]:
                    fallback = (gap, t, mgn)
        chosen = best if best is not None else fallback
        self.threshold_, self.margin_ = float(chosen[1]), float(chosen[2])
        self.feasible_ = best is not None
        return self

    def predict(self, scores, sensitive):
        return self._decide(np.asarray(scores, dtype=float), np.asarray(sensitive),
                            self.threshold_, self.margin_)
