"""Pre-processing: change the training data, leave the learner alone."""
from __future__ import annotations

import numpy as np
import pandas as pd


class Reweighing:
    """Kamiran & Calders (2012).

    Each (group, label) cell gets weight  P(A=a) P(Y=y) / P(A=a, Y=y),  i.e. the
    weight that would make A and Y independent in the weighted sample. Any
    learner that accepts ``sample_weight`` can then be trained as usual.
    """

    def fit(self, y, sensitive):
        y = np.asarray(y).astype(int)
        s = np.asarray(sensitive)
        n = len(y)
        self.weights_ = {}
        for a in np.unique(s):
            pa = np.mean(s == a)
            for lab in (0, 1):
                py = np.mean(y == lab)
                pay = np.sum((s == a) & (y == lab)) / n
                self.weights_[(a, lab)] = pa * py / pay if pay > 0 else 0.0
        return self

    def transform(self, y, sensitive) -> np.ndarray:
        y = np.asarray(y).astype(int)
        s = np.asarray(sensitive)
        return np.array([self.weights_[(a, lab)] for a, lab in zip(s, y)])

    def fit_transform(self, y, sensitive) -> np.ndarray:
        return self.fit(y, sensitive).transform(y, sensitive)


class DisparateImpactRemover:
    """Feldman et al. (2015) geometric repair.

    For a feature x and a person in group g, let u = F_g(x) be their rank
    inside their own group. The "repaired" value is the median over groups of
    Q_h(u), i.e. where someone at the same within-group rank would sit in the
    typical group. ``repair_level`` interpolates between the raw value (0) and
    the fully repaired one (1).

    Only columns with more than two distinct values are touched. Repairing
    one-hot dummies with quantiles is ill-defined, and in practice the
    continuous columns are where the proxies sit anyway.
    """

    def __init__(self, repair_level: float = 1.0, n_quantiles: int = 101):
        if not 0.0 <= repair_level <= 1.0:
            raise ValueError("repair_level must be in [0, 1]")
        self.repair_level = repair_level
        self.n_quantiles = n_quantiles

    def fit(self, X: pd.DataFrame, sensitive):
        X = pd.DataFrame(X)
        s = np.asarray(sensitive)
        self.groups_ = np.unique(s)
        self.columns_ = [c for c in X.columns if X[c].nunique() > 2]
        qs = np.linspace(0, 1, self.n_quantiles)
        self.qgrid_ = qs
        self.quantiles_, self.sorted_ = {}, {}
        for c in self.columns_:
            self.sorted_[c] = {g: np.sort(X.loc[s == g, c].to_numpy(dtype=float)) for g in self.groups_}
            self.quantiles_[c] = {g: np.quantile(v, qs) for g, v in self.sorted_[c].items()}
        return self

    def _rank(self, x, sorted_vals):
        # mid-rank empirical CDF, so a heavily tied value (priors_count == 0)
        # lands in the middle of its block instead of at one end
        below = np.searchsorted(sorted_vals, x, side="left")
        upto = np.searchsorted(sorted_vals, x, side="right")
        return (below + upto) / (2.0 * len(sorted_vals))

    def transform(self, X: pd.DataFrame, sensitive) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        s = np.asarray(sensitive)
        lam = self.repair_level
        for c in self.columns_:
            col = X[c].to_numpy(dtype=float)
            out = col.copy()
            per_group = self.quantiles_[c]
            for g in self.groups_:
                m = s == g
                if not m.any():
                    continue
                u = self._rank(col[m], self.sorted_[c][g])
                targets = np.stack([np.interp(u, self.qgrid_, per_group[h]) for h in self.groups_])
                repaired = np.median(targets, axis=0)
                out[m] = (1 - lam) * col[m] + lam * repaired
            X[c] = out
        return X

    def fit_transform(self, X, sensitive) -> pd.DataFrame:
        return self.fit(X, sensitive).transform(X, sensitive)
