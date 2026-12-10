"""In-processing: put the fairness goal inside the training objective."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class PrejudiceRemover:
    """Logistic regression with Kamishima et al.'s (2012) prejudice index.

    The prejudice index PI is the mutual information between the prediction
    and the sensitive attribute, estimated from the model's own probabilities.
    Writing a_s for the mean predicted probability in group s and a for the
    overall mean, it reduces to

        PI = sum_s  n_s * KL( Bernoulli(a_s) || Bernoulli(a) )

    and the objective is  NLL + eta * PI + (l2 / 2) * ||w||^2.

    Two differences from the original paper, both on purpose:
      * one weight vector for everybody instead of one per group, so the
        sensitive attribute is needed during training only, not at prediction;
      * the gradient is analytic (the d/da term cancels because
        sum_s n_s a_s = n a), so L-BFGS converges in a few dozen steps.
    """

    def __init__(self, eta: float = 1.0, l2: float = 1.0, max_iter: int = 500):
        self.eta = eta
        self.l2 = l2
        self.max_iter = max_iter

    @staticmethod
    def _add_bias(X):
        X = np.asarray(X, dtype=float)
        return np.hstack([X, np.ones((X.shape[0], 1))])

    def _objective(self, w, X, y, groups):
        z = X @ w
        p = expit(z)
        eps = 1e-12
        # numerically stable NLL: log(1 + e^z) - y z
        nll = np.sum(np.logaddexp(0, z) - y * z)
        grad = X.T @ (p - y)

        a = p.mean()
        pi = 0.0
        dp = p * (1 - p)
        for m in groups:
            a_s = p[m].mean()
            n_s = m.sum()
            pi += n_s * (a_s * np.log((a_s + eps) / (a + eps))
                         + (1 - a_s) * np.log((1 - a_s + eps) / (1 - a + eps)))
            coef = np.log((a_s + eps) / (a + eps)) - np.log((1 - a_s + eps) / (1 - a + eps))
            grad = grad + self.eta * coef * (X[m].T @ dp[m])

        reg = 0.5 * self.l2 * np.sum(w[:-1] ** 2)  # no penalty on the intercept
        grad[:-1] += self.l2 * w[:-1]
        return nll + self.eta * pi + reg, grad

    def fit(self, X, y, sensitive):
        X = self._add_bias(X)
        y = np.asarray(y, dtype=float)
        s = np.asarray(sensitive)
        groups = [s == g for g in np.unique(s)]
        w0 = np.zeros(X.shape[1])
        res = minimize(self._objective, w0, args=(X, y, groups), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x
        self.converged_ = bool(res.success)
        return self

    def predict_proba(self, X):
        p = expit(self._add_bias(X) @ self.coef_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class ExponentiatedGradient:
    """Thin wrapper over fairlearn's reductions approach (Agarwal et al., 2018).

    I did not reimplement this one; fairlearn's version is the reference
    implementation and reproducing it would add nothing. The wrapper only
    gives it the same fit(X, y, s) / predict(X) shape as everything else here.
    """

    def __init__(self, estimator, constraint: str = "demographic_parity",
                 eps: float = 0.01, max_iter: int = 50, random_state: int = 0):
        self.estimator = estimator
        self.constraint = constraint
        self.eps = eps
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y, sensitive):
        from fairlearn.reductions import (DemographicParity, EqualizedOdds,
                                          ExponentiatedGradient as _EG,
                                          TruePositiveRateParity)
        cons = {
            "demographic_parity": DemographicParity,
            "equalized_odds": EqualizedOdds,
            "equal_opportunity": TruePositiveRateParity,
        }[self.constraint](difference_bound=self.eps)
        # `eps` here is the bound on the group gap itself; fairlearn's own eps
        # (allowed violation of that bound) stays at its default
        self.model_ = _EG(self.estimator, constraints=cons, max_iter=self.max_iter)
        self.model_.fit(np.asarray(X), np.asarray(y), sensitive_features=np.asarray(sensitive))
        return self

    def predict_proba(self, X):
        # probability that the randomized classifier says 1
        p = self.model_._pmf_predict(np.asarray(X))[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X), random_state=self.random_state)).astype(int)
