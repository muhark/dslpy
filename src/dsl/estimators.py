"""
Implementations of estimators for Design-based Statistical Learning
Authors:
  - Musashi Hinck

Currently implemented:
- Logistic Regression (Method of Moments)
- Mean Estimator

"""


from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import norm

from .helpers import (
    _confidence_intervals,
    _logistic,
    _logit_jacobian,
    _logit_objective,
    _mean_estimator,
    _scale,
)


@dataclass
class ModelResult:
    """
    A dataclass to hold the results of a model estimation.
    """
    coef: NDArray[np.float64]
    se: NDArray[np.float64]
    vcov: NDArray[np.float64]|None
    names: Optional[Sequence[str]] = None

    def confidence_intervals(self, alpha: float = 0.05) -> NDArray[np.float64]:
        """
        Calculate confidence intervals for the coefficients.

        Args:
            alpha (float): Significance level for the confidence interval (default: 0.05)

        Returns:
            NDArray[np.float64]: Confidence intervals for the coefficients
        """
        return _confidence_intervals(self.coef, self.se, alpha)

    def summary(self, alpha: float = 0.05) -> str:
        """
        Return a statsmodels-style coefficient table as a string.

        Args:
            alpha (float): Significance level for the reported interval (default: 0.05)
        """
        names = list(self.names) if self.names is not None else [
            f"x{i}" for i in range(len(self.coef))
        ]
        ci = self.confidence_intervals(alpha)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(self.se > 0, self.coef / self.se, np.nan)
        pvals = 2 * norm.sf(np.abs(z))
        width = max((len(n) for n in names), default=1)
        header = (
            f"{'':<{width}}  {'coef':>10} {'std err':>10} {'z':>8} "
            f"{'P>|z|':>8} {'[' + format(alpha / 2, '.3f'):>9} "
            f"{format(1 - alpha / 2, '.3f') + ']':>9}"
        )
        lines = [header, "-" * len(header)]
        for i, name in enumerate(names):
            lines.append(
                f"{name:<{width}}  {self.coef[i]:>10.4f} {self.se[i]:>10.4f} "
                f"{z[i]:>8.3f} {pvals[i]:>8.3f} {ci[i, 0]:>9.4f} {ci[i, 1]:>9.4f}"
            )
        return "\n".join(lines)


class LogisticRegression:
    def __init__(self, lam: Optional[float] = 1e-5, minimizer_options: dict={"maxiter": 1000}):
        """
        Initialize the LogisticRegression estimator.

        Args:
            lam (Optional[float]): Regularization parameter (default: 1e-5)
        """
        self.lam = lam
        self.minimizer_options = minimizer_options
    
    def fit(self, Y: NDArray[np.float64], X: NDArray[np.float64]) -> ModelResult:
        """
        Fit the logistic regression model to the data.

        Args:
            Y (NDArray[np.float64]): Dependent variable
            X (NDArray[np.float64]): Independent variables (including a column of ones for intercept)

        Returns:
            ModelResult: The result of the model estimation

        """
        # Pre-compute inputs to minimizer
        num_obs: int = X.shape[0]
        num_covariates: int = X.shape[1]
        x0: NDArray = np.zeros((num_covariates,))
        X_scaled: NDArray = np.concatenate(
            (np.ones((num_obs, 1)), _scale(X[:, 1:])), axis=1
        )
        cons: int = 2 / (num_covariates * num_obs**2)
        X_scaled_squared: NDArray = X_scaled**2

        # Reformat objective and jacobian for minimize
        def _obj(x, *args):
            Y, X_scaled, _, _, self.lam = [*args]
            beta = x
            return _logit_objective(Y, X_scaled, beta, self.lam)

        def _jac(x, *args):
            Y, X, X2, cons, self.lam = [*args]
            beta = x
            return _logit_jacobian(Y, X, X2, beta, cons, self.lam)

        # Optimize
        optimizer_output = minimize(
            fun=_obj,
            x0=x0,
            args=(Y, X_scaled, X_scaled_squared, cons, self.lam),
            jac=_jac,
            method="L-BFGS-B",
            options=self.minimizer_options
        )

        # Collect
        beta_hat: NDArray[np.float64] = optimizer_output.x

        # Standard Error
        pi = _logistic(X_scaled @ beta_hat)
        res = Y - pi
        phi = X_scaled * res[:, np.newaxis]
        omega = (phi.T @ phi) / num_obs
        X_1 = X_scaled * pi[:, np.newaxis]
        X_0 = X_scaled * (1 - pi)[:, np.newaxis]
        M = (X_1.T @ X_0) / num_obs
        M_inv = np.linalg.pinv(M)
        V0 = (M_inv @ omega @ M_inv) / num_obs

        # Recalibrate
        mean_X = np.mean(X[:, 1:], axis=0)
        sd_X = np.std(X[:, 1:], axis=0, ddof=1)
        D_1 = np.concatenate((np.array([1]), -mean_X / sd_X))
        D_2 = np.concatenate((np.zeros((len(sd_X), 1)), np.diag(1 / sd_X)), axis=1)
        D = np.concatenate((D_1[np.newaxis, :], D_2))

        # Correct
        coef: NDArray[np.float64] = D @ beta_hat
        vcov: NDArray[np.float64] = D @ V0 @ D.T
        se: NDArray[np.float64] = np.sqrt(np.diagonal(D @ V0 @ D.T))

        self.result = ModelResult(coef, se, vcov)
        return self.result


class MeanEstimator:
    def __init__(self):
        """
        Initialize the MeanEstimator.
        """

    def fit(self, Y: NDArray[np.float64]) -> ModelResult:
        """
        Fit the mean estimator to the data.

        Args:
            Y (NDArray[np.float64]): Dependent variable

        Returns:
            ModelResult: The result of the model estimation
        """
        mean, se, vcov = _mean_estimator(Y)
        self.result = ModelResult(
            coef=np.array([mean]),
            se=np.array([se]),
            vcov=vcov
        )
        return self.result


class LinearRegression:
    """
    Ordinary least squares with a heteroskedasticity-robust (HC0) sandwich
    variance.

    This is the terminal solver for :class:`~dsl.dsl.DSLLinear`. The published
    R ``dsl`` package's ``model = "lm"`` moment condition and Jacobian collapse
    to exactly this estimator when the regression design is not itself
    predicted: ``beta_hat = (X'X)^{-1} X'Y`` with

        ``vcov = (X'X)^{-1} (sum_i x_i x_i' e_i^2) (X'X)^{-1}``  and  ``e = Y - X beta_hat``.
    """

    def fit(self, Y: NDArray[np.float64], X: NDArray[np.float64]) -> ModelResult:
        """
        Fit OLS of ``Y`` on ``X`` (``X`` must already include an intercept column).

        Args:
            Y (NDArray[np.float64]): Dependent variable (the DSL pseudo-outcome)
            X (NDArray[np.float64]): Design matrix, intercept first

        Returns:
            ModelResult: coefficients, HC0 standard errors, and the vcov matrix
        """
        Y = np.asarray(Y, dtype=np.float64)
        X = np.asarray(X, dtype=np.float64)

        xtx_inv = np.linalg.pinv(X.T @ X)
        beta_hat: NDArray[np.float64] = xtx_inv @ (X.T @ Y)

        resid = Y - X @ beta_hat
        meat = X.T @ (X * (resid**2)[:, np.newaxis])  # sum_i x_i x_i' e_i^2
        vcov: NDArray[np.float64] = xtx_inv @ meat @ xtx_inv  # HC0, no dof correction
        se: NDArray[np.float64] = np.sqrt(np.diagonal(vcov))

        self.result = ModelResult(beta_hat, se, vcov)
        return self.result

