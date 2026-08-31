"""
Slow known-answer check for :class:`dsl.DSLLinear`.

On a linear DGP with a surrogate that is biased through the covariates, DSL
should recover the OLS coefficients ~unbiasedly with ~95% interval coverage,
while surrogate-only OLS is badly biased. Run with ``pytest -m slow``.
"""

import numpy as np
import pandas as pd
import pytest

from dsl import DSLLinear
from dsl.estimators import LinearRegression

pytestmark = pytest.mark.slow

N = 4000
PS = 0.2
REPS = 40
BETA = np.array([1.5, -2.0, 0.8, 0.4])  # intercept, X1, X2, X3
TERMS = ["Intercept", "X1", "X2", "X3"]


def _simulate(rng):
    X = rng.normal(size=(N, 3))
    y = BETA[0] + X @ BETA[1:] + rng.normal(scale=1.0, size=N)
    pred = y + 0.6 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(scale=0.8, size=N)
    lab = rng.binomial(1, PS, size=N)
    df = pd.DataFrame(X, columns=["X1", "X2", "X3"])
    df["Y_full"] = y
    df["pred_Y"] = pred
    df["labeled"] = lab
    df["pi"] = lab.mean()
    df["Y"] = np.where(lab == 1, y, np.nan)
    return df


def test_dsl_linear_unbiased_and_covers():
    so, dsl_pt, dsl_se, truth = [], [], [], []
    for s in range(REPS):
        rng = np.random.default_rng(2024 + s)
        df = _simulate(rng)
        Xm = np.column_stack([np.ones(N), df["X1"], df["X2"], df["X3"]])
        truth.append(LinearRegression().fit(Y=df["Y_full"].to_numpy(), X=Xm).coef)
        so.append(LinearRegression().fit(Y=df["pred_Y"].to_numpy(), X=Xm).coef)
        m = DSLLinear(
            formula="Y ~ X1 + X2 + X3",
            prediction="pred_Y",
            sample_prob="pi",
            labeled="labeled",
        ).fit(df)
        dsl_pt.append(m.coef_)
        dsl_se.append(m.se_)

    truth = np.mean(truth, axis=0)
    so_bias = np.abs(np.mean(so, axis=0) - truth)
    dsl_bias = np.abs(np.mean(dsl_pt, axis=0) - truth)

    P = np.asarray(dsl_pt)
    S = np.asarray(dsl_se)
    covered = ((P - 1.96 * S) <= truth) & ((P + 1.96 * S) >= truth)
    coverage = covered.mean(axis=0)

    # surrogate-only is badly biased on the two contaminated coefficients
    assert so_bias[1] > 0.3 and so_bias[2] > 0.15
    # DSL removes essentially all of it
    assert np.all(dsl_bias < 0.05)
    assert np.all(coverage >= 0.88)
