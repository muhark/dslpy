"""
Slow known-answer check for :class:`dsl.DSLLogit`.

On a synthetic logistic DGP with a non-linear index and a noisy surrogate,
DSL should remove essentially all of the surrogate-only bias in the recovered
coefficients and its 95% intervals should cover near the nominal rate.
Run with ``pytest -m slow``.
"""

import numpy as np
import pandas as pd
import pytest

from dsl import DSLLogit
from dsl.estimators import LogisticRegression

pytestmark = pytest.mark.slow

SS = 1500
PS = 0.15
N_SIMS = 10
ACCURACIES = (0.6, 0.8)


def _simulate(rng, prob_prox):
    X = rng.standard_normal((SS, 10))
    x1, x2, x3, x4, x6 = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 5]
    base = (
        0.1 / (1 + np.exp(0.5 * x3 - 0.5 * x2))
        + 1.3 * x4 / (1 + np.exp(-0.1 * x2))
        + 1.5 * x4 * x6
        + 0.5 * x1 * x2
        + 0.3 * x1
        + 0.2 * x2
    )
    p = 1 / (1 + np.exp(-(-1.0 + base)))
    y = rng.binomial(1, p).astype(float)
    pq = rng.binomial(1, prob_prox, size=SS)
    pro = (pq * y + (1 - pq) * (1 - y)).astype(float)
    labeled = rng.binomial(1, PS, size=SS)
    df = pd.DataFrame(X, columns=[f"X{i + 1}" for i in range(10)])
    df["X1_2"] = df["X1"] ** 2
    df["pro"] = pro
    df["ps"] = PS
    df["labeled"] = labeled
    df["Y_full"] = y
    df["Y"] = np.where(labeled == 1, y, np.nan)
    return df


def _design(df):
    return np.column_stack([np.ones(len(df)), df["X1"], df["X1_2"], df["X2"], df["X4"]])


@pytest.mark.parametrize("prob_prox", ACCURACIES)
def test_dsl_beats_surrogate_only_on_dgp(prob_prox):
    so_pts, dsl_pts, dsl_ses, truths = [], [], [], []
    for s in range(N_SIMS):
        rng = np.random.default_rng(1000 + s)
        df = _simulate(rng, prob_prox)
        Xmat = _design(df)

        truths.append(LogisticRegression().fit(Y=df["Y_full"].to_numpy(), X=Xmat).coef)
        so_pts.append(LogisticRegression().fit(Y=df["pro"].to_numpy(), X=Xmat).coef)

        dsl = DSLLogit(
            formula="Y ~ X1 + X1_2 + X2 + X4",
            proxy="pro",
            covariates="X8",
            sample_prob="ps",
            labeled="labeled",
            n_cross_fit=2,
            sl_kwargs={"n_estimators": 200, "min_samples_leaf": 5},
            random_state=1234 + s,
        ).fit(df)
        dsl_pts.append(dsl.coef_)
        dsl_ses.append(dsl.se_)

    true_coef = np.mean(truths, axis=0)
    base = np.sqrt(np.mean(true_coef**2))
    so_bias = np.sqrt(np.mean((np.mean(so_pts, axis=0) - true_coef) ** 2)) / base
    dsl_bias = np.sqrt(np.mean((np.mean(dsl_pts, axis=0) - true_coef) ** 2)) / base

    P = np.asarray(dsl_pts)
    S = np.asarray(dsl_ses)
    covered = ((P - 1.96 * S) <= true_coef) & ((P + 1.96 * S) >= true_coef)
    dsl_coverage = covered.mean()

    assert dsl_bias < so_bias
    assert dsl_bias < 0.35
    assert 0.80 <= dsl_coverage <= 1.0
