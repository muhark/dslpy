"""
Slow known-answer check for :class:`dsl.DSLClassificationMetrics`.

Under stratified gold sampling that oversamples the classifier's positive
predictions, the naive labeled-subset metrics are biased (recall especially);
DSL should be ~unbiased with ~95% interval coverage. Run with ``pytest -m slow``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dsl import DSLClassificationMetrics

pytestmark = pytest.mark.slow

N = 5000
REPS = 40
METRICS = ["accuracy", "precision", "recall", "f1"]


def _simulate(rng):
    X = rng.normal(size=(N, 3))
    idx = 0.4 + 0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 0] * X[:, 2]
    y = rng.binomial(1, 1 / (1 + np.exp(-idx))).astype(float)
    score = 0.4 + 0.9 * X[:, 0] - 0.7 * X[:, 1] + rng.normal(scale=1.1, size=N)
    yhat = (score > 0).astype(float)
    pi = np.where(yhat == 1, 0.30, 0.06)  # stratified: oversample predicted positives
    R = rng.binomial(1, pi)
    df = pd.DataFrame(X, columns=["X1", "X2", "X3"])
    df["Yhat"] = yhat
    df["score"] = score
    df["pi"] = pi
    df["R"] = R
    df["Y_full"] = y
    df["Y"] = np.where(R == 1, y, np.nan)
    return df


def _plug_in(yhat, y):
    tp = np.sum(yhat * y)
    fp = np.sum(yhat * (1 - y))
    fn = np.sum((1 - yhat) * y)
    return np.array(
        [np.mean(yhat == y), tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)]
    )


def test_dsl_metrics_unbiased_and_covers():
    truth, naive, dsl_pt, dsl_se = [], [], [], []
    for s in range(REPS):
        rng = np.random.default_rng(3000 + s)
        df = _simulate(rng)
        yh, yf = df["Yhat"].to_numpy(), df["Y_full"].to_numpy()
        lab = df["R"].to_numpy() == 1
        truth.append(_plug_in(yh, yf))
        naive.append(_plug_in(yh[lab], yf[lab]))
        m = DSLClassificationMetrics(
            gold="Y", predicted="Yhat", covariates=["score", "X1", "X2", "X3"],
            sample_prob="pi", labeled="R", n_cross_fit=5,
            sl_kwargs={"n_estimators": 200, "min_samples_leaf": 5},
            random_state=100 + s,
        ).fit(df)
        dsl_pt.append(m.coef_)
        dsl_se.append(m.se_)

    truth = np.array(truth)
    naive_bias = np.abs(np.mean(np.array(naive) - truth, axis=0))
    dsl_bias = np.abs(np.mean(np.array(dsl_pt) - truth, axis=0))
    P = np.array(dsl_pt)
    S = np.array(dsl_se)
    covered = (truth >= (P - 1.96 * S)) & (truth <= (P + 1.96 * S))
    coverage = covered.mean(axis=0)

    # accuracy / recall / F1 are biased for the naive estimator under the
    # stratified sampling (precision is not -- it conditions on Yhat == 1).
    biased = [0, 2, 3]
    assert naive_bias[2] > 0.1  # recall especially
    # DSL removes essentially all of it and beats the naive estimator there
    assert np.all(dsl_bias < 0.025)
    assert np.all(dsl_bias[biased] < naive_bias[biased])
    # ~95% interval coverage (loose floor to keep 40 reps non-flaky)
    assert np.all(coverage >= 0.80)
    assert coverage.mean() >= 0.90
