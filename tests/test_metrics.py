"""
Tests for dsl.metrics.DSLClassificationMetrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dsl import DSLClassificationMetrics


def _make_frame(n=4000, stratified=True, seed=0, label_all=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    idx = 0.3 + 0.9 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 0] * X[:, 2]
    y = rng.binomial(1, 1 / (1 + np.exp(-idx))).astype(float)
    score = 0.3 + 0.9 * X[:, 0] - 0.6 * X[:, 1] + rng.normal(scale=1.1, size=n)
    yhat = (score > 0).astype(float)
    if label_all:
        pi = np.ones(n)
        R = np.ones(n, dtype=int)
    else:
        pi = np.where(yhat == 1, 0.3, 0.08) if stratified else np.full(n, 0.15)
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
        [
            np.mean(yhat == y),
            tp / (tp + fp),
            tp / (tp + fn),
            2 * tp / (2 * tp + fp + fn),
        ]
    )


def test_metrics_shapes_and_frame():
    df = _make_frame(seed=1)
    m = DSLClassificationMetrics(
        gold="Y", predicted="Yhat", covariates=["score"],
        sample_prob="pi", labeled="R", n_cross_fit=3, random_state=7,
    ).fit(df)

    assert m.coef_.shape == (4,)
    assert m.se_.shape == (4,)
    assert m.vcov_.shape == (4, 4)
    assert set(m.metrics_) == {"accuracy", "precision", "recall", "f1"}
    assert np.all(np.isfinite(m.coef_))
    assert np.all(m.se_ > 0)
    assert list(m.metrics_frame_["metric"]) == ["accuracy", "precision", "recall", "f1"]
    assert m.f1_ == m.metrics_["f1"]
    assert "accuracy" in m.summary()


def test_metrics_equal_sample_metrics_when_fully_labeled():
    """R == 1 everywhere and pi == 1 -> the pseudo-outcomes collapse to the raw
    per-row quantities, so DSL reproduces the exact sample metrics."""
    df = _make_frame(n=3000, seed=2, label_all=True)
    m = DSLClassificationMetrics(
        gold="Y", predicted="Yhat", covariates=["score"],
        sample_prob="pi", labeled="R", n_cross_fit=4, random_state=0,
    ).fit(df)
    exact = _plug_in(df["Yhat"].to_numpy(), df["Y_full"].to_numpy())
    np.testing.assert_allclose(m.coef_, exact, atol=1e-10)


def test_metrics_less_biased_than_naive_under_stratified_sampling():
    naive_err, dsl_err = [], []
    for s in range(5):
        df = _make_frame(n=4000, stratified=True, seed=10 + s)
        yh, yf = df["Yhat"].to_numpy(), df["Y_full"].to_numpy()
        lab = df["R"].to_numpy() == 1
        truth = _plug_in(yh, yf)
        naive = _plug_in(yh[lab], yf[lab])
        m = DSLClassificationMetrics(
            gold="Y", predicted="Yhat", covariates=["score", "X1", "X2", "X3"],
            sample_prob="pi", labeled="R", n_cross_fit=5, random_state=s,
        ).fit(df)
        naive_err.append(np.abs(naive - truth))
        dsl_err.append(np.abs(m.coef_ - truth))
    assert np.mean(dsl_err) < np.mean(naive_err)


def test_metrics_positive_class_zero_swaps_precision_recall():
    df = _make_frame(n=3000, seed=3, label_all=True)
    m1 = DSLClassificationMetrics(
        gold="Y", predicted="Yhat", covariates=["score"],
        sample_prob="pi", labeled="R", positive_class=1, random_state=0,
    ).fit(df)
    m0 = DSLClassificationMetrics(
        gold="Y", predicted="Yhat", covariates=["score"],
        sample_prob="pi", labeled="R", positive_class=0, random_state=0,
    ).fit(df)
    # accuracy is class-agnostic; precision/recall are computed for the other class
    assert np.isclose(m1.accuracy_, m0.accuracy_)
    exact0 = _plug_in(
        1 - df["Yhat"].to_numpy(), 1 - df["Y_full"].to_numpy()
    )
    np.testing.assert_allclose(m0.coef_, exact0, atol=1e-10)


def test_metric_map_jacobian_matches_finite_differences():
    m = np.array([0.8, 0.3, 0.1, 0.15])  # acc, tp, fp, fn
    _, jac = DSLClassificationMetrics._metric_map(m)
    eps = 1e-6
    num = np.zeros((4, 4))
    for k in range(4):
        step = np.zeros(4)
        step[k] = eps
        hi, _ = DSLClassificationMetrics._metric_map(m + step)
        lo, _ = DSLClassificationMetrics._metric_map(m - step)
        num[:, k] = (hi - lo) / (2 * eps)
    np.testing.assert_allclose(jac, num, atol=1e-6)


def test_metrics_requires_columns():
    df = _make_frame(seed=4)
    with pytest.raises(KeyError):
        DSLClassificationMetrics(gold="nope", predicted="Yhat").fit(df)
