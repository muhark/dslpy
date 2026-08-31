"""
End-to-end tests for the DSL estimators (DSLLogit, DSLMean, DSLLinear).
"""

import numpy as np
import pandas as pd
import pytest

from dsl import DSLLinear, DSLLogit, DSLMean
from dsl.estimators import LinearRegression, LogisticRegression, ModelResult
from dsl.helpers import _logistic


def _make_logit_frame(n=4000, p_label=0.15, proxy_acc=0.8, seed=0):
    """Synthetic DSL logit dataset with genuine missingness.

    Returns the dataframe plus the oracle coefficients (from a plain MLE fit on
    the fully observed outcome) for comparison.
    """
    rng = np.random.default_rng(seed)
    X1 = rng.normal(size=n)
    X2 = rng.normal(size=n)
    beta = np.array([-0.4, 1.1, -0.7])
    lin = beta[0] + beta[1] * X1 + beta[2] * X2
    y_full = rng.binomial(1, _logistic(lin)).astype(float)

    # proxy: correct with probability proxy_acc, flipped otherwise
    correct = rng.binomial(1, proxy_acc, size=n)
    proxy = np.where(correct == 1, y_full, 1 - y_full).astype(float)

    # label a random subset with known probability
    labeled = rng.binomial(1, p_label, size=n)
    y_obs = np.where(labeled == 1, y_full, np.nan)

    df = pd.DataFrame(
        {
            "y": y_obs,
            "y_full": y_full,
            "pro": proxy,
            "X1": X1,
            "X2": X2,
            "pi": np.full(n, p_label),
            "labeled": labeled,
        }
    )
    oracle = LogisticRegression().fit(
        Y=y_full, X=np.column_stack([np.ones(n), X1, X2])
    )
    return df, oracle.coef


def _make_linear_frame(n=4000, p_label=0.2, seed=0):
    """Synthetic DSL linear-regression dataset with a biased surrogate."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    beta = np.array([1.5, -2.0, 0.8, 0.4])
    y_full = beta[0] + X @ beta[1:] + rng.normal(scale=1.0, size=n)
    # surrogate biased through X1/X2, fully observed
    pred = y_full + 0.6 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(scale=0.8, size=n)
    labeled = rng.binomial(1, p_label, size=n)
    df = pd.DataFrame(X, columns=["X1", "X2", "X3"])
    df["Y_full"] = y_full
    df["pred_Y"] = pred
    df["labeled"] = labeled
    df["pi"] = labeled.mean()
    df["Y"] = np.where(labeled == 1, y_full, np.nan)
    oracle = LinearRegression().fit(
        Y=y_full, X=np.column_stack([np.ones(n), X])
    )
    return df, oracle.coef


def _make_mean_frame(n=4000, p_label=0.15, bias=0.25, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y_full = (rng.normal(0.5 + 0.3 * x, 1.0) > 0).astype(float)
    proxy = np.clip(y_full + rng.normal(bias, 0.3, size=n), 0, 1)
    labeled = rng.binomial(1, p_label, size=n)
    y_obs = np.where(labeled == 1, y_full, np.nan)
    df = pd.DataFrame(
        {
            "y": y_obs,
            "y_full": y_full,
            "pro": proxy,
            "x": x,
            "pi": np.full(n, p_label),
            "labeled": labeled,
        }
    )
    return df, float(y_full.mean())


# --------------------------------------------------------------------------- logit
def test_dsl_logit_runs_and_shapes():
    df, oracle = _make_logit_frame(seed=2)
    model = DSLLogit(
        formula="y ~ X1 + X2",
        proxy="pro",
        covariates=["X1", "X2"],
        sample_prob="pi",
        labeled="labeled",
        n_cross_fit=2,
        random_state=42,
    ).fit(df)

    assert isinstance(model.result_, ModelResult)
    assert model.coef_.shape == (3,)
    assert model.se_.shape == (3,)
    assert model.vcov_.shape == (3, 3)
    assert np.all(np.isfinite(model.coef_))
    assert np.all(np.isfinite(model.se_))
    assert model.result_.names[0] == "Intercept"
    assert "coef" in model.summary()


def test_dsl_logit_no_nan_with_missing_labels():
    """Regression test: unlabeled rows must not poison the terminal fit."""
    df, _oracle = _make_logit_frame(seed=3)
    assert df["y"].isna().mean() > 0.5  # majority unlabeled
    model = DSLLogit(
        formula="y ~ X1 + X2",
        proxy="pro",
        covariates=["X1", "X2"],
        sample_prob="pi",
        labeled="labeled",
        random_state=7,
    ).fit(df)
    assert np.all(np.isfinite(model.pseudo_outcome_))
    assert np.all(np.isfinite(model.coef_))


def test_dsl_logit_less_biased_than_surrogate_only():
    """DSL should track the oracle coefficients better than a naive proxy fit."""
    accs = [0.7, 0.8]
    dsl_err, so_err = [], []
    for acc in accs:
        for seed in range(6):
            df, oracle = _make_logit_frame(proxy_acc=acc, seed=100 + seed)
            n = len(df)
            so = LogisticRegression().fit(
                Y=df["pro"].to_numpy(),
                X=np.column_stack([np.ones(n), df["X1"], df["X2"]]),
            )
            dsl = DSLLogit(
                formula="y ~ X1 + X2",
                proxy="pro",
                covariates=["X1", "X2"],
                sample_prob="pi",
                labeled="labeled",
                n_cross_fit=2,
                random_state=seed,
            ).fit(df)
            so_err.append(np.abs(so.coef - oracle))
            dsl_err.append(np.abs(dsl.coef_ - oracle))
    # mean absolute error across coefficients / reps
    assert np.mean(dsl_err) < np.mean(so_err)


def test_dsl_logit_sample_splitting_aggregates():
    df, _ = _make_logit_frame(seed=5)
    model = DSLLogit(
        formula="y ~ X1 + X2",
        proxy="pro",
        covariates=["X1", "X2"],
        sample_prob="pi",
        labeled="labeled",
        n_cross_fit=2,
        n_sample_splits=3,
        random_state=1,
    ).fit(df)
    assert model.coef_.shape == (3,)
    assert np.all(model.se_ > 0)


def test_dsl_logit_requires_formula_or_design_cols():
    with pytest.raises(ValueError, match="formula or design_cols"):
        DSLLogit(proxy="pro")


# -------------------------------------------------------------------------- linear
def test_dsl_linear_runs_and_shapes():
    df, oracle = _make_linear_frame(seed=2)
    model = DSLLinear(
        formula="Y ~ X1 + X2 + X3",
        proxy="pred_Y",
        covariates=["X1", "X2", "X3"],
        sample_prob="pi",
        labeled="labeled",
        n_cross_fit=2,
        random_state=42,
    ).fit(df)
    assert isinstance(model.result_, ModelResult)
    assert model.coef_.shape == (4,)
    assert model.vcov_.shape == (4, 4)
    assert np.all(np.isfinite(model.coef_))
    assert model.result_.names[0] == "Intercept"


def test_dsl_linear_prediction_path_is_ols_on_pseudo_outcome():
    """With prediction= supplied, DSLLinear == OLS of ytilde on X with HC0 SEs."""
    df, _ = _make_linear_frame(seed=4)
    model = DSLLinear(
        formula="Y ~ X1 + X2 + X3",
        prediction="pred_Y",
        sample_prob="pi",
        labeled="labeled",
    ).fit(df)

    R = df["labeled"].to_numpy() == 1
    pi = df["pi"].to_numpy()
    y = df["Y_full"].to_numpy()
    q = df["pred_Y"].to_numpy()
    ytilde = q + R * (y - q) / pi
    Xm = np.column_stack([np.ones(len(df)), df["X1"], df["X2"], df["X3"]])
    ref = LinearRegression().fit(Y=ytilde, X=Xm)

    np.testing.assert_allclose(model.coef_, ref.coef, rtol=1e-10)
    np.testing.assert_allclose(model.se_, ref.se, rtol=1e-10)


def test_dsl_linear_no_nan_with_missing_labels():
    df, _ = _make_linear_frame(seed=3)
    assert df["Y"].isna().mean() > 0.5
    model = DSLLinear(
        formula="Y ~ X1 + X2 + X3",
        proxy="pred_Y",
        covariates=["X1", "X2", "X3"],
        sample_prob="pi",
        labeled="labeled",
        random_state=7,
    ).fit(df)
    assert np.all(np.isfinite(model.pseudo_outcome_))
    assert np.all(np.isfinite(model.coef_))


def test_dsl_linear_less_biased_than_surrogate_only():
    dsl_err, so_err = [], []
    for seed in range(6):
        df, oracle = _make_linear_frame(seed=100 + seed)
        n = len(df)
        Xm = np.column_stack([np.ones(n), df["X1"], df["X2"], df["X3"]])
        so = LinearRegression().fit(Y=df["pred_Y"].to_numpy(), X=Xm)
        dsl = DSLLinear(
            formula="Y ~ X1 + X2 + X3",
            prediction="pred_Y",
            sample_prob="pi",
            labeled="labeled",
        ).fit(df)
        so_err.append(np.abs(so.coef - oracle))
        dsl_err.append(np.abs(dsl.coef_ - oracle))
    assert np.mean(dsl_err) < np.mean(so_err)


def test_dsl_linear_requires_formula_or_design_cols():
    with pytest.raises(ValueError, match="formula or design_cols"):
        DSLLinear(proxy="pred_Y")


def test_dsl_estimator_requires_proxy_or_prediction():
    with pytest.raises(ValueError, match="proxy .* or prediction"):
        DSLLinear(formula="Y ~ X1")


# ---------------------------------------------------------------------------- mean
def test_dsl_mean_runs_and_shapes():
    df, true_rate = _make_mean_frame(seed=2)
    model = DSLMean(
        outcome="y",
        proxy="pro",
        covariates="x",
        sample_prob="pi",
        labeled="labeled",
        n_cross_fit=2,
        random_state=11,
    ).fit(df)
    assert model.coef_.shape == (1,)
    assert model.se_.shape == (1,)
    assert np.isfinite(model.coef_[0])
    assert abs(model.coef_[0] - true_rate) < 0.1


def test_dsl_mean_less_biased_than_surrogate_only():
    dsl_err, so_err = [], []
    for seed in range(8):
        df, true_rate = _make_mean_frame(bias=0.3, seed=200 + seed)
        so_err.append(abs(df["pro"].mean() - true_rate))
        dsl = DSLMean(
            outcome="y",
            proxy="pro",
            covariates="x",
            sample_prob="pi",
            labeled="labeled",
            n_cross_fit=2,
            random_state=seed,
        ).fit(df)
        dsl_err.append(abs(dsl.coef_[0] - true_rate))
    assert np.mean(dsl_err) < np.mean(so_err)


def test_dsl_mean_nuisance_is_unweighted():
    model = DSLMean(outcome="y", proxy="pro", labeled="labeled")
    assert model._ipw is False
