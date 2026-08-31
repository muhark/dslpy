"""
Tests for dsl.data_utils (DSLData).
"""

import numpy as np
import pandas as pd
import pytest

from dsl.data_utils import DSLData, _as_str_list


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "y": [1.0, 0.0, np.nan, 1.0, np.nan, 0.0],
            "Q1": [1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            "Q2": [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            "X1": [0.3, -1.2, 0.7, 1.1, -0.4, 0.2],
            "X2": [1.0, 0.5, -0.3, 0.8, 0.1, -0.9],
            "grp": ["a", "b", "a", "b", "a", "b"],
            "pi": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            "R": [1, 1, 0, 1, 0, 1],
        }
    )


def test_as_str_list_coercion():
    assert _as_str_list("x", "arg") == ["x"]
    assert _as_str_list(["x", "y"], "arg") == ["x", "y"]
    assert _as_str_list(None, "arg") == []


def test_as_str_list_rejects_non_string():
    with pytest.raises(TypeError):
        _as_str_list(123, "proxy")
    with pytest.raises(TypeError):
        _as_str_list(["ok", 5], "proxy")


def test_from_frame_formula(sample_df):
    d = DSLData.from_frame(
        sample_df,
        formula="y ~ X1 + X2",
        proxy=["Q1", "Q2"],
        covariates="X1",
        labeled="R",
        sample_prob="pi",
    )
    assert d.outcome == "y"
    assert d.n == 6
    # Intercept + X1 + X2
    assert d.X.shape == (6, 3)
    assert d.design_terms[0] == "Intercept"
    # Z = [Q1, Q2, X1]
    assert d.Z.shape == (6, 3)
    assert d.nuisance_terms == ["Q1", "Q2", "X1"]
    assert d.R.dtype == bool
    assert d.n_labeled == 4
    assert np.allclose(d.pi, 0.5)
    # NaN retained for unlabeled units
    assert np.isnan(d.y[2]) and np.isnan(d.y[4])


def test_formula_supports_patsy_transforms(sample_df):
    d = DSLData.from_frame(
        sample_df,
        formula="y ~ X1 + I(X1**2) + C(grp)",
        proxy="Q1",
        labeled="R",
    )
    # Intercept + X1 + I(X1**2) + one dummy for the 2-level factor
    assert d.X.shape == (6, 4)
    assert "I(X1 ** 2)" in d.design_terms


def test_covariates_accept_patsy_terms(sample_df):
    d = DSLData.from_frame(
        sample_df,
        formula="y ~ X1",
        proxy="Q1",
        covariates=["X2", "C(grp)"],
        labeled="R",
    )
    # Z = [Q1, X2, C(grp)[T.b]]
    assert d.Z.shape == (6, 3)
    assert d.nuisance_terms[0] == "Q1"


def test_formula_lhs_must_be_plain_column(sample_df):
    with pytest.raises(ValueError, match="left-hand side"):
        DSLData.from_frame(sample_df, formula="np.log(y) ~ X1", proxy="Q1", labeled="R")


def test_from_frame_design_cols_requires_outcome(sample_df):
    with pytest.raises(TypeError):
        DSLData.from_frame(sample_df, design_cols=["X1", "X2"], proxy="Q1")


def test_from_frame_design_cols(sample_df):
    d = DSLData.from_frame(
        sample_df,
        design_cols=["X1", "X2"],
        outcome="y",
        proxy="Q1",
        labeled="R",
    )
    assert d.design_terms == ["Intercept", "X1", "X2"]
    assert d.X.shape == (6, 3)
    assert np.allclose(d.X[:, 0], 1.0)


def test_from_frame_mean_has_no_design(sample_df):
    d = DSLData.from_frame(sample_df, outcome="y", proxy="Q1", labeled="R")
    assert d.X is None
    assert d.design_terms is None


def test_categorical_covariate_is_dummy_expanded(sample_df):
    d = DSLData.from_frame(
        sample_df, outcome="y", proxy="Q1", covariates="grp", labeled="R"
    )
    # proxy + one treatment-coded dummy for the 2-level factor
    assert d.Z.shape == (6, 2)


def test_default_labeled_from_missingness(sample_df):
    d = DSLData.from_frame(sample_df.drop(columns="R"), formula="y ~ X1", proxy="Q1")
    assert np.array_equal(d.R, sample_df["y"].notna().to_numpy())


def test_default_pi_is_one(sample_df):
    d = DSLData.from_frame(sample_df, formula="y ~ X1", proxy="Q1", labeled="R")
    assert np.allclose(d.pi, 1.0)


def test_constant_pi_float(sample_df):
    d = DSLData.from_frame(
        sample_df, formula="y ~ X1", proxy="Q1", labeled="R", sample_prob=0.25
    )
    assert np.allclose(d.pi, 0.25)


def test_missing_column_raises(sample_df):
    with pytest.raises(KeyError):
        DSLData.from_frame(sample_df, formula="y ~ X1", proxy="nope", labeled="R")


def test_labeled_unit_missing_outcome_raises(sample_df):
    bad = sample_df.copy()
    bad.loc[0, "y"] = np.nan  # row 0 has R == 1
    with pytest.raises(ValueError, match="non-missing outcome"):
        DSLData.from_frame(bad, formula="y ~ X1", proxy="Q1", labeled="R")


def test_nonpositive_pi_for_labeled_raises(sample_df):
    bad = sample_df.copy()
    bad.loc[0, "pi"] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        DSLData.from_frame(
            bad, formula="y ~ X1", proxy="Q1", labeled="R", sample_prob="pi"
        )
