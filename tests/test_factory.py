"""
Tests for the dsl() dispatch factory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dsl import DSLClassificationMetrics, DSLLinear, DSLLogit, DSLMean, DSLModel, dsl


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("linear", DSLLinear),
        ("lm", DSLLinear),
        ("ols", DSLLinear),
        ("logit", DSLLogit),
        ("logistic", DSLLogit),
        ("mean", DSLMean),
        ("prevalence", DSLMean),
        ("metrics", DSLClassificationMetrics),
        ("f1", DSLClassificationMetrics),
        ("classification", DSLClassificationMetrics),
    ],
)
def test_dsl_dispatches_to_class(name, cls):
    if cls is DSLMean:
        est = dsl(name, outcome="Y", proxy="Q")
    elif cls is DSLClassificationMetrics:
        est = dsl(name, gold="Y", predicted="Yhat")
    else:
        est = dsl(name, formula="Y ~ X1", proxy="Q")
    assert isinstance(est, cls)


def test_dsl_accepts_enum_member():
    est = dsl(DSLModel.LOGIT, formula="Y ~ X1", proxy="Q")
    assert isinstance(est, DSLLogit)


def test_dsl_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown model"):
        dsl("poisson", formula="Y ~ X1", proxy="Q")


def test_dsl_fits_when_data_supplied():
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(size=n)
    pred = y + 0.5 * x + rng.normal(scale=0.5, size=n)
    R = rng.binomial(1, 0.3, size=n)
    df = pd.DataFrame(
        {
            "Y": np.where(R == 1, y, np.nan),
            "pred": pred,
            "X1": x,
            "pi": R.mean(),
            "R": R,
        }
    )
    fitted = dsl(
        "lm", data=df, formula="Y ~ X1", prediction="pred",
        sample_prob="pi", labeled="R",
    )
    assert isinstance(fitted, DSLLinear)
    assert hasattr(fitted, "coef_")
    assert fitted.coef_.shape == (2,)
