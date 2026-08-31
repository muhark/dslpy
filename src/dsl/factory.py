"""
R-style single entry point.

The class API (:class:`~dsl.dsl.DSLLinear`, :class:`~dsl.dsl.DSLLogit`,
:class:`~dsl.dsl.DSLMean`, :class:`~dsl.metrics.DSLClassificationMetrics`) is the
primary interface. :func:`dsl` is a thin dispatcher for users coming from the R
``dsl`` package who prefer ``dsl(model="lm", ...)``.
"""

from __future__ import annotations

from enum import Enum

import pandas as pd

from dsl.dsl import DSLLinear, DSLLogit, DSLMean
from dsl.metrics import DSLClassificationMetrics


class DSLModel(str, Enum):
    """Permitted ``model=`` values for :func:`dsl` (with a few aliases)."""

    LINEAR = "linear"
    LOGIT = "logit"
    MEAN = "mean"
    METRICS = "metrics"


_ALIASES: dict[str, DSLModel] = {
    "linear": DSLModel.LINEAR,
    "lm": DSLModel.LINEAR,
    "ols": DSLModel.LINEAR,
    "logit": DSLModel.LOGIT,
    "logistic": DSLModel.LOGIT,
    "mean": DSLModel.MEAN,
    "prevalence": DSLModel.MEAN,
    "metrics": DSLModel.METRICS,
    "classification": DSLModel.METRICS,
    "f1": DSLModel.METRICS,
}

_CLASSES = {
    DSLModel.LINEAR: DSLLinear,
    DSLModel.LOGIT: DSLLogit,
    DSLModel.MEAN: DSLMean,
    DSLModel.METRICS: DSLClassificationMetrics,
}


def dsl(model: str | DSLModel = "linear", *, data: pd.DataFrame | None = None, **kwargs):
    """
    Construct (and optionally fit) a DSL estimator by name.

    Parameters
    ----------
    model : {"linear"/"lm", "logit"/"logistic", "mean"/"prevalence", "metrics"/"f1"}
        Which estimator to build.
    data : pandas.DataFrame, optional
        If given, the estimator is fitted on ``data`` and the fitted object is
        returned. Otherwise an unfitted, configured estimator is returned.
    **kwargs :
        Forwarded verbatim to the estimator class constructor.

    Returns
    -------
    A ``DSL*`` estimator instance (fitted iff ``data`` was supplied).

    Examples
    --------
    >>> dsl("logit", data=df, formula="Y ~ X1 + X2", proxy="Q", labeled="R")
    >>> dsl("f1", data=df, gold="Y", predicted="Y_llm", sample_prob="pi")
    """
    key = model.value if isinstance(model, DSLModel) else str(model).lower()
    if key not in _ALIASES:
        allowed = sorted(_ALIASES)
        msg = f"unknown model {model!r}; choose one of {allowed}"
        raise ValueError(msg)
    estimator = _CLASSES[_ALIASES[key]](**kwargs)
    return estimator.fit(data) if data is not None else estimator
