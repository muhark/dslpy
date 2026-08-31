"""
Data utilities for Design-based Supervised Learning models.

Authors:
  - Musashi Hinck

``DSLData`` materialises a :class:`pandas.DataFrame` plus a column/formula
specification into the plain NumPy arrays the DSL orchestrator needs:

* ``y``   -- the gold-standard outcome (``NaN`` where the unit is unlabeled),
* ``X``   -- the target regression design matrix (intercept first), or ``None``
             for a mean/prevalence estimand,
* ``Z``   -- the feature matrix for the nuisance model ``g(Q, X)``, namely the
             proxy column(s) stacked with the covariate design,
* ``R``   -- the binary labeled indicator,
* ``pi``  -- the known gold-standard sampling probability for each unit.

This mirrors the R reference implementation (``function/help_debias_measure.R``
``fit_model``), which builds the nuisance design from ``unique(c(proxy,
covariates))`` and the target design from ``model.matrix(formula_logit, ...)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import patsy


def _as_str_list(value: str | list[str] | tuple[str, ...] | None, argname: str) -> list[str]:
    """Coerce ``value`` to a list of column-name strings, raising ``TypeError`` otherwise."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        bad = [v for v in value if not isinstance(v, str)]
        if bad:
            msg = f"{argname} must be a string or a list of strings, got non-string entries: {bad!r}"
            raise TypeError(msg)
        return list(value)
    msg = f"{argname} must be a string or a list of strings, got {type(value).__name__}"
    raise TypeError(msg)


def _design_from_terms(terms: list[str], data: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build an intercept-free design matrix for ``terms`` via patsy (treatment coding).

    Numeric columns pass through unchanged; categorical columns are dummy-expanded
    with the first level dropped, matching R's ``model.matrix(~ terms)[, -1]``.
    """
    if not terms:
        return np.empty((len(data), 0), dtype=float), []
    formula = " + ".join(terms)
    dm = patsy.dmatrix(f"{formula}", data, return_type="dataframe")
    if "Intercept" in dm.columns:
        dm = dm.drop(columns="Intercept")
    return dm.to_numpy(dtype=float), list(dm.columns)


@dataclass
class DSLData:
    """Materialised arrays for a single DSL fit."""

    y: np.ndarray
    X: np.ndarray | None
    design_terms: list[str] | None
    Z: np.ndarray
    nuisance_terms: list[str]
    R: np.ndarray
    pi: np.ndarray
    outcome: str
    prediction: np.ndarray | None = None

    @property
    def n(self) -> int:
        return self.y.shape[0]

    @property
    def n_labeled(self) -> int:
        return int(np.count_nonzero(self.R))

    @classmethod
    def from_frame(
        cls,
        data: pd.DataFrame,
        *,
        proxy: str | list[str],
        formula: str | None = None,
        design_cols: str | list[str] | None = None,
        outcome: str | None = None,
        covariates: str | list[str] | None = None,
        prediction: str | list[str] | None = None,
        labeled: str | None = None,
        sample_prob: str | float | None = None,
    ) -> DSLData:
        if not isinstance(data, pd.DataFrame):
            msg = "data must be a pandas DataFrame"
            raise TypeError(msg)

        proxy_cols = _as_str_list(proxy, "proxy")
        if not proxy_cols:
            msg = "at least one proxy column must be specified"
            raise ValueError(msg)
        covariate_cols = _as_str_list(covariates, "covariates")
        prediction_cols = _as_str_list(prediction, "prediction")
        design_col_list = _as_str_list(design_cols, "design_cols")

        # --- target design matrix X and outcome name -------------------------------
        if formula is not None:
            if "~" not in formula:
                msg = "formula must contain '~' separating outcome from predictors"
                raise ValueError(msg)
            lhs, rhs = (side.strip() for side in formula.split("~", 1))
            if not lhs:
                msg = "formula must have an outcome term on the left-hand side"
                raise ValueError(msg)
            outcome_name = lhs
            if outcome_name not in data.columns:
                msg = (
                    f"formula left-hand side {outcome_name!r} must be a plain column "
                    "name (transform the outcome before calling fit)"
                )
                raise ValueError(msg)
            dm = patsy.dmatrix(rhs, data, return_type="dataframe")
            X = dm.to_numpy(dtype=float)
            design_terms: list[str] | None = list(dm.columns)
        elif design_col_list:
            if outcome is None:
                msg = "outcome must be specified when using design_cols"
                raise TypeError(msg)
            outcome_name = outcome
            X = np.column_stack(
                [np.ones(len(data)), data[design_col_list].to_numpy(dtype=float)]
            )
            design_terms = ["Intercept", *design_col_list]
        else:
            if outcome is None:
                msg = "outcome must be specified when no formula/design_cols are given"
                raise TypeError(msg)
            outcome_name = outcome
            X = None
            design_terms = None

        # ``proxy`` entries are always plain columns; ``covariates`` may be patsy
        # terms (e.g. ``"C(region)"``, ``"bs(age, df=4)"``) and are validated by
        # patsy when the covariate design is built below.
        _require_columns(data, [outcome_name, *proxy_cols])

        y = data[outcome_name].to_numpy(dtype=float)

        # --- nuisance feature matrix Z = [proxy | covariate design] ---------------
        Z_proxy = data[proxy_cols].to_numpy(dtype=float)
        Z_cov, cov_terms = _design_from_terms(covariate_cols, data)
        Z = np.column_stack([Z_proxy, Z_cov]) if Z_cov.shape[1] else Z_proxy
        nuisance_terms = [*proxy_cols, *cov_terms]

        # --- labeled indicator R ------------------------------------------------------
        if labeled is not None:
            _require_columns(data, [labeled])
            R = data[labeled].to_numpy()
            R = np.asarray(R != 0, dtype=bool)
        else:
            R = data[outcome_name].notna().to_numpy()

        # --- sampling probabilities pi ---------------------------------------------
        if sample_prob is None:
            pi = np.ones(len(data), dtype=float)
        elif isinstance(sample_prob, str):
            _require_columns(data, [sample_prob])
            pi = data[sample_prob].to_numpy(dtype=float)
        else:
            pi = np.full(len(data), float(sample_prob), dtype=float)

        if np.any(~np.isfinite(pi[R])) or np.any(pi[R] <= 0):
            msg = "sampling probabilities must be strictly positive and finite for labeled units"
            raise ValueError(msg)
        if np.any(np.isnan(y[R])):
            msg = "labeled units (R == 1) must have a non-missing outcome"
            raise ValueError(msg)

        # --- directly-supplied prediction (plug-in nuisance) ---------------------
        prediction_arr: np.ndarray | None = None
        if prediction_cols:
            _require_columns(data, prediction_cols)
            prediction_arr = data[prediction_cols].to_numpy(dtype=float).mean(axis=1)
            if np.any(~np.isfinite(prediction_arr)):
                msg = "prediction columns must be fully observed and finite"
                raise ValueError(msg)

        return cls(
            y=y,
            X=X,
            design_terms=design_terms,
            Z=Z,
            nuisance_terms=nuisance_terms,
            R=R,
            pi=pi,
            outcome=outcome_name,
            prediction=prediction_arr,
        )


def _require_columns(data: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        msg = f"columns not found in DataFrame: {missing}"
        raise KeyError(msg)
