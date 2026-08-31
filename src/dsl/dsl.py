r"""
Design-based Supervised Learning (DSL) estimators.

Authors:
  - Musashi Hinck

DSL gives valid downstream inference when a regression is run on outcomes that
are mostly *predicted* (by an LLM or other imperfect "surrogate"), with only a
random subset hand-labeled. It debiases the surrogate labels using the labeled
subset and the known sampling probabilities.

Algorithm (per :class:`DSLLogit` / :class:`DSLLinear` / :class:`DSLMean`)
=======================================================================

Given data ``{R_i, R_i Y_i, Q_i, X_i}`` and known gold-standard sampling
probability ``pi_i``:

1. Randomly assign the **labeled** units to ``K`` cross-fitting folds.
2. For each fold ``k``: fit ``g_k = E[Y | Q, X, R = 1]`` on the labeled units
   *not* in ``k`` (inverse-propensity weighted for the logit estimand), then
   predict on the held-out labeled fold and on every unlabeled unit.
3. Build the bias-corrected pseudo-outcome (eq. 4)

   .. math:: \tilde{Y}_i = \hat{g}(Q_i, X_i) + \frac{R_i}{\pi_i}
             \bigl(Y_i - \hat{g}(Q_i, X_i)\bigr)

   Unlabeled units get ``\tilde{Y}_i = \hat{g}(Q_i, X_i)`` averaged over the
   ``K`` fold models.
4. Solve the target estimating equation with ``\tilde{Y}`` in place of ``Y``
   (eq. 5) and report a heteroskedasticity-robust sandwich variance.
5. Optionally repeat 1--4 over ``n_sample_splits`` random fold assignments and
   combine with the double-ML median rule
   ``coef = median_s(coef_s)``,
   ``se = sqrt(median_s(se_s^2 + (coef_s - coef)^2))``,
   ``vcov = median_s(V_s + (coef_s - coef)(coef_s - coef)')``.

The terminal estimating equation is: the GMM logistic score for
:class:`DSLLogit`, ordinary least squares with an HC0 sandwich for
:class:`DSLLinear`, and the sample mean for :class:`DSLMean`.

This follows the reference R implementations -- the NeurIPS replication's
``debias_logit`` / ``debias_measure`` and the published ``dsl`` package's
``model = "lm"`` -- with ``cross_fit`` / ``sample_split`` renamed to
``n_cross_fit`` / ``n_sample_splits``. Passing ``prediction=`` uses a supplied
column as the nuisance directly instead of cross-fitting one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from dsl.data_utils import DSLData
from dsl.estimators import (
    LinearRegression,
    LogisticRegression,
    MeanEstimator,
    ModelResult,
)
from dsl.nuisance import NuisanceModel


def _aggregate_splits(
    points: list[np.ndarray],
    ses: list[np.ndarray],
    vcovs: list[np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Double-ML combination over sample splits (matches the published R ``dsl``).

    ``coef = median_s(b_s)``,
    ``se   = sqrt(median_s(se_s^2 + (b_s - coef)^2))``,
    ``vcov = median_s(V_s + (b_s - coef)(b_s - coef)')`` (symmetrised).
    """
    point_mat = np.vstack(points)
    se_mat = np.vstack(ses)
    coef = np.median(point_mat, axis=0)
    se = np.sqrt(np.median(se_mat**2 + (point_mat - coef) ** 2, axis=0))

    vcov: np.ndarray | None
    if any(v is None for v in vcovs):
        vcov = None
    else:
        adjusted = [
            v + np.outer(point_mat[s] - coef, point_mat[s] - coef)
            for s, v in enumerate(vcovs)
        ]
        vcov = np.median(np.stack(adjusted), axis=0)
        vcov = 0.5 * (vcov + vcov.T)
    return coef, se, vcov


class _DSLBase:
    """Shared cross-fitting / sample-splitting orchestration for DSL estimators."""

    #: whether the nuisance model is inverse-propensity weighted (logit: yes, mean: no)
    _ipw: bool = True

    def __init__(
        self,
        *,
        proxy: str | list[str] | None = None,
        covariates: str | list[str] | None = None,
        outcome: str | None = None,
        prediction: str | list[str] | None = None,
        sample_prob: str | float | None = None,
        labeled: str | None = None,
        n_cross_fit: int = 2,
        n_sample_splits: int = 1,
        sl_estimator: type = RandomForestRegressor,
        sl_kwargs: dict | None = None,
        random_state: int = 634,
    ) -> None:
        if proxy is None and prediction is None:
            msg = "specify proxy (to learn the nuisance) or prediction (to plug it in directly)"
            raise ValueError(msg)
        self.proxy = proxy if proxy is not None else prediction
        self.covariates = covariates
        self.outcome = outcome
        self.prediction = prediction
        self.sample_prob = sample_prob
        self.labeled = labeled
        self.n_cross_fit = int(n_cross_fit)
        self.n_sample_splits = int(n_sample_splits)
        self.sl_estimator = sl_estimator
        self.sl_kwargs = dict(sl_kwargs or {})
        self.random_state = int(random_state)
        if self.n_cross_fit < 2:
            msg = "n_cross_fit must be at least 2"
            raise ValueError(msg)
        if self.n_sample_splits < 1:
            msg = "n_sample_splits must be at least 1"
            raise ValueError(msg)

    # ------------------------------------------------------------------ hooks
    def _build_data(self, data: pd.DataFrame) -> DSLData:
        raise NotImplementedError

    def _fit_terminal(self, ytilde: np.ndarray, data: DSLData) -> ModelResult:
        raise NotImplementedError

    # ------------------------------------------------------------------ fit
    def fit(self, data: pd.DataFrame) -> _DSLBase:
        self.data_ = self._build_data(data)
        if self.prediction is None and self.data_.n_labeled < self.n_cross_fit:
            msg = (
                f"need at least n_cross_fit={self.n_cross_fit} labeled units, "
                f"got {self.data_.n_labeled}"
            )
            raise ValueError(msg)

        rng = np.random.default_rng(self.random_state)
        # A directly-supplied prediction column is deterministic: one "split".
        n_splits = 1 if self.prediction is not None else self.n_sample_splits
        points: list[np.ndarray] = []
        ses: list[np.ndarray] = []
        vcovs: list[np.ndarray | None] = []
        for _ in range(n_splits):
            ytilde = self._pseudo_outcome(self.data_, rng)
            res = self._fit_terminal(ytilde, self.data_)
            points.append(np.atleast_1d(res.coef))
            ses.append(np.atleast_1d(res.se))
            vcovs.append(res.vcov)

        coef, se, vcov = _aggregate_splits(points, ses, vcovs)
        self.result_ = ModelResult(
            coef=coef, se=se, vcov=vcov, names=self.data_.design_terms
        )
        self.coef_ = coef
        self.se_ = se
        self.vcov_ = vcov
        self.pseudo_outcome_ = ytilde
        return self

    # --------------------------------------------------------- pseudo-outcome
    def _crossfit_ghat(self, d: DSLData, rng: np.random.Generator) -> np.ndarray:
        r"""Per-row nuisance predictions ``\hat{g}(Q, X) = E[Y | Q, X, R = 1]``.

        Labeled units get their out-of-fold prediction; unlabeled units get the
        average over the ``n_cross_fit`` fold models. When ``prediction=`` was
        supplied that column is returned as-is (no cross-fitting).
        """
        if d.prediction is not None:
            return d.prediction

        k = self.n_cross_fit
        idx_labeled = np.flatnonzero(d.R)
        idx_unlabeled = np.flatnonzero(~d.R)
        folds = rng.integers(0, k, size=idx_labeled.shape[0])

        ghat = np.zeros(d.n, dtype=float)
        assigned = np.zeros(d.n, dtype=bool)
        unlab_sum = np.zeros(idx_unlabeled.shape[0], dtype=float)
        unlab_models = 0

        for fold in range(k):
            train_mask = folds != fold
            test_mask = ~train_mask
            if not train_mask.any() or not test_mask.any():
                continue
            tr = idx_labeled[train_mask]
            te = idx_labeled[test_mask]

            nm = NuisanceModel(
                self.sl_estimator,
                self.sl_kwargs,
                ipw=self._ipw,
                random_state=self.random_state + fold,
            )
            nm.fit(d.Z[tr], d.y[tr], d.pi[tr])
            ghat[te] = nm.predict(d.Z[te])
            assigned[te] = True

            if idx_unlabeled.shape[0]:
                unlab_sum += nm.predict(d.Z[idx_unlabeled])
                unlab_models += 1

        if idx_unlabeled.shape[0]:
            ghat[idx_unlabeled] = unlab_sum / max(unlab_models, 1)
            assigned[idx_unlabeled] = True

        # Fallback for the (vanishingly rare) case where a labeled unit never
        # landed in a usable test fold: predict it from a full labeled-data fit.
        missed = idx_labeled[~assigned[idx_labeled]]
        if missed.size:
            nm = NuisanceModel(
                self.sl_estimator,
                self.sl_kwargs,
                ipw=self._ipw,
                random_state=self.random_state,
            )
            nm.fit(d.Z[idx_labeled], d.y[idx_labeled], d.pi[idx_labeled])
            ghat[missed] = nm.predict(d.Z[missed])

        return ghat

    def _pseudo_outcome(self, d: DSLData, rng: np.random.Generator) -> np.ndarray:
        r"""Bias-corrected pseudo-outcome ``\hat{g} + R (Y - \hat{g}) / \pi``."""
        ghat = self._crossfit_ghat(d, rng)
        y_filled = np.where(d.R, d.y, 0.0)
        pi_safe = np.where(d.R, d.pi, 1.0)
        return ghat + d.R * (y_filled - ghat) / pi_safe


class DSLLogit(_DSLBase):
    """
    Design-based logistic regression.

    Parameters
    ----------
    formula : str, optional
        Patsy formula, e.g. ``"Y ~ X1 + X1_2 + X2 + X4"``. The left-hand side
        names the gold-standard outcome column. Mutually exclusive with
        ``design_cols``.
    design_cols : str or list of str, optional
        Explicit predictor columns; an intercept is prepended. Requires
        ``outcome``.
    outcome : str, optional
        Outcome column name (only needed with ``design_cols``).
    proxy : str or list of str
        Surrogate/predicted-label column(s) ``Q``.
    covariates : str or list of str, optional
        Extra features for the nuisance model ``g(Q, X)`` beyond the proxy.
    sample_prob : str or float, optional
        Column of known gold-standard sampling probabilities ``pi`` (or a
        constant). Defaults to 1.0.
    labeled : str, optional
        Binary column flagging hand-labeled units. Defaults to
        ``outcome.notna()``.
    n_cross_fit, n_sample_splits : int
        Cross-fitting folds and outer sample-splitting repetitions.
    sl_estimator : scikit-learn regressor class
        Nuisance learner (default :class:`~sklearn.ensemble.RandomForestRegressor`,
        the stand-in for R's ``grf::regression_forest``).
    sl_kwargs : dict
        Keyword arguments forwarded to ``sl_estimator``.
    lam : float
        Ridge term for the GMM logistic solver (matches R's ``glogit``).

    After :meth:`fit`, exposes ``coef_``, ``se_``, ``vcov_`` and
    ``result_`` (a :class:`~dsl.estimators.ModelResult`).
    """

    _ipw = True

    def __init__(
        self,
        *,
        formula: str | None = None,
        design_cols: str | list[str] | None = None,
        outcome: str | None = None,
        proxy: str | list[str],
        covariates: str | list[str] | None = None,
        sample_prob: str | float | None = None,
        labeled: str | None = None,
        n_cross_fit: int = 2,
        n_sample_splits: int = 1,
        sl_estimator: type = RandomForestRegressor,
        sl_kwargs: dict | None = None,
        lam: float = 1e-5,
        random_state: int = 634,
    ) -> None:
        if formula is None and design_cols is None:
            msg = "DSLLogit requires either formula or design_cols"
            raise ValueError(msg)
        if formula is not None and design_cols is not None:
            msg = "pass only one of formula or design_cols"
            raise ValueError(msg)
        super().__init__(
            proxy=proxy,
            covariates=covariates,
            outcome=outcome,
            sample_prob=sample_prob,
            labeled=labeled,
            n_cross_fit=n_cross_fit,
            n_sample_splits=n_sample_splits,
            sl_estimator=sl_estimator,
            sl_kwargs=sl_kwargs,
            random_state=random_state,
        )
        self.formula = formula
        self.design_cols = design_cols
        self.lam = lam

    def _build_data(self, data: pd.DataFrame) -> DSLData:
        return DSLData.from_frame(
            data,
            proxy=self.proxy,
            formula=self.formula,
            design_cols=self.design_cols,
            outcome=self.outcome,
            covariates=self.covariates,
            labeled=self.labeled,
            sample_prob=self.sample_prob,
        )

    def _fit_terminal(self, ytilde: np.ndarray, data: DSLData) -> ModelResult:
        return LogisticRegression(lam=self.lam).fit(Y=ytilde, X=data.X)

    def summary(self, alpha: float = 0.05) -> str:
        return self.result_.summary(alpha)


class DSLMean(_DSLBase):
    """
    Design-based estimator of a mean / class prevalence ``E[Y]``.

    Same construction as :class:`DSLLogit` without a regression design: the
    nuisance model is *unweighted* (matching R's ``debias_measure``) and the
    terminal estimand is ``mean(Ytilde)`` with standard error
    ``sd(Ytilde) / sqrt(n)``.
    """

    _ipw = False

    def __init__(
        self,
        *,
        outcome: str,
        proxy: str | list[str],
        covariates: str | list[str] | None = None,
        sample_prob: str | float | None = None,
        labeled: str | None = None,
        n_cross_fit: int = 2,
        n_sample_splits: int = 1,
        sl_estimator: type = RandomForestRegressor,
        sl_kwargs: dict | None = None,
        random_state: int = 634,
    ) -> None:
        super().__init__(
            proxy=proxy,
            covariates=covariates,
            outcome=outcome,
            sample_prob=sample_prob,
            labeled=labeled,
            n_cross_fit=n_cross_fit,
            n_sample_splits=n_sample_splits,
            sl_estimator=sl_estimator,
            sl_kwargs=sl_kwargs,
            random_state=random_state,
        )

    def _build_data(self, data: pd.DataFrame) -> DSLData:
        return DSLData.from_frame(
            data,
            proxy=self.proxy,
            outcome=self.outcome,
            covariates=self.covariates,
            labeled=self.labeled,
            sample_prob=self.sample_prob,
        )

    def _fit_terminal(self, ytilde: np.ndarray, data: DSLData) -> ModelResult:
        res = MeanEstimator().fit(ytilde)
        res.names = [data.outcome]
        return res

    def summary(self, alpha: float = 0.05) -> str:
        return self.result_.summary(alpha)


class DSLLinear(_DSLBase):
    """
    Design-based linear regression (OLS).

    The terminal estimator is OLS of the bias-corrected pseudo-outcome on the
    design matrix, with an HC0 heteroskedasticity-robust variance -- the form
    the published R ``dsl`` package's ``model = "lm"`` moment condition reduces
    to when the regression design is not itself predicted.

    Parameters
    ----------
    formula : str, optional
        Patsy formula, e.g. ``"Y ~ X1 + X2"``. Mutually exclusive with
        ``design_cols``.
    design_cols : str or list of str, optional
        Explicit predictor columns; an intercept is prepended. Requires
        ``outcome``.
    outcome : str, optional
        Outcome column name (only needed with ``design_cols``).
    proxy : str or list of str, optional
        Surrogate column(s) used as features for the learned nuisance
        ``g(Q, X) = E[Y | Q, X, R = 1]``.
    prediction : str or list of str, optional
        Pre-computed prediction column(s) to use as ``g`` *directly*, skipping
        cross-fitting (mirrors the R ``dsl`` ``prediction=`` argument). Give
        either ``proxy`` or ``prediction``; if multiple ``prediction`` columns
        are given they are averaged.
    covariates : str or list of str, optional
        Extra features for the learned nuisance beyond the proxy (ignored when
        ``prediction`` is used).
    sample_prob : str or float, optional
        Column of known sampling probabilities ``pi`` (or a constant).
    labeled : str, optional
        Binary column flagging hand-labeled units. Defaults to
        ``outcome.notna()``.
    n_cross_fit, n_sample_splits : int
        Cross-fitting folds and outer sample-splitting repetitions (unused when
        ``prediction`` is supplied).
    sl_estimator, sl_kwargs :
        Nuisance learner class / kwargs (default
        :class:`~sklearn.ensemble.RandomForestRegressor`).
    """

    _ipw = True

    def __init__(
        self,
        *,
        formula: str | None = None,
        design_cols: str | list[str] | None = None,
        outcome: str | None = None,
        proxy: str | list[str] | None = None,
        prediction: str | list[str] | None = None,
        covariates: str | list[str] | None = None,
        sample_prob: str | float | None = None,
        labeled: str | None = None,
        n_cross_fit: int = 2,
        n_sample_splits: int = 1,
        sl_estimator: type = RandomForestRegressor,
        sl_kwargs: dict | None = None,
        random_state: int = 634,
    ) -> None:
        if formula is None and design_cols is None:
            msg = "DSLLinear requires either formula or design_cols"
            raise ValueError(msg)
        if formula is not None and design_cols is not None:
            msg = "pass only one of formula or design_cols"
            raise ValueError(msg)
        super().__init__(
            proxy=proxy,
            prediction=prediction,
            covariates=covariates,
            outcome=outcome,
            sample_prob=sample_prob,
            labeled=labeled,
            n_cross_fit=n_cross_fit,
            n_sample_splits=n_sample_splits,
            sl_estimator=sl_estimator,
            sl_kwargs=sl_kwargs,
            random_state=random_state,
        )
        self.formula = formula
        self.design_cols = design_cols

    def _build_data(self, data: pd.DataFrame) -> DSLData:
        return DSLData.from_frame(
            data,
            proxy=self.proxy,
            prediction=self.prediction,
            formula=self.formula,
            design_cols=self.design_cols,
            outcome=self.outcome,
            covariates=self.covariates,
            labeled=self.labeled,
            sample_prob=self.sample_prob,
        )

    def _fit_terminal(self, ytilde: np.ndarray, data: DSLData) -> ModelResult:
        return LinearRegression().fit(Y=ytilde, X=data.X)

    def summary(self, alpha: float = 0.05) -> str:
        return self.result_.summary(alpha)
