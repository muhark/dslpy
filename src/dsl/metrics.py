r"""
Design-based estimation of binary-classifier evaluation metrics.

Given gold labels ``Y`` on a random (possibly stratified) subset and a
classifier's predictions ``Yhat`` for *every* row, :class:`DSLClassificationMetrics`
estimates the classifier's **accuracy, precision, recall and F1** over the full
corpus, with valid standard errors, using the same design-based correction as
the rest of ``dsl``.

Each metric is a smooth function of a few *Y-dependent means*:

* accuracy  ``= E[ Yhat*Y + (1-Yhat)*(1-Y) ]``
* TP ``= E[Yhat*Y]``,  FP ``= E[Yhat*(1-Y)]``,  FN ``= E[(1-Yhat)*Y]``
* precision ``= TP / (TP+FP)``,  recall ``= TP / (TP+FN)``,
  F1 ``= 2 TP / (2 TP + FP + FN)``

Each mean is estimated with the AIPW pseudo-outcome
``psi_i = ghat_i + (R_i / pi_i) (m_i - ghat_i)`` built from a single cross-fitted
nuisance ``ghat = E[Y | features, R = 1]`` (so all four share one forest), and
the ratios get delta-method standard errors from the joint covariance of the
pseudo-outcomes.

This is an extension beyond the NeurIPS paper (which covers means and regression
coefficients); the construction is standard AIPW + delta method. F1 / precision /
recall are non-linear, so the estimates are consistent and asymptotically
normal but carry mild finite-sample ratio bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from dsl.data_utils import DSLData
from dsl.dsl import _aggregate_splits, _DSLBase
from dsl.estimators import ModelResult

_METRIC_NAMES = ["accuracy", "precision", "recall", "f1"]


class DSLClassificationMetrics(_DSLBase):
    """
    Design-based accuracy / precision / recall / F1 for a binary classifier.

    Parameters
    ----------
    gold : str
        Gold-label column. ``NaN`` (or ``labeled == 0``) marks unlabeled rows.
    predicted : str
        The classifier's predicted-label column, observed for every row -- this
        is the classifier being *evaluated*.
    proxy : str or list of str, optional
        Feature column(s) for the nuisance ``E[Y | features, R = 1]``. Defaults
        to the (0/1-recoded) ``predicted`` column.
    covariates : str or list of str, optional
        Extra nuisance features (patsy terms allowed), e.g. a model confidence
        score or embedding distance.
    positive_class : hashable, default 1
        Which label value counts as "positive" for precision / recall / F1.
    sample_prob : str or float, optional
        Known sampling probability ``pi`` (column or constant). Defaults to 1.0.
    labeled : str, optional
        Binary column flagging labeled rows. Defaults to ``gold.notna()``.
    n_cross_fit, n_sample_splits : int
        Cross-fitting folds and outer sample-splitting repetitions.
    sl_estimator, sl_kwargs :
        Nuisance learner class / kwargs (default
        :class:`~sklearn.ensemble.RandomForestRegressor`).

    After :meth:`fit`: ``accuracy_``, ``precision_``, ``recall_``, ``f1_``
    scalars; ``coef_`` / ``se_`` / ``vcov_`` (ordered accuracy, precision,
    recall, F1); ``metrics_frame_`` (a tidy table); and ``result_``.
    """

    # Mean-type functional; match DSLMean and leave the nuisance unweighted.
    _ipw = False

    def __init__(
        self,
        *,
        gold: str,
        predicted: str,
        proxy: str | list[str] | None = None,
        covariates: str | list[str] | None = None,
        positive_class: object = 1,
        sample_prob: str | float | None = None,
        labeled: str | None = None,
        n_cross_fit: int = 5,
        n_sample_splits: int = 1,
        sl_estimator: type = RandomForestRegressor,
        sl_kwargs: dict | None = None,
        random_state: int = 634,
    ) -> None:
        self._user_proxy = proxy
        super().__init__(
            proxy=proxy if proxy is not None else "__pred__",
            covariates=covariates,
            outcome="__gold__",
            sample_prob=sample_prob,
            labeled=labeled,
            n_cross_fit=n_cross_fit,
            n_sample_splits=n_sample_splits,
            sl_estimator=sl_estimator,
            sl_kwargs=sl_kwargs,
            random_state=random_state,
        )
        self.gold = gold
        self.predicted = predicted
        self.positive_class = positive_class

    # ------------------------------------------------------------------ data
    def _build_data(self, data: pd.DataFrame) -> DSLData:
        for col in (self.gold, self.predicted):
            if col not in data.columns:
                msg = f"column {col!r} not found in DataFrame"
                raise KeyError(msg)
        df = data.copy()
        gold_raw = df[self.gold].to_numpy()
        missing = pd.isna(df[self.gold]).to_numpy()
        df["__gold__"] = np.where(missing, np.nan, (gold_raw == self.positive_class).astype(float))
        df["__pred__"] = (df[self.predicted].to_numpy() == self.positive_class).astype(float)
        self._yhat = df["__pred__"].to_numpy(dtype=float)
        return DSLData.from_frame(
            df,
            outcome="__gold__",
            proxy=self.proxy,
            covariates=self.covariates,
            labeled=self.labeled,
            sample_prob=self.sample_prob,
        )

    # ------------------------------------------------------------------ fit
    def fit(self, data: pd.DataFrame) -> DSLClassificationMetrics:
        self.data_ = self._build_data(data)
        d = self.data_
        if d.n_labeled < self.n_cross_fit:
            msg = (
                f"need at least n_cross_fit={self.n_cross_fit} labeled units, "
                f"got {d.n_labeled}"
            )
            raise ValueError(msg)

        rng = np.random.default_rng(self.random_state)
        points: list[np.ndarray] = []
        ses: list[np.ndarray] = []
        vcovs: list[np.ndarray | None] = []
        for _ in range(self.n_sample_splits):
            ghat = self._crossfit_ghat(d, rng)
            psi = self._derived_pseudo_outcomes(self._yhat, d, ghat)
            means = psi.mean(axis=0)
            cov_means = np.cov(psi, rowvar=False) / d.n
            metrics, jac = self._metric_map(means)
            cov_metrics = jac @ cov_means @ jac.T
            points.append(metrics)
            ses.append(np.sqrt(np.clip(np.diag(cov_metrics), 0.0, None)))
            vcovs.append(cov_metrics)

        coef, se, vcov = _aggregate_splits(points, ses, vcovs)
        self.result_ = ModelResult(coef=coef, se=se, vcov=vcov, names=_METRIC_NAMES)
        self.coef_ = coef
        self.se_ = se
        self.vcov_ = vcov
        self.accuracy_, self.precision_, self.recall_, self.f1_ = coef
        self.metrics_ = dict(zip(_METRIC_NAMES, coef))
        ci = self.result_.confidence_intervals()
        self.metrics_frame_ = pd.DataFrame(
            {
                "metric": _METRIC_NAMES,
                "estimate": coef,
                "se": se,
                "ci_lower": ci[:, 0],
                "ci_upper": ci[:, 1],
            }
        )
        return self

    # -------------------------------------------------------------- internals
    @staticmethod
    def _derived_pseudo_outcomes(
        yhat: np.ndarray, d: DSLData, ghat: np.ndarray
    ) -> np.ndarray:
        """(n, 4) AIPW pseudo-outcomes for [accuracy-indicator, TP, FP, FN]."""
        y_filled = np.where(d.R, d.y, 0.0)
        pi_safe = np.where(d.R, d.pi, 1.0)
        w = np.where(d.R, 1.0, 0.0) / pi_safe  # R_i / pi_i

        def aipw(m_full: np.ndarray, ghat_m: np.ndarray) -> np.ndarray:
            return ghat_m + w * (m_full - ghat_m)

        psi_acc = aipw(
            yhat * y_filled + (1 - yhat) * (1 - y_filled),
            yhat * ghat + (1 - yhat) * (1 - ghat),
        )
        psi_tp = aipw(yhat * y_filled, yhat * ghat)
        psi_fp = aipw(yhat * (1 - y_filled), yhat * (1 - ghat))
        psi_fn = aipw((1 - yhat) * y_filled, (1 - yhat) * ghat)
        return np.column_stack([psi_acc, psi_tp, psi_fp, psi_fn])

    @staticmethod
    def _metric_map(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map debiased means [acc, tp, fp, fn] -> [acc, prec, rec, f1] + Jacobian."""
        acc, tp, fp, fn = m
        pp = tp + fp  # predicted positives
        ap = tp + fn  # actual positives
        denom_f1 = 2 * tp + fp + fn

        prec = tp / pp if pp > 0 else np.nan
        rec = tp / ap if ap > 0 else np.nan
        f1 = 2 * tp / denom_f1 if denom_f1 > 0 else np.nan
        metrics = np.array([acc, prec, rec, f1])

        jac = np.zeros((4, 4))
        jac[0, 0] = 1.0
        if pp > 0:
            jac[1, 1] = fp / pp**2
            jac[1, 2] = -tp / pp**2
        if ap > 0:
            jac[2, 1] = fn / ap**2
            jac[2, 3] = -tp / ap**2
        if denom_f1 > 0:
            jac[3, 1] = 2 * (fp + fn) / denom_f1**2
            jac[3, 2] = -2 * tp / denom_f1**2
            jac[3, 3] = -2 * tp / denom_f1**2
        return metrics, jac

    def summary(self, alpha: float = 0.05) -> str:
        return self.result_.summary(alpha)
