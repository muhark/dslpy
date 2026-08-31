"""
Nuisance model ``g(Q, X) = E[Y | Q, X, R = 1]`` for Design-based Supervised Learning.

This mirrors ``fit_model`` / ``fit_test`` in the R reference
(``function/help_debias_measure.R``): a regression learner is trained on the
labeled units only, optionally inverse-propensity weighted by ``1 / pi``, and
used to produce continuous predictions (even for a binary outcome).

Any scikit-learn style regressor class works; ``RandomForestRegressor`` is the
default stand-in for R's ``grf::regression_forest``.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor


class NuisanceModel:
    """Thin wrapper around a scikit-learn regressor used as the DSL nuisance ``g``."""

    def __init__(
        self,
        estimator_cls: type = RandomForestRegressor,
        estimator_kwargs: dict | None = None,
        *,
        ipw: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.estimator_cls = estimator_cls
        self.estimator_kwargs = dict(estimator_kwargs or {})
        self.ipw = ipw
        self.random_state = random_state
        self.estimator_: object | None = None

    def _build(self) -> object:
        kwargs = dict(self.estimator_kwargs)
        if self.random_state is not None and "random_state" not in kwargs:
            try:
                return self.estimator_cls(random_state=self.random_state, **kwargs)
            except TypeError:
                pass
        return self.estimator_cls(**kwargs)

    def fit(self, Z: np.ndarray, y: np.ndarray, pi: np.ndarray | None = None) -> NuisanceModel:
        """Fit ``g`` on ``(Z, y)`` (already restricted to labeled units).

        ``pi`` is the per-row sampling probability for those same rows; when
        ``ipw`` is enabled the learner is weighted by ``1 / pi``.
        """
        estimator = self._build()
        sample_weight = None
        if self.ipw:
            if pi is None:
                msg = "pi is required when ipw=True"
                raise ValueError(msg)
            sample_weight = 1.0 / np.asarray(pi, dtype=float)
        try:
            estimator.fit(Z, y, sample_weight=sample_weight)
        except TypeError:
            if sample_weight is not None:
                raise
            estimator.fit(Z, y)
        self.estimator_ = estimator
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        if self.estimator_ is None:
            msg = "NuisanceModel must be fit before calling predict"
            raise RuntimeError(msg)
        return np.asarray(self.estimator_.predict(Z), dtype=float)
