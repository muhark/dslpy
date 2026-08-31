# dsl

_WIP Repository for Python implementation of Design-based Supervised Learning_.

Design-based Supervised Learning (DSL) is a framework for unbiased estimation of parameters using imperfect surrogates with arbitrary errors and a subset of randomly sampled gold-standard observations.

This repository provides a Python implementation of DSL (in addition to the [existing R package](https://naokiegami.com/dsl/)). Currently implemented:

- `DSLMean` — mean / class prevalence
- `DSLLogit` — logistic regression
- `DSLLinear` — linear regression (OLS, HC0 robust SEs)
- `DSLClassificationMetrics` — accuracy / precision / recall / F1 of a classifier

Fixed-effects regression is planned. A single-entry-point `dsl(model="logit", …)`
factory dispatches to these classes for users coming from the R package.

## Usage

_Note: This is a work in progress. The API may change._

```python
import numpy as np
import pandas as pd
from dsl import DSLLogit

# `y` is hand-labeled for a random subset (R == 1); `Q1` is an imperfect surrogate
# (e.g. an LLM label); `pi` is the known probability a unit was sampled for labeling.
data = pd.DataFrame({
    "y":  [1.0, 0.0, np.nan, np.nan, 1.0, np.nan],
    "Q1": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
    "X1": [0.3, -1.2, 0.7, 1.1, -0.4, 0.2],
    "X2": [1.0, 0.5, -0.3, 0.8, 0.1, -0.9],
    "pi": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    "R":  [1, 1, 0, 0, 1, 0],
})

model = DSLLogit(
    formula="y ~ X1 + X2",   # the regression you would run on fully-observed y
    proxy="Q1",              # surrogate label column(s)
    covariates="X1",         # extra features for the nuisance model g(Q, X)
    sample_prob="pi",
    labeled="R",
    n_cross_fit=2,
).fit(data)

print(model.coef_)        # ordered as model.result_.names
print(model.summary())
```

`formula` is a [patsy](https://patsy.readthedocs.io/) formula, so transforms,
interactions, and categoricals work as usual —
`"y ~ X1 + I(X1**2) + X2 * C(region)"` — and `covariates` accepts the same term
syntax. The left-hand side must be a plain column name. If you would rather pass
the design matrix columns directly, use `design_cols=[...]` with `outcome=...`
instead of `formula`.

`DSLLinear` and `DSLLogit` also accept `prediction="col"` in place of
`proxy=`/`covariates=`: the named column is used as the nuisance `ĝ` **directly**
(no cross-fitted forest), matching the R `dsl` package's `prediction=` argument.
This is the fast, deterministic path when you already have out-of-model
predictions for every row.

### Evaluating a classifier

To estimate how good an LLM/model classifier is over a full corpus from only a
small gold subset:

```python
from dsl import DSLClassificationMetrics

m = DSLClassificationMetrics(
    gold="Y",              # hand labels, NaN where not labeled
    predicted="Y_llm",     # the classifier's label for every row (what we evaluate)
    covariates="confidence",  # optional extra features for the nuisance E[Y | …]
    sample_prob="pi",
    labeled="R",
).fit(df)

print(m.metrics_frame_)    # accuracy / precision / recall / f1 + SE + 95% CI
m.f1_, m.accuracy_
```

Each metric is an AIPW-debiased mean (or a delta-method function of three of
them), so the estimates stay valid — and unbiased under stratified gold sampling
— where the naive labeled-subset numbers do not.



## Links to Papers

- [Paper I (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/file/d862f7f5445255090de13b825b880d59-Paper-Conference.pdf)
- [Paper II (Sociological Methods and Research)](https://journals.sagepub.com/doi/abs/10.1177/00491241251333372?mi=ehikzz)
- [Paper III (Under Review)](https://naokiegami.com/paper/dsl_ss.pdf)

## Companion R Package

See [https://naokiegami.com/dsl/](https://naokiegami.com/dsl/).


