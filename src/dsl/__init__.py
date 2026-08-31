"""
Copyright (c) 2025 Musashi Hinck. All rights reserved.

dsl: Python Implementation of Design-based Supervised Learning (Egami, Hinck, Stewart and Wei 2023+)
"""

from __future__ import annotations

from dsl.dsl import DSLLinear, DSLLogit, DSLMean
from dsl.factory import DSLModel, dsl
from dsl.metrics import DSLClassificationMetrics

__version__ = "0.1.0"

__all__ = [
    "DSLClassificationMetrics",
    "DSLLinear",
    "DSLLogit",
    "DSLMean",
    "DSLModel",
    "__version__",
    "dsl",
]
