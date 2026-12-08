"""Weighted risk score fusion for MAHLV (FR7)."""

from __future__ import annotations

import math

from mahlv.core.config import WeightsConfig
from mahlv.core.models import SignalScores


class ScoreFusion:
    """Computes weighted linear fusion S = sum(w_k * r_k) in [0.0, 1.0]."""

    def __init__(self, weights: WeightsConfig) -> None:
        w = weights.as_tuple()
        if any(val < 0.0 for val in w):
            raise ValueError("All weights must be non-negative.")
        if not math.isclose(sum(w), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Weights must sum to 1.0, got {sum(w):.6f}.")
        self._weights = w

    @property
    def weights(self) -> tuple[float, float, float, float, float]:
        """Return the 5-tuple of fusion weights."""
        return self._weights

    def fuse(self, signals: SignalScores) -> float:
        """Compute fused risk score S from SignalScores."""
        raw = sum(w * r for w, r in zip(self._weights, signals.as_tuple()))
        return min(max(raw, 0.0), 1.0)
