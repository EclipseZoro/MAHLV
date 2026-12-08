"""Unit tests for ScoreFusion and Proposition 1 (FR7)."""

from __future__ import annotations

import pytest

from mahlv.core.config import WeightsConfig
from mahlv.core.fusion import ScoreFusion
from mahlv.core.models import SignalScores


def test_score_fusion_weighted_sum() -> None:
    fusion = ScoreFusion(WeightsConfig(0.2, 0.2, 0.2, 0.2, 0.2))
    signals = SignalScores(r1=1.0, r2=0.0, r3=0.5, r4=0.0, r5=1.0)
    assert fusion.fuse(signals) == pytest.approx(0.5)


def test_score_fusion_all_zero_and_all_one() -> None:
    fusion = ScoreFusion(WeightsConfig(0.25, 0.15, 0.25, 0.15, 0.20))
    assert fusion.fuse(SignalScores(0.0, 0.0, 0.0, 0.0, 0.0)) == 0.0
    assert fusion.fuse(SignalScores(1.0, 1.0, 1.0, 1.0, 1.0)) == pytest.approx(1.0)


def test_proposition_1_single_signal_cannot_reach_tau_floor() -> None:
    tau_floor = 0.4
    fusion = ScoreFusion(WeightsConfig(0.2, 0.2, 0.2, 0.2, 0.2))
    for idx in range(5):
        vals = [0.0] * 5
        vals[idx] = 1.0
        score = fusion.fuse(SignalScores(*vals))
        assert score < tau_floor
