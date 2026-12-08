"""Unit tests for O(1) AdaptiveThresholdManager (FR9)."""

from __future__ import annotations

import math

import pytest

from mahlv.core.config import ThresholdsConfig
from mahlv.core.thresholds import AdaptiveThresholdManager


def test_cold_start_uses_tau_floor() -> None:
    cfg = ThresholdsConfig(N=10, N_0=5, k=2.0, tau_floor=0.4, lambda_ratio=0.5)
    mgr = AdaptiveThresholdManager(cfg)

    assert mgr.count == 0
    assert mgr.get_thresholds() == (0.2, 0.4)

    for s in [0.05, 0.05, 0.05, 0.05]:
        mgr.update(s)
    assert mgr.count == 4
    # Still below N_0=5 -> cold start
    assert mgr.get_thresholds() == (0.2, 0.4)


def test_adaptive_thresholds_after_warmup_and_eviction() -> None:
    cfg = ThresholdsConfig(N=4, N_0=2, k=2.0, tau_floor=0.4, lambda_ratio=0.5)
    mgr = AdaptiveThresholdManager(cfg)

    # Low-variance benign scores -> mu + k*sigma < tau_floor -> clamped at tau_floor
    mgr.update(0.05)
    mgr.update(0.05)
    tau_low, tau_high = mgr.get_thresholds()
    assert tau_high == pytest.approx(0.4)
    assert tau_low == pytest.approx(0.2)

    # Higher benign scores pushing mu + k*sigma above tau_floor
    samples = [0.2, 0.3, 0.4, 0.5]
    for s in samples:
        mgr.update(s)

    # Window capacity N=4 should now hold exactly [0.2, 0.3, 0.4, 0.5]
    assert mgr.count == 4
    expected_mu = sum(samples) / 4.0
    expected_sigma = math.sqrt(sum((x - expected_mu) ** 2 for x in samples) / 4.0)
    expected_high = max(expected_mu + 2.0 * expected_sigma, 0.4)
    expected_low = 0.5 * expected_high

    tau_low, tau_high = mgr.get_thresholds()
    assert mgr.mean == pytest.approx(expected_mu)
    assert mgr.std == pytest.approx(expected_sigma)
    assert tau_high == pytest.approx(expected_high)
    assert tau_low == pytest.approx(expected_low)
