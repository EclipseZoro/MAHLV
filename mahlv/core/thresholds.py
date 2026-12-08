"""O(1) Adaptive Threshold Manager using circular sliding window and running sums (FR9)."""

from __future__ import annotations

import math
from collections import deque

from mahlv.core.config import ThresholdsConfig


class AdaptiveThresholdManager:
    """Maintains adaptive (tau_low, tau_high) thresholds in O(1) time per update."""

    def __init__(self, config: ThresholdsConfig) -> None:
        self._N = config.N
        self._N_0 = config.N_0
        self._k = config.k
        self._tau_floor = config.tau_floor
        self._lambda_ratio = config.lambda_ratio

        self._window: deque[float] = deque()
        self._sum_1: float = 0.0
        self._sum_2: float = 0.0

    @property
    def count(self) -> int:
        """Number of scores currently in the sliding window."""
        return len(self._window)

    @property
    def mean(self) -> float:
        """Current sample mean of scores in the window (0.0 if empty)."""
        if not self._window:
            return 0.0
        return self._sum_1 / len(self._window)

    @property
    def std(self) -> float:
        """Current sample population standard deviation in O(1) (0.0 if empty)."""
        n = len(self._window)
        if n == 0:
            return 0.0
        mu = self._sum_1 / n
        variance = max(0.0, (self._sum_2 / n) - (mu * mu))
        return math.sqrt(variance)

    def update(self, score: float) -> None:
        """Append a benign ACCEPT score to the circular window in O(1) time."""
        if len(self._window) == self._N:
            oldest = self._window.popleft()
            self._sum_1 -= oldest
            self._sum_2 -= oldest * oldest

        self._window.append(score)
        self._sum_1 += score
        self._sum_2 += score * score

    def get_thresholds(self) -> tuple[float, float]:
        """Return (tau_low, tau_high) in O(1) time."""
        if len(self._window) < self._N_0:
            tau_high = self._tau_floor
        else:
            mu = self.mean
            sigma = self.std
            tau_high = max(mu + self._k * sigma, self._tau_floor)

        tau_low = self._lambda_ratio * tau_high
        return tau_low, tau_high
