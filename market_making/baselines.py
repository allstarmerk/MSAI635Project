"""Baseline quoting strategies (Section 3 of the interim report)."""
from __future__ import annotations

from numbers import Integral


class FixedSpreadBaseline:
    """Always quotes the same bid/ask distance, regardless of inventory or time."""

    def __init__(self, distance: int = 2):
        self.distance = distance

    def act(self, q: int, q_max: int, t: int, T: int) -> tuple[int, int]:
        return self.distance, self.distance


class InventoryThresholdBaseline:
    """Tilt quotes toward reducing inventory once its magnitude reaches the threshold."""

    def __init__(self, threshold: int):
        if isinstance(threshold, bool) or not isinstance(threshold, Integral) or not 1 <= threshold <= 20:
            raise ValueError("threshold must be an integer from 1 to 20")
        self.threshold = int(threshold)

    def act(self, q: int, q_max: int, t: int, T: int) -> tuple[int, int]:
        if q >= self.threshold:
            return 3, 1
        if q <= -self.threshold:
            return 1, 3
        return 2, 2
