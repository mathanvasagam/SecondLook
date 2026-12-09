"""Single time base for the whole system: integer milliseconds from the monotonic clock."""
from __future__ import annotations

import time


def now_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class StrictlyIncreasing:
    """Make timestamps strictly increasing: a repeated or earlier value is bumped to last + 1."""

    def __init__(self) -> None:
        self._last: int | None = None

    def __call__(self, t_ms: int) -> int:
        t_ms = int(t_ms)
        if self._last is not None and t_ms <= self._last:
            t_ms = self._last + 1
        self._last = t_ms
        return t_ms
