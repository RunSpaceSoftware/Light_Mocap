"""Stop cleanly before the process exceeds a RAM budget."""
from __future__ import annotations

from ..errors import MemoryLimitError
from . import memory


class MemoryGuard:
    def __init__(self, limit_mb: float, check_every: int = 10):
        self.limit_mb = float(limit_mb)
        self.check_every = max(1, check_every)
        self.peak_mb = memory.current_mb()
        self._n = 0

    def check(self) -> None:
        """Raise MemoryLimitError when RSS is over budget. Cheap: call it often."""
        mb = memory.current_mb()
        self.peak_mb = max(self.peak_mb, mb)
        if mb > self.limit_mb:
            raise MemoryLimitError(
                f"Memory limit reached ({mb:.0f} MB > {self.limit_mb:.0f} MB). "
                "Close other apps, lower video.max_side, or use fewer threads, then retry."
            )

    def tick(self) -> None:
        """Like check(), but only measures every check_every calls."""
        self._n += 1
        if self._n % self.check_every == 0:
            self.check()
