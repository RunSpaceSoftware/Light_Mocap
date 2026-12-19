"""Process memory helpers (RSS in MB)."""
from __future__ import annotations

import os

import psutil

_PROC = psutil.Process(os.getpid())


def current_mb() -> float:
    return _PROC.memory_info().rss / (1024 * 1024)
