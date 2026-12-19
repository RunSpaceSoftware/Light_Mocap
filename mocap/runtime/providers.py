"""ONNX Runtime session options shared by all ONNX backends.

M1 uses MediaPipe (which ships its own ONNX-free runtime); this module is
kept minimal so M2/M3 backends call one place for thread settings.
"""
from __future__ import annotations


def resolve_threads(threads: int) -> int:
    """0 means 'use all cores'."""
    import os

    return threads if threads > 0 else (os.cpu_count() or 1)
