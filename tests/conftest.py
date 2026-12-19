from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def write_video(path: Path, frames, fps: float = 10.0) -> Path:
    """Write a list of BGR frames as mp4 so cv2 can read it back."""
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return path


@pytest.fixture
def blank_video(tmp_path) -> Path:
    """30 frames of a uniform grey 64x48 clip."""
    frames = [np.full((48, 64, 3), 128, np.uint8) for _ in range(30)]
    return write_video(tmp_path / "blank.mp4", frames)


@pytest.fixture
def gradient_video(tmp_path) -> Path:
    """Frames whose average brightness identifies the frame index."""
    frames = []
    for i in range(20):
        f = np.zeros((48, 64, 3), np.uint8)
        f[:, :] = (i * 10, 0, 0)
        frames.append(f)
    return write_video(tmp_path / "ramp.mp4", frames)
