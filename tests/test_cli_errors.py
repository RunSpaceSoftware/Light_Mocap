from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from mocap.config import load_config, resolve
from mocap.errors import NoPersonError
from mocap.io import video_reader
from mocap.pipeline import run_pipeline
from tests.conftest import write_video

MODEL = resolve(load_config(), load_config()["pose2d"]["mediapipe"]["model"])
needs_model = pytest.mark.skipif(not MODEL.is_file(), reason="mediapipe model not downloaded")


def _cfg():
    cfg = load_config()
    cfg["pose2d"]["backend"] = "mediapipe"
    return cfg


@needs_model
def test_no_person_error_on_blank_clip(blank_video):
    with pytest.raises(NoPersonError):
        run_pipeline(blank_video, _cfg())


def test_cli_reports_missing_file_cleanly(tmp_path):
    r = subprocess.run([sys.executable, "-m", "mocap.cli", "run", str(tmp_path / "missing.mp4")],
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "not found" in r.stderr.lower()


@needs_model
def test_cli_reports_no_person_cleanly(blank_video):
    r = subprocess.run([sys.executable, "-m", "mocap.cli", "run", str(blank_video), "-o",
                        str(blank_video.with_suffix(".bvh"))], capture_output=True, text=True)
    assert r.returncode == 1
    assert "No person detected" in r.stderr


def test_portrait_video_keeps_dimensions(tmp_path):
    p = write_video(tmp_path / "a.mp4", [np.zeros((64, 32, 3), np.uint8)], fps=10)
    info = video_reader.probe(p, 960)
    assert (info.out_width, info.out_height) == (32, 64)
    assert info.rotation == 0
