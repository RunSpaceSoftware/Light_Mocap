"""Preview video codec checks: H.264 yuv420p with even dimensions for the
MP4 outputs (mocap preview, compare --preview).  The compare clip writer
(Mp4Writer) uses ffmpeg/libx264 when available and falls back to OpenCV mp4v.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mocap.io.video_writer import Mp4Writer, even_dims, ffmpeg_path, probe_video_info


def test_even_dims():
    assert even_dims(1182, 390) == (1182, 390)
    assert even_dims(1183, 391) == (1182, 390)
    assert even_dims(1, 1) == (0, 0)


@pytest.mark.skipif(ffmpeg_path() is None, reason="ffmpeg not installed")
def test_mp4_writer_h264_yuv420p_even_dims(tmp_path):
    out = tmp_path / "clip.mp4"
    w, h = 201, 101             # odd -> rounded down to even
    with Mp4Writer(out, 30.0, (w, h), crf=28) as wr:
        assert wr.codec == "h264"
        for i in range(6):
            img = np.full((h, w, 3), 40 + 20 * i, np.uint8)
            img[:20, :] = 200
            wr.write(img)
    assert out.is_file() and out.stat().st_size > 500
    info = probe_video_info(out)
    if info is None:
        pytest.skip("ffprobe not available")
    assert info["codec_name"] == "h264"
    assert info["pix_fmt"] == "yuv420p"
    assert (info["width"], info["height"]) == (200, 100)
    import cv2

    cap = cv2.VideoCapture(str(out))
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1
        assert fr.shape[:2] == (100, 200)
    cap.release()
    assert n == 6


def test_mp4_writer_falls_back_without_ffmpeg(tmp_path, monkeypatch):
    from mocap.io import video_writer as vw

    monkeypatch.setattr(vw, "ffmpeg_path", lambda: None)
    out = tmp_path / "fallback.mp4"
    with Mp4Writer(out, 30.0, (160, 120)) as wr:
        assert wr.codec == "mp4v"
        for _ in range(4):
            wr.write(np.zeros((120, 160, 3), np.uint8))
    assert out.is_file() and out.stat().st_size > 100


@pytest.mark.skipif(ffmpeg_path() is None, reason="ffmpeg not installed")
def test_render_preview_writes_h264_yuv420p(tmp_path):
    """`mocap preview` (matplotlib FFMpegWriter) must produce H.264 yuv420p
    (the matplotlib default yuv444p does not play in common players)."""
    pytest.importorskip("matplotlib")
    import cv2

    from mocap.preview import render_preview

    frames = [np.full((120, 160, 3), 60 + 30 * i, np.uint8) for i in range(4)]
    pos = np.zeros((4, 3, 3), float)
    pos[:, 1, :] = [[0, 0, 0], [0, 1.0, 0], [0.2, 0.5, 0], [-0.2, 0.5, 0]]
    out = tmp_path / "prev.mp4"
    render_preview(frames, pos, ["pelvis", "spine", "l_hip"], [-1, 0, 0], out, fps=30.0)
    info = probe_video_info(out)
    if info is None:
        pytest.skip("ffprobe not available")
    assert info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p"
    assert info["width"] % 2 == 0 and info["height"] % 2 == 0
    cap = cv2.VideoCapture(str(out))
    ok, _ = cap.read()
    cap.release()
    assert ok
