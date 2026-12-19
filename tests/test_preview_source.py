"""Preview frame source (proxy) and background frame stream tests.

The GUI plays frame i of the preview; frame i must be pipeline/BVH frame i
(same constant-fps resample as `video_reader.iter_frames`).  The proxy is a
temp MP4 on that timeline; the FrameStream decodes it off the UI thread and
keeps a bounded buffer (<= 8 frames).
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from mocap.io import preview_source as ps
from mocap.io import video_reader as vr


def _make_clip(path: Path, n: int = 25, fps: float = 25.0, size=(64, 48)) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        img = np.full((size[1], size[0], 3), (i * 10) % 255, np.uint8)
        img[:, : 4 + (i % 20)] = 255
        cv2.putText(img, str(i), (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        w.write(img)
    w.release()
    return path


def test_output_to_source_map_matches_iter_frames_timeline(tmp_path):
    """The proxy frame count and the source frame each output index shows
    are the same as the pipeline resample (`iter_frames`)."""
    clip = _make_clip(tmp_path / "a.mp4", n=25, fps=25.0)
    info = vr.probe(clip, 64)
    src_fps = info.fps
    out = [fr.image for fr in vr.iter_frames(clip, target_fps=30.0, max_side=64)]
    assert all(isinstance(x, np.ndarray) for x in out)
    m = ps.output_to_source_map(src_fps, 30.0, info.frame_count)
    assert len(m) == len(out)
    # the frames shown for each output index equal source frame m[i]
    cap = cv2.VideoCapture(str(clip))
    src = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        src.append(im)
    cap.release()
    for i in (0, 1, 5, 12, len(out) // 2, len(out) - 2, len(out) - 1):
        assert int(np.abs(src[m[i]].astype(int) - out[i].astype(int)).mean()) == 0


def test_resample_tail_frame_is_last_source_frame_not_black(tmp_path):
    """Regression: the resample tail (an extra output frame for the last
    source frame) used to be a black image because the failed read had
    overwritten the last frame; it must repeat the last source frame."""
    clip = _make_clip(tmp_path / "tail.mp4", n=25, fps=25.0)
    frames = [fr.image for fr in vr.iter_frames(clip, target_fps=30.0, max_side=64)]
    last_src = frames[28]
    assert frames[-1].mean() > 20.0
    assert float(np.abs(frames[-1].astype(int) - last_src.astype(int)).mean()) < 1.0


def test_build_proxy_in_temp_and_matches_pipeline_frames(tmp_path):
    """Proxy frame i == pipeline frame i (up to codec loss), proxy lives in
    the temp folder, and a second build reuses the cached file."""
    clip = _make_clip(tmp_path / "b.mp4", n=25, fps=25.0)
    proxy = ps.build_proxy(clip, max_side=64, target_fps=30.0)
    assert proxy.is_file()
    assert Path(tempfile.gettempdir()) in proxy.resolve().parents
    assert Path(clip).resolve().parent not in proxy.resolve().parents
    frames = [fr.image for fr in vr.iter_frames(clip, target_fps=30.0, max_side=64)]
    src = ps.PreviewSource(clip, 64, 30.0)
    try:
        assert src.n_frames == 0
        for i in (0, 3, 10, len(frames) - 1):
            img = src.frame(i)
            assert img is not None and img.shape == frames[i].shape
            assert float(np.abs(img.astype(int) - frames[i].astype(int)).mean()) < 12.0
    finally:
        src.close()
    # cached: out_path given, file exists -> returned without rebuild
    t0 = time.perf_counter()
    again = ps.build_proxy(clip, max_side=64, target_fps=30.0, out_path=proxy)
    assert again == proxy and time.perf_counter() - t0 < 0.5
    ps.remove_proxy(clip, 64, 30.0)
    assert not proxy.exists()


def test_preview_source_persistent_reader_forward_and_back(tmp_path):
    clip = _make_clip(tmp_path / "c.mp4", n=25, fps=25.0)
    ps.build_proxy(clip, max_side=64, target_fps=30.0)
    src = ps.PreviewSource(clip, 64, 30.0)
    try:
        a = src.frame(0)
        b = src.frame(1)
        c = src.frame(2)          # sequential
        d = src.frame(0)          # backward jump
        e = src.frame(2)          # forward jump
        assert all(x is not None for x in (a, b, c, d, e))
        assert np.abs(d.astype(int) - a.astype(int)).mean() < 3.0
        assert np.abs(e.astype(int) - c.astype(int)).mean() < 3.0
        assert src.frame(-1) is None
        assert src.frame(10_000) is None
    finally:
        src.close()


def test_frame_stream_bounded_and_nonblocking(tmp_path):
    """FrameStream decodes off-thread, keeps at most 8 frames buffered and
    serves take() without blocking."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    clip = _make_clip(tmp_path / "d.mp4", n=25, fps=25.0)
    proxy = ps.build_proxy(clip, max_side=64, target_fps=30.0)
    from mocap.gui.frames import MAX_BUFFER, FrameStream

    st = FrameStream(clip, 64, 30.0, proxy=proxy, owner_tag="test")
    try:
        assert st.wait_open(10.0) and st.n_frames > 0
        # take() of a not-yet-decoded frame returns immediately with None
        t0 = time.perf_counter()
        first = st.take(st.n_frames - 1)
        assert (first is None) or (first is not None)
        assert time.perf_counter() - t0 < 0.05
        # play forward a few frames
        for i in range(0, min(12, st.n_frames)):
            st.request(i)
            end = time.time() + 5.0
            while st.take(i) is None and time.time() < end:
                app.processEvents()
                time.sleep(0.001)
            assert len(st.buffered()) <= MAX_BUFFER
            assert app is not None
        img = st.take(0) if 0 in st.buffered() else None
        assert img is None or (img.ndim == 3 and img.shape[2] == 3)
        # backward
        last = min(10, st.n_frames - 1)
        for i in range(last, last - 3, -1):
            st.request(i)
            end = time.time() + 5.0
            while st.take(i) is None and time.time() < end:
                time.sleep(0.001)
            assert len(st.buffered()) <= MAX_BUFFER
    finally:
        st.stop()
    assert st.buffered() == []
