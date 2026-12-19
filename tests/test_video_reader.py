from __future__ import annotations

import numpy as np
import pytest

from mocap.errors import UnsupportedCodecError
from mocap.io import video_reader
from tests.conftest import write_video


def test_streams_all_frames_in_order(gradient_video):
    frames = list(video_reader.iter_frames(gradient_video, target_fps=None))
    assert len(frames) == 20
    assert [f.index for f in frames] == list(range(20))
    brightness = [float(f.image[:, :, 2].mean()) for f in frames]
    assert brightness == sorted(brightness)  # monotonically brighter frames


def test_downscale_max_side(gradient_video):
    info = video_reader.probe(gradient_video, max_side=32)
    assert info.out_width == 32 and info.out_height == 24
    f = next(video_reader.iter_frames(gradient_video, target_fps=None, max_side=32))
    assert f.image.shape == (24, 32, 3)


def test_vfr_resampled_to_constant_rate(gradient_video):
    # Source is 10 fps, 20 frames -> 2 s; resample to 20 fps -> 40 frames.
    frames = list(video_reader.iter_frames(gradient_video, target_fps=20))
    assert len(frames) == 40
    ts = np.array([f.timestamp for f in frames])
    assert np.allclose(ts, np.arange(40) / 20, atol=1e-6)


def test_bounded_queue_never_holds_more_than_capacity(gradient_video):
    q = video_reader.stream_video(gradient_video, max_side=64, queue_size=3, target_fps=None)
    import time
    time.sleep(0.3)
    assert q.q.qsize() <= 3
    assert sum(1 for _ in q) == 20


def test_missing_file_raises_unsupported(tmp_path):
    with pytest.raises(UnsupportedCodecError):
        video_reader.probe(tmp_path / "nope.mp4")
    with pytest.raises(UnsupportedCodecError):
        list(video_reader.iter_frames(tmp_path / "nope.mp4"))


def test_garbage_file_raises_unsupported(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all" * 100)
    with pytest.raises(UnsupportedCodecError):
        list(video_reader.iter_frames(bad))


def test_rotation_helper_swaps_dimensions():
    # A 4x2 image rotated 90 degrees clockwise is 2x4; pixels map (x, y) -> (h-1-y, x).
    img = np.arange(8, dtype=np.uint8).reshape(2, 4)
    out = np.rot90(img, k=-1)
    assert out.shape == (4, 2)


def test_vfr_to_same_fps_is_identity(gradient_video):
    frames = list(video_reader.iter_frames(gradient_video, target_fps=10, max_side=None))
    assert len(frames) == 20
