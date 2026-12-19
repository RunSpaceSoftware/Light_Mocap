"""Stage 1: streaming video input.

Never holds more than one decoded frame. Rotation is applied, frames are
downscaled so the long side is <= max_side, and variable-frame-rate clips are
resampled to a constant rate by frame duplication/dropping against timestamps.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..errors import UnsupportedCodecError
from ..runtime.queue import BoundedQueue, drain

# OpenCV reports the display-matrix rotation as the counter-clockwise angle
# needed to display the frame (ffmpeg `-display_rotation 90` -> 270), the
# opposite sign of cv2.ROTATE_*. So metadata 90 = ROTATE_90_COUNTERCLOCKWISE.
_ROTATE = {
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}
_ORIENTATION_AUTO = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", 48)


@dataclass
class Frame:
    index: int           # output frame index (constant-rate timeline)
    image: np.ndarray    # BGR, downscaled
    timestamp: float     # seconds
    full_image: np.ndarray | None = None   # BGR full-resolution frame (only when requested)


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    rotation: int        # degrees applied (0/90/180/270)
    out_width: int
    out_height: int
    resampled: bool


def _open(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise UnsupportedCodecError(
            f"Could not open '{path}'. The file may be missing or use an unsupported codec."
        )
    return cap


def _read_info(cap: cv2.VideoCapture, path: str, max_side: int | None) -> tuple[VideoInfo, float | None]:
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # OpenCV auto-applies rotation while decoding, but CAP_PROP_FRAME_WIDTH
    # already reports the unrotated size, so manual rotation after read() would
    # double-apply. Read CAP_PROP_ORIENTATION_META once, disable the auto
    # rotation so the transform is deterministic, and apply it ourselves.
    try:
        rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
        if rot not in _ROTATE:
            rot = 0
        if rot and not cap.set(_ORIENTATION_AUTO, 0):
            rot = 0  # backend keeps applying rotation on its own
    except (AttributeError, cv2.error):
        rot = 0
    if rot in (90, 270):
        w, h = h, w
    if w <= 0 or h <= 0:
        raise UnsupportedCodecError(
            f"'{path}' has no readable video stream (unsupported codec or corrupt file)."
        )
    scale = min(1.0, max_side / max(w, h)) if max_side else 1.0
    out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
    duration = n / fps if fps > 0 and n > 0 else 0.0
    info = VideoInfo(str(path), w, h, fps, n, duration, rot, out_w, out_h, False)
    return info, (fps if fps > 0 else None)


def probe(path: str | Path, max_side: int | None = 960) -> VideoInfo:
    cap = _open(str(path))
    try:
        info, _ = _read_info(cap, str(path), max_side)
        return info
    finally:
        cap.release()


def _frames(path: str, fps: float | None, target_fps: float | None, max_side: int | None,
            keep_full: bool = False) -> Iterator[Frame]:
    cap = _open(path)
    try:
        info, src_fps = _read_info(cap, path, max_side)
        # Assume VFR when the reported FPS is missing; use the target rate.
        resample = target_fps is not None and (src_fps is None or abs(src_fps - target_fps) > 0.01)
        out_fps = target_fps if resample else (src_fps or 30.0)
        next_t = 0.0
        out_idx = 0
        raw_idx = 0
        img = None
        last_img = None
        last_full = None
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                break
            ts = raw_idx / src_fps if src_fps else raw_idx / out_fps
            raw_idx += 1
            rot = info.rotation
            if rot:
                img = cv2.rotate(img, _ROTATE[rot])
            full = img if keep_full else None
            if (img.shape[1], img.shape[0]) != (info.out_width, info.out_height):
                interp = cv2.INTER_AREA if img.shape[1] > info.out_width else cv2.INTER_LINEAR
                img = cv2.resize(img, (info.out_width, info.out_height), interpolation=interp)
            last_img = img
            last_full = full
            if resample:
                if ts + 1e-9 < next_t:
                    continue
                # Duplicate (or drop) to land on the constant-rate timeline.
                while next_t <= ts + 1e-9:
                    yield Frame(out_idx, img.copy(), next_t, full_image=full)
                    out_idx += 1
                    next_t = out_idx / out_fps
            else:
                yield Frame(out_idx, img, ts, full_image=full)
                out_idx += 1
        if raw_idx == 0:
            raise UnsupportedCodecError(
                f"No frames could be decoded from '{path}' (unsupported codec)."
            )
        if resample and raw_idx > 0:
            # Cover the clip's tail with the last frame so the timeline length
            # matches duration * target_fps (an exact 10 fps -> 20 fps clip
            # would otherwise lose its final duplicate at t = 1.0).
            # Note: `img` is None here (the failing read overwrote it), so use
            # the last successfully decoded frame kept in `last_img`.
            last_ts = (raw_idx - 1) / src_fps if src_fps else (raw_idx - 1) / out_fps
            target_end = int(round((last_ts + 1.0 / (src_fps or out_fps)) * out_fps))
            while out_idx < target_end:
                tail = last_img if last_img is not None else np.zeros(
                    (info.out_height, info.out_width, 3), np.uint8)
                yield Frame(out_idx, tail.copy(), next_t,
                            full_image=last_full if keep_full else None)
                out_idx += 1
                next_t = out_idx / out_fps
    finally:
        cap.release()


def iter_frames(path: str | Path, *, target_fps: float | None = 30.0,
                max_side: int | None = 960) -> Iterator[Frame]:
    """Read all frames sequentially (lazy generator)."""
    yield from _frames(str(path), None, target_fps, max_side)


def stream_video(path: str | Path, *, max_side: int = 960, queue_size: int = 8,
                 target_fps: float | None = 30.0, keep_full: bool = False) -> BoundedQueue:
    """Decode in a background thread into a bounded queue (max queue_size frames in flight).
    `keep_full` keeps the full-resolution frame on each Frame (for hand/face crops)."""
    return drain(_frames(str(path), None, target_fps, max_side, keep_full=keep_full), queue_size)


class FrameReader:
    """Random-access frame reader for the GUI / preview (one frame at a time,
    same rotation and downscale as the pipeline).  Keeps a video capture open
    and never buffers more than one frame.

    `get(index)` returns the BGR frame at output-timeline index `index`
    (None past the end).  When the clip is resampled to a different constant
    rate, reads fall back to sequential decoding (slow seek path)."""

    def __init__(self, path: str | Path, max_side: int | None = 960,
                 target_fps: float | None = 30.0):
        self.path = str(path)
        self.max_side = max_side
        self.target_fps = target_fps
        self._cap: cv2.VideoCapture | None = None
        self._info: VideoInfo | None = None
        self._resample = False
        self._out_fps = 30.0
        self._gen = None
        self._gen_idx = -1
        self._gen_frame: np.ndarray | None = None
        self._seq_pos = -1
        self._seq_img: np.ndarray | None = None

    def _ensure_open(self) -> None:
        if self._cap is not None:
            return
        cap = _open(self.path)
        info, src_fps = _read_info(cap, self.path, self.max_side)
        self._info = info
        self._resample = (self.target_fps is not None
                          and (src_fps is None or abs(src_fps - self.target_fps) > 0.01))
        self._out_fps = self.target_fps if self._resample else (src_fps or 30.0)
        if self._resample:
            cap.release()
            self._cap = None
            self._gen = _frames(self.path, None, self.target_fps, self.max_side)
            self._gen_idx = -1
            self._gen_frame = None
        else:
            self._cap = cap

    @property
    def info(self) -> VideoInfo:
        self._ensure_open()
        assert self._info is not None
        return self._info

    def get(self, index: int) -> np.ndarray | None:
        self._ensure_open()
        if index < 0:
            return None
        if self._resample:
            assert self._gen is not None
            if index < self._gen_idx:
                self._gen.close()
                self._gen = _frames(self.path, None, self.target_fps, self.max_side)
                self._gen_idx = -1
            while self._gen_idx < index:
                try:
                    fr = next(self._gen)
                except StopIteration:
                    return None
                self._gen_idx = fr.index
                self._gen_frame = fr.image
            return self._gen_frame
        cap = self._cap
        assert cap is not None
        if cap.get(cv2.CAP_PROP_POS_FRAMES) != index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, img = cap.read()
        if not ok or img is None:
            return None
        info = self._info
        assert info is not None
        if info.rotation:
            img = cv2.rotate(img, _ROTATE[info.rotation])
        if (img.shape[1], img.shape[0]) != (info.out_width, info.out_height):
            interp = cv2.INTER_AREA if img.shape[1] > info.out_width else cv2.INTER_LINEAR
            img = cv2.resize(img, (info.out_width, info.out_height), interpolation=interp)
        self._seq_pos = index
        self._seq_img = img
        return img

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
