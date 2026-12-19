"""Preview frame source for the GUI: a timeline-aligned proxy of the clip.

Why a proxy: the pipeline timeline is a constant-rate resample of the source
(`video_reader.iter_frames`, e.g. a 25 fps clip at `video.constant_fps = 30`).
Random access on the source needs a seek + decode of a 1080x1920 H.264 frame
(30-100 ms on the target machine, and the resample generator path was 200-900
ms per random read), while a decoded sequential read of the source is ~3 ms.
The proxy is built ONCE per clip/run by decoding the source sequentially with
the same resample algorithm as the pipeline and writing the downscaled frames
to a temp MP4 on the SAME timeline (one proxy frame = one pipeline/BVH frame):
456 frames of dance_street build in ~2.7 s (mp4v, 8 MB) and then read at
~0.9 ms/frame sequentially, ~5 ms random seek.

The proxy lives in the system temp folder (never in samples/real), is keyed
by (source path, size, mtime, max_side, target fps) and is removed on exit
(`cleanup`) and when the GUI does not need it any more.  It is a lossy MP4
(mp4v) copy of the downscaled frames, used only for display; the BVH, the
keypoints and all numbers come from the real pipeline.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from . import video_reader as vr

PROXY_DIR_NAME = "proxy"


def proxy_root() -> Path:
    """Folder for proxy files (system temp, out of samples/real)."""
    d = Path(tempfile.gettempdir()) / "LightMocap" / PROXY_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def proxy_key(video: str | Path, max_side: int | None, target_fps: float | None) -> str:
    """Stable key from the clip identity (path, size, mtime), max_side, fps."""
    p = Path(video)
    try:
        st = p.stat()
        sig = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|{max_side}|{target_fps}"
    except OSError:
        sig = f"{video}|{max_side}|{target_fps}"
    h = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
    return f"proxy_{p.stem}_{h}"


def output_to_source_map(src_fps: float, out_fps: float, n_src: int) -> list[int]:
    """Output-timeline index -> source frame index, with the same rules as
    `video_reader._frames` (duplicate/drop against timestamps, cover the tail
    with the last frame)."""
    out: list[int] = []
    next_t = 0.0
    out_idx = 0
    for raw_idx in range(max(int(n_src), 0)):
        ts = raw_idx / src_fps if src_fps > 0 else raw_idx / out_fps
        if ts + 1e-9 < next_t:
            continue
        while next_t <= ts + 1e-9:
            out.append(raw_idx)
            out_idx += 1
            next_t = out_idx / out_fps
    if n_src > 0:
        last_ts = (n_src - 1) / src_fps if src_fps > 0 else (n_src - 1) / out_fps
        target_end = int(round((last_ts + 1.0 / (src_fps or out_fps)) * out_fps))
        while out_idx < target_end:
            out.append(n_src - 1)
            out_idx += 1
    return out


def _resample_needed(src_fps: float | None, target_fps: float | None) -> bool:
    return target_fps is not None and (src_fps is None or abs(src_fps - target_fps) > 0.01)


def build_proxy(video: str | Path, max_side: int | None = 960,
                target_fps: float | None = 30.0, out_path: str | Path | None = None) -> Path:
    """Build (or return cached) the display proxy for `video`.

    Decodes the source sequentially through `video_reader.iter_frames` (which
    already applies rotation, downscale and the target-fps resample), so
    proxy frame i is pipeline frame i, and writes an MPEG-4 part 2 MP4 at the
    output timeline fps.  Sequential: <= one source frame in memory."""
    info = vr.probe(video, max_side)
    src_fps = info.fps if info.fps > 0 else None
    resample = _resample_needed(src_fps, target_fps)
    out_fps = float(target_fps) if resample else float(src_fps or 30.0)
    out = Path(out_path) if out_path is not None else proxy_root() / (proxy_key(video, max_side, target_fps) + ".mp4")
    if out.is_file() and out.stat().st_size > 0:
        return out
    tmp = out.with_suffix(".part.mp4")
    w, h = info.out_width, info.out_height
    # the display proxy is mp4v: opaque frames with fast seeks (~5 ms vs
    # ~15-50 ms for H.264) and no lossy inter-frame blur during scrubbing
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
    if not writer.isOpened():
        raise OSError(f"cannot open proxy writer {tmp}")
    n = 0
    try:
        for fr in vr.iter_frames(video, target_fps=target_fps, max_side=max_side):
            writer.write(fr.image)
            n += 1
    finally:
        writer.release()
    if n == 0:
        tmp.unlink(missing_ok=True)
        raise OSError(f"no frames decoded from {video}")
    os.replace(tmp, out)
    return out


class PreviewSource:
    """Persistent reader for one player: opens the proxy (building it on
    first use) and reads frames by output-timeline index.  Sequential reads
    are fast; a jump seeks.  Never holds more than the current frame.

    `frame(i)` returns the BGR uint8 frame for pipeline/BVH frame `i` or None.
    """

    def __init__(self, video: str | Path, max_side: int | None = 960,
                 target_fps: float | None = 30.0, proxy: str | Path | None = None,
                 prefer_cache: bool = True):
        self.video = str(video)
        self.max_side = max_side
        self.target_fps = target_fps
        self._proxy = Path(proxy) if proxy is not None else None
        self._cache = bool(prefer_cache)
        self._cap: cv2.VideoCapture | None = None
        self._n = 0
        self._next = -1       # the index the capture will return next
        self.fps = 30.0
        self.n_frames = 0
        self.build_s = 0.0

    def _ensure(self) -> None:
        if self._cap is not None:
            return
        if self._proxy is None:
            key = proxy_key(self.video, self.max_side, self.target_fps) + ".mp4"
            cand = proxy_root() / key
            if cand.is_file() and self._cache:
                self._proxy = cand
            else:
                t0 = time.perf_counter()
                self._proxy = build_proxy(self.video, self.max_side, self.target_fps, cand)
                self.build_s = time.perf_counter() - t0
        cap = cv2.VideoCapture(str(self._proxy), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(str(self._proxy))
        if not cap.isOpened():
            raise OSError(f"cannot open preview proxy {self._proxy}")
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.fps = float(fps)
        self._n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.n_frames = self._n
        self._next = -1

    def frame(self, index: int) -> np.ndarray | None:
        self._ensure()
        cap = self._cap
        assert cap is not None
        if index < 0:
            return None
        if self._n and index >= self._n:
            return None
        if index != self._next:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, img = cap.read()
        if not ok or img is None:
            self._next = -1
            return None
        self._next = index + 1
        return img

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._next = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def cleanup(older_than_s: float = 24 * 3600.0) -> int:
    """Remove stale proxy files from the temp folder (older than a day).
    Returns the number removed.  Proxies for the current run stay."""
    d = tempfile.gettempdir()
    root = Path(d) / "LightMocap" / PROXY_DIR_NAME
    if not root.is_dir():
        return 0
    now = time.time()
    n = 0
    for p in root.glob("*.mp4"):
        try:
            if now - p.stat().st_mtime > older_than_s:
                p.unlink(missing_ok=True)
                n += 1
        except OSError:
            pass
    return n


def remove_proxy(video: str | Path, max_side: int | None, target_fps: float | None) -> None:
    """Remove the proxy of one clip (e.g. when the GUI closes)."""
    p = proxy_root() / (proxy_key(video, max_side, target_fps) + ".mp4")
    try:
        p.unlink(missing_ok=True)
    except OSError:
        pass
