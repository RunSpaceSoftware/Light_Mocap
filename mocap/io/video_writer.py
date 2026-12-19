"""Video writing helpers shared by previews, compare clips and proxies.

MP4 output wants H.264 (yuv420p, even dimensions, faststart) for wide
playback compatibility.  The OpenCV wheels here cannot encode H.264 (the
`avc1`/`H264` fourcc silently falls back to OpenH264, which is not bundled),
so H.264 is written through the ffmpeg binary on PATH (the same tool
matplotlib's FFMpegWriter already needs for `mocap preview`).  When ffmpeg is
missing the writer falls back to OpenCV's `mp4v` (MPEG-4 Part 2, plays in
VLC/Windows Media Player but not everywhere).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def ffmpeg_path() -> str | None:
    """ffmpeg binary: $LIGHT_MOCAP_FFMPEG, then PATH, then C:\\ffmpeg\\bin."""
    import os

    cand = os.environ.get("LIGHT_MOCAP_FFMPEG")
    if cand and Path(cand).is_file():
        return cand
    p = shutil.which("ffmpeg")
    if p:
        return p
    for c in (r"C:\ffmpeg\bin\ffmpeg.exe", "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(c).is_file():
            return c
    return None


def even_dims(w: int, h: int) -> tuple[int, int]:
    """H.264 4:2:0 needs even width and height."""
    return int(w) - (int(w) % 2), int(h) - (int(h) % 2)


class Mp4Writer:
    """Write BGR frames to an MP4: H.264/yuv420p through ffmpeg when
    available, else OpenCV `mp4v`.  Usage: `w = Mp4Writer(path, fps, (w, h));
    w.write(frame); w.release()`; or as a context manager.

    `crf` (default 23) controls H.264 quality; `bitrate_kbps` is used only
    for the mp4v fallback (OpenCV has no quality knob there)."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int],
                 crf: int = 23, preset: str = "veryfast", bitrate_kbps: int = 4000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = even_dims(size[0], size[1])
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.crf = int(crf)
        self.preset = preset
        self._proc: subprocess.Popen | None = None
        self._cv: cv2.VideoWriter | None = None
        self.codec = "h264"
        ff = ffmpeg_path()
        if ff is not None:
            cmd = [
                ff, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}", "-r", f"{self.fps:.6g}",
                "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(self.crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(self.path),
            ]
            try:
                self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except OSError:
                self._proc = None
        if self._proc is None:
            self.codec = "mp4v"
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                       self.fps, (self.w, self.h))
            if not self._cv.isOpened():
                raise OSError(f"cannot open video writer for {self.path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        img = frame_bgr
        if img.shape[1] != self.w or img.shape[0] != self.h:
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if not img.flags["C_CONTIGUOUS"]:
            img = np.ascontiguousarray(img)
        if self._proc is not None:
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.write(img.tobytes())
            except (BrokenPipeError, OSError):
                pass
        else:
            assert self._cv is not None
            self._cv.write(img)

    def release(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            rc = self._proc.wait(timeout=60)
            if rc != 0:
                err = b""
                try:
                    err = self._proc.stderr.read() if self._proc.stderr else b""
                except OSError:
                    pass
                print(f"[video_writer] ffmpeg exited {rc}: {err.decode(errors='replace')[:300]}",
                      file=sys.stderr)
            self._proc = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def probe_video_info(path: str | Path) -> dict | None:
    """First video stream info via ffprobe: {"codec", "width", "height",
    "pix_fmt"} or None if ffprobe is missing.  Used by tests/docs to confirm
    H.264 yuv420p output."""
    ff = ffmpeg_path()
    if ff is None:
        return None
    fp = Path(ff).with_name("ffprobe.exe" if ff.lower().endswith(".exe") else "ffprobe")
    if not fp.is_file():
        fp = Path(shutil.which("ffprobe") or fp)
    if not fp.is_file():
        return None
    r = subprocess.run([str(fp), "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=codec_name,width,height,pix_fmt",
                        "-of", "default=nw=1", str(path)],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        return None
    out: dict = {}
    for line in r.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    for k in ("width", "height"):
        if k in out:
            try:
                out[k] = int(out[k])
            except ValueError:
                pass
    return out or None
