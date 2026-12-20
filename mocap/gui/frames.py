"""Background frame delivery for the GUI players.

Decode/prepare runs on a worker thread; the UI thread only consumes ready
frames.  Bounded buffers (max 8 frames per stream) — never the whole video in
RAM.  Each `FrameStream` owns one `PreviewSource` (one persistent capture on
the timeline-aligned proxy, or on the video itself when the caller passes a
reader) and keeps a tiny window around the wanted frame so playback is a
sequential read and scrubbing has the next frames ready.

UI API:  `request(i)` tells the worker the wanted frame (cheap, no blocking);
`take(i)` returns the frame if it is ready (None otherwise); the `ready(i)`
signal fires from the worker thread whenever a frame lands (connect it with
Qt.QueuedConnection or just poll on a 5 ms timer).
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..io.preview_source import PreviewSource

MAX_BUFFER = 8          # frames held in memory per stream (hard cap)


class FrameStream(QObject):
    ready = Signal(int)          # a frame for this index is buffered (worker thread)

    def __init__(self, video: str | Path, max_side: int | None = 960,
                 target_fps: float | None = 30.0, proxy: str | Path | None = None,
                 owner_tag: str = "", parent=None):
        super().__init__(parent)
        self.owner_tag = owner_tag
        self._args = (str(video), max_side, target_fps, proxy)
        self._src: PreviewSource | None = None
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._buf: OrderedDict[int, np.ndarray] = OrderedDict()
        self._want = -1
        self._prev = -1
        self._stop = False
        self._thread: threading.Thread | None = None
        self._n = 0
        self._err: str | None = None
        self._started = False
        self._open_done = threading.Event()
        self._gen = 0

    # ---- worker ------------------------------------------------------------
    def _start(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(target=self._run, name=f"frames-{self.owner_tag}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._src = PreviewSource(*self._args)
            self._src._ensure()
            with self._cv:
                self._n = self._src.n_frames
                self._cv.notify_all()
        except Exception as exc:  # noqa: BLE001
            with self._cv:
                self._err = str(exc)
                self._cv.notify_all()
            self._open_done.set()
            return
        self._open_done.set()
        while True:
            with self._cv:
                while not self._stop and self._want < 0:
                    self._cv.wait(0.1)
                if self._stop:
                    break
                want = self._want
                n = self._n
                if want < 0 or n <= 0:
                    continue
                if want >= n:
                    self._want = -1
                    continue
                if want in self._buf:
                    # already served; wait for the next request
                    self._want = -1
                    continue
                idx = want
                # read-ahead direction: follow the most recent request motion
                fwd = want >= self._prev
                self._prev = want
            img = None
            try:
                with self._cv:
                    # drop far-away frames so memory stays bounded
                    for k in [k for k in self._buf if abs(k - idx) > MAX_BUFFER]:
                        del self._buf[k]
                img = self._src.frame(idx)
            except Exception as exc:  # noqa: BLE001
                with self._cv:
                    self._err = str(exc)
                break
            if img is None:
                with self._cv:
                    self._want = -1
                continue
            with self._cv:
                self._buf[idx] = img
                while len(self._buf) > MAX_BUFFER:
                    self._buf.popitem(last=False)
                if self._want == idx:
                    self._want = -1
                # queue the next sequential frame for read-ahead
                nxt = idx + (1 if fwd else -1)
                if 0 <= nxt < n and self._want < 0 and nxt not in self._buf:
                    self._want = nxt
                self._cv.notify_all()
            try:
                self.ready.emit(idx)
            except RuntimeError:
                break

    # ---- UI API ------------------------------------------------------------
    def request(self, index: int) -> None:
        self._start()
        with self._cv:
            if index >= 0 and index != self._want:
                self._want = index
                self._cv.notify_all()

    def take(self, index: int) -> np.ndarray | None:
        """Frame `index` if ready (and ask the worker for the next one in the
        travel direction); None until it is decoded."""
        if index < 0:
            return None
        self._start()
        with self._cv:
            img = self._buf.get(index)
            if img is not None:
                self._buf.move_to_end(index)
                return img
            if index != self._want:
                self._want = index
                self._cv.notify_all()
        return None

    def wait_open(self, timeout: float = 30.0) -> bool:
        self._start()
        return self._open_done.wait(timeout)

    @property
    def n_frames(self) -> int:
        return self._n

    @property
    def error(self) -> str | None:
        return self._err

    def buffered(self) -> list[int]:
        with self._cv:
            return list(self._buf.keys())

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        if self._src is not None:
            try:
                self._src.close()
            except Exception:  # noqa: BLE001
                pass
            self._src = None
        with self._cv:
            self._buf.clear()


class KeypointOverlay:
    """2D keypoint drawing for a frame, cached per index (a bounded LRU) so
    the overlay is drawn once per frame and reused while scrubbing/playing."""

    def __init__(self, keypoints2d: np.ndarray | None, confidence: np.ndarray | None,
                 conf_gate: float = 0.3, cache: int = MAX_BUFFER,
                 hands: dict | None = None, face: dict | None = None):
        self.kp = keypoints2d
        self.conf = confidence
        self.conf_gate = conf_gate
        self.hands = hands
        self.face = face
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._max = max(2, min(int(cache), MAX_BUFFER))

    def frame(self, index: int, img: np.ndarray | None, draw: bool = True) -> np.ndarray | None:
        if img is None:
            return None
        has_kp = self.kp is not None and index < len(self.kp)
        has_face = bool(self.face) and self.face.get("pts") is not None
        if not draw or (not has_kp and not self.hands and not has_face):
            return img
        hit = self._cache.get(index)
        if hit is not None:
            self._cache.move_to_end(index)
            return hit
        from .preview import draw_face_frame, draw_hands_frame, draw_keypoints

        if has_kp:
            cf = self.conf[index] if self.conf is not None and index < len(self.conf) else None
            out = draw_keypoints(img, self.kp[index], cf, self.conf_gate,
                                 hands=self.hands, frame_index=index, face=self.face)
        else:
            out = draw_face_frame(draw_hands_frame(img, self.hands, index), self.face, index)
        self._cache[index] = out
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return out

    def clear(self) -> None:
        self._cache.clear()
