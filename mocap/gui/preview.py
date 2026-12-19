"""Preview data: BVH playback (what was exported) + 2D keypoint drawing.

The right pane plays the exported BVH read back with our own reader
(`mocap.export.bvh.parse_bvh` + `fk_from_parsed`), so what is shown is what
gets exported.  The left pane shows the source video frame (same rotation and
downscale as the pipeline via `video_reader.FrameReader`) with the 2D
keypoints drawn on it.

`PreviewData` also derives the per-frame quality series shown in the Quality
panel and the red timeline ticks, using the same math the pipeline uses
(bone-length outlier thresholds and the rotation fit's 59 deg step cap) so
the GUI never draws conclusions the pipeline does not take.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..errors import MocapError
from ..export.bvh import fk_from_parsed, parse_bvh, rotation_steps_deg
from ..io.video_reader import FrameReader
from .frames import FrameStream, KeypointOverlay

JOINT_ORDER = [
    "pelvis", "r_hip", "r_knee", "r_ankle", "r_heel", "r_toe", "l_hip", "l_knee", "l_ankle",
    "l_heel", "l_toe", "spine", "thorax", "neck", "head", "l_shoulder", "l_elbow", "l_wrist",
    "r_shoulder", "r_elbow", "r_wrist", "hand_l", "hand_r", "head_top",
]
_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (3, 5),
    (0, 6), (6, 7), (7, 8), (8, 9), (8, 10),
    (0, 11), (11, 12), (12, 13), (13, 14), (14, 23),
    (12, 15), (15, 16), (16, 17), (17, 21),
    (12, 18), (18, 19), (19, 20), (20, 22),
]


def draw_keypoints(image_bgr: np.ndarray, kp2d: np.ndarray | None,
                   conf: np.ndarray | None, conf_gate: float = 0.3) -> np.ndarray:
    """Draw the 2D keypoints on a copy of the frame: good-confidence joints in
    green, low-confidence joints in red/orange."""
    img = image_bgr.copy()
    if kp2d is None:
        return img
    kp = np.asarray(kp2d, dtype=float).reshape(-1, 2)
    c = np.asarray(conf, dtype=float).reshape(-1) if conf is not None else np.ones(len(kp))
    h, w = img.shape[:2]
    good = c >= conf_gate
    for i, j in _CONNECTIONS:
        if i < len(kp) and j < len(kp) and good[i] and good[j]:
            p1 = (int(np.clip(kp[i, 0], -10000, 10000)), int(np.clip(kp[i, 1], -10000, 10000)))
            p2 = (int(np.clip(kp[j, 0], -10000, 10000)), int(np.clip(kp[j, 1], -10000, 10000)))
            cv2.line(img, p1, p2, (80, 200, 80), 2, cv2.LINE_AA)
    for i in range(len(kp)):
        if not np.isfinite(kp[i]).all():
            continue
        p = (int(round(kp[i, 0])), int(round(kp[i, 1])))
        if not (-w * 2 <= p[0] <= w * 3 and -h * 2 <= p[1] <= h * 3):
            continue
        col = (60, 230, 60) if good[i] else (40, 80, 230)
        cv2.circle(img, p, 4, col, -1, cv2.LINE_AA)
        if not good[i]:
            cv2.circle(img, p, 6, (40, 80, 230), 1, cv2.LINE_AA)
    return img


class PreviewData:
    """Loaded once per run: BVH FK positions, frame reader, keypoints."""

    def __init__(self, video: str | Path, bvh_path: str | Path, cfg: dict,
                 keypoints2d: np.ndarray | None, confidence: np.ndarray | None,
                 fit_metrics: dict | None = None):
        self.video = str(video)
        self.bvh_path = str(bvh_path)
        self.cfg = cfg
        self.keypoints2d = None if keypoints2d is None else np.asarray(keypoints2d, dtype=float)
        self.confidence = None if confidence is None else np.asarray(confidence, dtype=float)
        self.names: list[str] = []
        self.parents: list[int] = []
        self.frames: np.ndarray | None = None     # (T, J, 3) FK positions (file units)
        self.root: np.ndarray | None = None
        self.step_deg: np.ndarray | None = None
        self.n_frames = 0
        self.fps = 30.0
        self.load_error: str | None = None
        self.fit_metrics = fit_metrics or {}
        self._reader: FrameReader | None = None
        self._stream: FrameStream | None = None
        self.overlay = KeypointOverlay(None, None)
        self._load()

    def _load(self) -> None:
        try:
            d = parse_bvh(self.bvh_path)
        except (MocapError, OSError) as exc:
            self.load_error = str(exc)
            return
        self.names = list(d["names"])
        self.parents = [int(x) for x in d["parents"]]
        self.frames = fk_from_parsed(d)
        self.root = np.asarray(d["root"], dtype=float)
        self.n_frames = int(d["n_frames"])
        self.fps = 1.0 / d["frame_time"] if d["frame_time"] > 0 else 30.0
        self.step_deg = rotation_steps_deg(d)
        self._rescale_to_pipeline_timeline()

    def _rescale_to_pipeline_timeline(self) -> None:
        """If the export fps differs from the pipeline timeline fps (e.g. the
        GUI requested 60 fps output for a 30 fps analysis), resample the FK
        positions onto the pipeline timeline by linear interpolation so the
        video frame and the skeleton stay in sync; the BVH itself is untouched."""
        try:
            src_fps = float(self.cfg.get("video", {}).get("constant_fps") or 0)
        except (TypeError, ValueError):
            src_fps = 0.0
        if src_fps <= 0 or self.frames is None or abs(src_fps - self.fps) < 0.01 or self.fps <= 0:
            return
        n_src = len(self.frames)
        n_out = max(1, int(round((n_src - 1) * src_fps / self.fps)) + 1)
        t_src = np.arange(n_src, dtype=float) * (self.fps / src_fps)
        idx = np.arange(n_out, dtype=float)
        idx = np.clip(idx, 0, n_src - 1)
        self.frames = np.stack([
            np.stack([np.interp(idx, np.arange(n_src), self.frames[:, j, k])
                      for k in range(3)], axis=-1) for j in range(self.frames.shape[1])], axis=1)
        self.n_frames = n_out

    # ---- video frames -----------------------------------------------------
    def _video_args(self) -> tuple:
        v = self.cfg.get("video", {})
        return (self.video, v.get("max_side", 960), v.get("constant_fps"))

    def stream(self) -> FrameStream:
        """Background frame stream for this player (one persistent proxy
        reader, bounded buffer).  Created lazily."""
        if self._stream is None:
            self._stream = FrameStream(*self._video_args(), owner_tag=Path(self.bvh_path).stem)
        return self._stream

    def _ensure_reader(self) -> FrameReader | None:
        if self._reader is not None:
            return self._reader
        try:
            self._reader = FrameReader(*self._video_args())
        except Exception:  # noqa: BLE001
            self._reader = None
        return self._reader

    def set_keypoints(self, keypoints2d: np.ndarray | None, confidence: np.ndarray | None) -> None:
        self.keypoints2d = None if keypoints2d is None else np.asarray(keypoints2d, dtype=float)
        self.confidence = None if confidence is None else np.asarray(confidence, dtype=float)
        self.overlay = KeypointOverlay(self.keypoints2d, self.confidence)

    def video_frame(self, t: int, with_keypoints: bool = True, t_out: int | None = None) -> np.ndarray | None:
        """Synchronous frame read (diagnostics, tests, one-off previews).
        For playback use `stream()` on the UI thread, not this."""
        rd = self._ensure_reader()
        if rd is None:
            return None
        # t is in frame indices of the pipeline timeline (= BVH frames when
        # output.fps is not overridden; the UI only offers that case).
        img = rd.get(t)
        if img is None:
            return None
        if with_keypoints and self.keypoints2d is not None:
            return self.overlay.frame(t, img, draw=True)
        return img

    def far_frame(self, t: int, stream: FrameStream, with_keypoints: bool = True):
        """Non-blocking frame read for playback: returns the buffered frame
        for `t` (overlay drawn once per frame, cached) or None if not ready."""
        img = stream.take(t)
        if img is None:
            return None
        if with_keypoints:
            return self.overlay.frame(t, img, draw=True)
        return img

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream = None
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    # ---- quality series ---------------------------------------------------
    def problem_frames(self) -> set[int]:
        """Frames flagged by the bone-length check, zero-detection frames, and
        frames where the BVH rotation step hits the 59 deg cap."""
        bad: set[int] = set()
        flagged = self.fit_metrics.get("fit", {}).get("cleanup", {}) or {}
        for i in flagged.get("flagged_frames", []) or []:
            try:
                bad.add(int(i))
            except (TypeError, ValueError):
                pass
        det = self.fit_metrics.get("detected")
        if det:
            for i, v in enumerate(det):
                if not v:
                    bad.add(i)
        if self.step_deg is not None:
            for i in np.nonzero(self.step_deg >= 58.5)[0]:
                bad.add(int(i))
        return {i for i in bad if 0 <= i < max(self.n_frames, 1)}

    def marked_frames(self) -> list[int]:
        return sorted(self.problem_frames())


def highlight_frames(metrics: dict, top: int = 10) -> set[int]:
    """Frames to highlight in the compare view for one backend run: the
    worst `top` bone-length outlier frames (raw 3D, derived joints ignored),
    the worst `top` rotation-step frames of the exported BVH, frames without a
    detection and frames where the rotation step hits the 59 deg cap."""
    out: set[int] = set()
    for w in (metrics.get("bone_length_worst_frames") or [])[:top]:
        out.add(int(w["frame"]))
    for w in (metrics.get("rotation_worst_frames") or [])[:top]:
        out.add(int(w["frame"]))
    for i, v in enumerate(metrics.get("detected") or []):
        if not v:
            out.add(i)
    steps = metrics.get("rotation_steps") or []
    for i, v in enumerate(steps):
        if v >= 58.5:
            out.add(i)
    n = int(metrics.get("n_frames") or 0)
    return {f for f in out if 0 <= f < max(n, 1) or n == 0}


class CompareData:
    """One backend's result for the side-by-side compare view: the exported
    BVH played back (FK), the saved 2D keypoints of this backend and the
    highlighted frames."""

    def __init__(self, name: str, video: str | Path, bvh_path: str | Path, cfg: dict,
                 kp_path: str | Path | None = None, metrics: dict | None = None,
                 fit_metrics: dict | None = None):
        self.name = name
        self.video = str(video)
        self.metrics = metrics or {}
        self.preview = PreviewData(video, bvh_path, cfg, None, None,
                                   fit_metrics=fit_metrics if fit_metrics is not None else self.metrics)
        self.kp_path = str(kp_path) if kp_path else None
        self.highlights = highlight_frames(self.metrics)
        self.n_frames = self.preview.n_frames
        self.fps = self.preview.fps
        if self.kp_path:
            try:
                z = np.load(self.kp_path)
                self.preview.set_keypoints(z["kp"], z["conf"])
            except Exception:  # noqa: BLE001 - the overlay is optional
                pass

    def stream(self) -> FrameStream:
        return self.preview.stream()

    def frame_from_stream(self, t: int, stream: FrameStream, with_keypoints: bool = True):
        """Non-blocking frame read for playback: returns the buffered frame
        for `t` (overlay drawn once per frame) or None if not ready yet."""
        img = stream.take(t)
        if img is None:
            return None
        if with_keypoints:
            return self.preview.overlay.frame(t, img, draw=True)
        return img

    def frame(self, t: int, with_keypoints: bool = True) -> np.ndarray | None:
        return self.preview.video_frame(t, with_keypoints=with_keypoints)

    def skeleton(self) -> tuple[list[str], np.ndarray | None, np.ndarray | None]:
        return self.preview.names, self.preview.frames, self.preview.root

    def step_deg(self, t: int) -> float | None:
        d = self.preview.step_deg
        if d is None or t < 0 or t >= len(d):
            return None
        return float(d[t])

    def close(self) -> None:
        self.preview.close()
