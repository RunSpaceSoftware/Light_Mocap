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
from ..export.bvh import fk_from_parsed, parse_bvh, rotation_steps_deg, world_rotations_from_parsed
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

# MediaPipe 21-landmark hand wiring (wrist + palm + 5 finger chains)
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
# BGR colours (match the 3D view's L/R colours: left cyan, right orange)
HAND_COLORS = {"l": (200, 208, 56), "r": (64, 160, 240)}
# hand state codes (mocap.tracking.hands.STATE_*)
HAND_STATE_TRACKED, HAND_STATE_PREDICTED, HAND_STATE_BLEND = 1, 2, 3
HAND_STATE_FADED, HAND_STATE_RELAXED = 4, 0
HAND_DRAW_STATES = (0, 1, 2, 3, 4)
RELAXED_COLOR = (140, 140, 140)


def hand_state_style(side: str, state: int) -> tuple[tuple[int, int, int], bool, int]:
    """(BGR colour, dashed?, thickness) for a hand state: solid side colour
    for real detections and blend-in, lighter dashed for predicted, dim
    dashed for faded, grey dashed for relaxed."""
    base = HAND_COLORS.get(side, (200, 200, 200))
    if state in (HAND_STATE_TRACKED, HAND_STATE_BLEND):
        return base, False, 1
    if state == HAND_STATE_PREDICTED:
        light = tuple(int(0.45 * c + 0.55 * 255) for c in base)
        return light, True, 1
    if state == HAND_STATE_FADED:
        dim = tuple(int(0.45 * c) for c in base)
        return dim, True, 1
    return RELAXED_COLOR, True, 1


def _dashed_line(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int],
                 col: tuple[int, int, int], thickness: int = 1, dash: int = 5) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length < 1e-3:
        return
    n = max(1, int(length / max(dash * 2, 2)))
    for k in range(n + 1):
        a = k * 2 * dash / length
        b = (k * 2 + 1) * dash / length
        if a >= 1.0:
            break
        b = min(b, 1.0)
        q1 = (int(round(x1 + (x2 - x1) * a)), int(round(y1 + (y2 - y1) * a)))
        q2 = (int(round(x1 + (x2 - x1) * b)), int(round(y1 + (y2 - y1) * b)))
        cv2.line(img, q1, q2, col, thickness, cv2.LINE_AA)


def draw_hands_frame(img: np.ndarray, hands: dict | None, index: int) -> np.ndarray:
    """Draw the 21-landmark hands of frame `index` on an image copy.

    Real detections and blend-in frames are solid in the side colour;
    predicted frames are lighter dashed, faded frames dim dashed, relaxed
    frames grey dashed (see hand_state_style)."""
    if not hands:
        return img
    out = img
    h, w = img.shape[:2]
    for side in ("l", "r"):
        data = hands.get(side)
        if not data:
            continue
        pts_all = data.get("pts")
        if pts_all is None or index >= len(pts_all):
            continue
        st_all = data.get("state")
        state = int(st_all[index]) if st_all is not None and index < len(st_all) else HAND_STATE_TRACKED
        if state not in HAND_DRAW_STATES:
            continue
        c_all = data.get("conf")
        if c_all is not None and index < len(c_all):
            c = c_all[index]
            if state == HAND_STATE_TRACKED and np.isfinite(c) and c < 0.3:
                continue
        pts = np.asarray(pts_all[index], dtype=float)
        if not np.isfinite(pts).all():
            continue
        if out is img:
            out = img.copy()
        col, dashed, thick = hand_state_style(side, state)
        if not (pts[:, 0].min() > -10000 and pts[:, 0].max() < 10000):
            continue
        for i, j in HAND_BONES:
            if i >= len(pts) or j >= len(pts):
                continue
            p1 = (int(np.clip(pts[i, 0], -10000, 10000)), int(np.clip(pts[i, 1], -10000, 10000)))
            p2 = (int(np.clip(pts[j, 0], -10000, 10000)), int(np.clip(pts[j, 1], -10000, 10000)))
            if dashed:
                _dashed_line(out, p1, p2, col, thick)
            else:
                cv2.line(out, p1, p2, col, thick, cv2.LINE_AA)
        for i in range(len(pts)):
            if not np.isfinite(pts[i]).all():
                continue
            p = (int(round(pts[i, 0])), int(round(pts[i, 1])))
            if not (-w * 2 <= p[0] <= w * 3 and -h * 2 <= p[1] <= h * 3):
                continue
            cv2.circle(out, p, 3 if dashed else 2, col, -1 if not dashed else 1, cv2.LINE_AA)
    return out


def face_from_npz(z) -> dict | None:
    """Extract the face overlay arrays stored in a .kp2d.npz (if any)."""
    if "face_pts" not in z.files:
        return None
    out = {"pts": np.asarray(z["face_pts"], dtype=float)}
    if "face_blendshapes" in z.files:
        out["blendshapes"] = np.asarray(z["face_blendshapes"], dtype=float)
    if "face_names" in z.files:
        out["names"] = [str(n) for n in z["face_names"].tolist()]
    if "face_state" in z.files:
        out["state"] = np.asarray(z["face_state"])
    return out


def draw_face_frame(img: np.ndarray, face: dict | None, index: int) -> np.ndarray:
    """Draw the simplified face outline for frame `index` (if present)."""
    if not face:
        return img
    pts_all = face.get("pts")
    if pts_all is None or index >= len(pts_all):
        return img
    st = face.get("state")
    if st is not None and index < len(st) and int(st[index]) in (0, 3, 4):
        # relaxed / turned-away / faded: no reliable landmarks to draw
        return img
    from .face_panel import draw_face_outline

    return draw_face_outline(img, np.asarray(pts_all[index], dtype=float))


def hands_from_npz(z) -> dict | None:
    """Extract the hand overlay arrays stored in a .kp2d.npz (if any)."""
    if "hand_l" not in z.files and "hand_r" not in z.files:
        return None
    out = {}
    for side in ("l", "r"):
        key = f"hand_{side}"
        if key not in z.files:
            continue
        out[side] = {
            "pts": np.asarray(z[key], dtype=float),
            "conf": np.asarray(z[f"{key}_conf"], dtype=float) if f"{key}_conf" in z.files else None,
            "state": np.asarray(z[f"{key}_state"]) if f"{key}_state" in z.files else None,
        }
    return out or None


def draw_keypoints(image_bgr: np.ndarray, kp2d: np.ndarray | None,
                   conf: np.ndarray | None, conf_gate: float = 0.3,
                   hands: dict | None = None, frame_index: int = 0,
                   face: dict | None = None) -> np.ndarray:
    """Draw the 2D keypoints on a copy of the frame: good-confidence joints in
    green, low-confidence joints in red/orange.  Optional tracked hands
    (thin lines, left cyan / right orange) and face outline."""
    img = image_bgr.copy()
    if kp2d is None:
        return draw_face_frame(draw_hands_frame(img, hands, frame_index), face, frame_index)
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
    return draw_face_frame(draw_hands_frame(img, hands, frame_index), face, frame_index)


# Z-up BVH -> Y-up display: the writer rotates the whole Y-up motion by
# R_up = (x, y, z) -> (x, -z, y), so the inverse brings a Z-up file back to
# the Y-up world axes SkeletonView draws: (x, y, z) -> (x, z, -y).
_ZUP_TO_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _bvh_is_z_up(frames: np.ndarray, names: list[str], cfg: dict) -> bool:
    """True if the BVH FK positions are Z-up (up = +Z) instead of Y-up.

    A BVH file carries no axis marker, so this is decided from the figure
    itself: the median head->ankle vector of an upright figure points
    along the up axis (head above, feet below).  The head-to-ankle span is
    used rather than pelvis->head alone because single-view 3D puts the
    head well in front of the pelvis in depth, which would otherwise
    swamp the pelvis->head depth component (measured on the synthetic
    walk: head-pelvis depth offset ~0.4 m vs ~0.6 m height).  When the
    vector is ambiguous (e.g. a clip spent lying down), the configured
    export axis (`output.axis_convention`, which the GUI run that
    produced the file also used) breaks the tie."""
    cfg_z_up = str((cfg.get("output") or {}).get("axis_convention", "")).upper() == "Z-UP"
    idx = {n: i for i, n in enumerate(names)}
    top = next((n for n in ("head", "head_top", "thorax") if n in idx), None)
    if top is None:
        return cfg_z_up
    ankles = [idx[n] for n in ("l_ankle", "r_ankle") if n in idx]
    if ankles:
        low = frames[:, ankles].mean(axis=1)
    elif "pelvis" in idx:
        low = frames[:, idx["pelvis"]]
    else:
        return cfg_z_up
    d = frames[:, idx[top]] - low
    d = d[np.isfinite(d).all(axis=1)]
    if not len(d):
        return cfg_z_up
    up = np.median(d, axis=0)
    ay, az = abs(float(up[1])), abs(float(up[2]))
    if up[2] > 0 and az > 1.25 * ay:
        return True
    if up[1] > 0 and ay > 1.25 * az:
        return False
    return cfg_z_up


class PreviewData:
    """Loaded once per run: BVH FK positions, frame reader, keypoints.

    `frames`/`root`/`head_rot` are in the project's Y-up world axes (what
    SkeletonView draws): a Z-up BVH (export.axis_convention) is rotated
    back on load, so the reset (front) view always shows the figure
    upright and facing the viewer; the BVH file itself is untouched."""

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
        self.hands: dict | None = None
        self.face: dict | None = None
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
        self.head_rot = None
        if "head" in self.names:
            try:
                self.head_rot = world_rotations_from_parsed(d)[:, self.names.index("head")]
            except Exception:  # noqa: BLE001 - head gizmo is optional
                self.head_rot = None
        self.file_axis_convention = "Y-up"
        if _bvh_is_z_up(self.frames, self.names, self.cfg):
            # display rotation only: Z-up file -> Y-up world axes
            self.frames = self.frames @ _ZUP_TO_YUP.T
            self.root = self.root @ _ZUP_TO_YUP.T
            if self.head_rot is not None:
                self.head_rot = _ZUP_TO_YUP @ self.head_rot
            self.file_axis_convention = "Z-up"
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
        if self.head_rot is not None:
            src_idx = np.clip(np.round(t_src).astype(int), 0, n_src - 1)
            self.head_rot = self.head_rot[src_idx]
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

    def set_keypoints(self, keypoints2d: np.ndarray | None, confidence: np.ndarray | None,
                      hands: dict | None = None, face: dict | None = None) -> None:
        self.keypoints2d = None if keypoints2d is None else np.asarray(keypoints2d, dtype=float)
        self.confidence = None if confidence is None else np.asarray(confidence, dtype=float)
        self.hands = hands
        self.face = face
        self.overlay = KeypointOverlay(self.keypoints2d, self.confidence, hands=hands, face=face)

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
                self.preview.set_keypoints(z["kp"], z["conf"], hands_from_npz(z))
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
