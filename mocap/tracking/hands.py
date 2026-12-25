"""Hand / finger tracking from full-resolution body-anchored (oriented) crops.

Backends (selected by tracking.hands.backend in config.yaml):
  - mediapipe: HandLandmarker (21 2D + 21 world landmarks)
  - rtmpose:   RTMPose hand ONNX through rtmlib (21 2D keypoints, no 3D)

Left/right is ALWAYS the body pose wrist the crop came from; the model's
handedness label is recorded for diagnostics only and never used to assign a
hand.  A square crop is cut from the full-resolution source frame.  By
default it is axis-aligned (tracking.hands.rotate_upright: false).  Optionally
it can be rotated so the hand points up (rotate_upright), retried at other
orientations on a miss (tracking.hands.orientations + max_orientation_retries),
and centred from the previous frame's hand landmarks (predict_center); all
three were measured worse on the two real clips (higher flicker, no net
detection gain) and are off by default.  If the two hands' detections land on
the same hand only the better one is kept.

Detection modes (tracking.hands.mode):
  - per_hand_video: one VIDEO landmarker per hand (default, A/B winner)
  - per_hand_image: one IMAGE landmarker per hand (stateless)
  - baseline:       the old single VIDEO landmarker shared by both hands
                    and the larger retry crop (kept for the A/B comparison)

Every detection is checked by `hand_plausibility` (fingertip self-intersection,
palm collapse, bone-length ratios, hand size vs the forearm estimate, edge-on
palm normal).  Implausible shapes are rejected (counted in `rejected`, the
frame is interpolated by the temporal state machine) unless the handedness
score is at least `tracking.hands.min_confidence_validated` (default 0.99;
then kept but flagged `plausible: False`).  The flag/reject rates are reported.

Temporal post-processing (per hand, after all frames are seen):
  - confidence gate (tracking.hands.min_confidence)
  - gaps up to `predict_frames`: PREDICTED (offline: interpolation between
    the neighbouring detected poses — cubic Hermite on the shape, linear on
    the wrist-relative offset; at the clip ends linear extrapolation from
    the last two detections, clamped)
  - longer gaps: fade to a relaxed hand over `fade_frames`, then relaxed
  - a hand that returns after a gap starts from the predicted pose, so the
    blend is continuous (no pop).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..errors import MissingModelError
from ..skeleton.hand_model import default_hand_local
from .crops import body_height_px, hand_crop_spec

# per-hand state codes
STATE_RELAXED = 0
STATE_TRACKED = 1
STATE_PREDICTED = 2
STATE_BLEND = 3
STATE_FADED = 4
STATE_NAMES = ("relaxed", "tracked", "predicted", "blend_in", "faded")
HAND_JOINTS = 21


def _axis_convert(points: np.ndarray, world_axes) -> np.ndarray:
    """Camera-space points (..., 3) -> world axes (same rule as the pipeline)."""
    out = np.asarray(points, dtype=np.float64)[..., [abs(int(a)) for a in world_axes]]
    for k, a in enumerate(world_axes):
        if int(a) < 0:
            out[..., k] *= -1.0
    return out


def hand_crop_image(frame: np.ndarray, cx: float, cy: float, side: float,
                    angle_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Cut a square crop of `side` px centred at (cx, cy) from `frame` (BGR)
    rotated by `angle_deg` (image coords, y down; 0 = axis aligned).
    Returns (crop, R): a crop pixel p maps to the full-res pixel
    R @ (p - side/2) + (cx, cy).  Pixels outside the frame are replicated."""
    import cv2

    side_i = max(8, int(round(side)))
    h, w = frame.shape[:2]
    half = side_i / 2.0
    a = np.radians(float(angle_deg))
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    fc = corners @ R.T + np.array([cx, cy])
    x0, y0 = np.floor(fc.min(axis=0)).astype(int)
    x1, y1 = np.ceil(fc.max(axis=0)).astype(int)
    x0c, y0c = max(int(x0), 0), max(int(y0), 0)
    x1c, y1c = min(int(x1), w), min(int(y1), h)
    if x1c <= x0c or y1c <= y0c:
        return np.zeros((side_i, side_i, 3), np.uint8), R
    sub = frame[y0c:y1c, x0c:x1c]
    sub = cv2.copyMakeBorder(sub, y0c - int(y0), int(y1) - y1c, x0c - int(x0),
                             int(x1) - x1c, cv2.BORDER_REPLICATE)
    # warpAffine wants the inverse map: output pixel -> sub pixel
    M = np.array([[c, -s, cx - x0 - half * c + half * s],
                  [s, c, cy - y0 - half * s - half * c]], dtype=np.float64)
    img = cv2.warpAffine(sub, M, (side_i, side_i), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return img, R


class CropView:
    """A hand crop: image, centre, side, rotation and the map back to full-res."""

    def __init__(self, frame: np.ndarray, cx: float, cy: float, side: float,
                 angle_deg: float = 0.0):
        self.cx = float(cx)
        self.cy = float(cy)
        self.side = float(max(8, int(round(side))))
        self.angle = float(angle_deg)
        self.image, self.R = hand_crop_image(frame, self.cx, self.cy, self.side, self.angle)
        self.origin = (self.cx - self.side / 2.0, self.cy - self.side / 2.0)

    def to_full(self, pts_crop: np.ndarray) -> np.ndarray:
        """Crop pixel coordinates -> full-resolution pixel coordinates."""
        p = np.asarray(pts_crop, dtype=np.float64)
        return (p - self.side / 2.0) @ self.R.T + np.array([self.cx, self.cy])


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


CURL_FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
CURL_FINGERS_ORDER = ("thumb", "index", "middle", "ring", "pinky")


def _bend_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two 2D/3D direction vectors, degrees."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def hand_curl_metrics(pts: np.ndarray, hcfg: dict | None = None) -> dict:
    """Fist / curled-finger geometry of a 21-landmark hand in 2D pixels
    (relative geometry only; 2D phalanx directions are much steadier than
    MediaPipe's hand world landmarks on fingers).

    Per finger (thumb, index, middle, ring, pinky):
      bend_deg  = sum of the bend angles between the 3 phalanx segments
                  (0 = straight finger, ~180 = tightly curled)
      chord     = |tip - mcp| / (sum of the 3 segment lengths)
                  (1 = straight, ~0.3-0.6 = curled)
    Finger state: "curled" when bend >= fist.curl_bend_deg AND chord <=
    fist.curl_chord; "extended" when bend <= fist.ext_bend_deg AND chord >=
    fist.ext_chord; otherwise "partial".  `fist` is True when at least
    fist.min_fingers of the four fingers (index, middle, ring, pinky; the
    thumb is excluded from the count) are curled.  Thresholds come from
    tracking.hands.fist in config.yaml.  Returns bend/chord per finger,
    state per finger, curled/extended lists, `curl_score` (mean 0..1
    closedness) and `fist`."""
    cfg = (hcfg or {}).get("fist", {}) or {}
    curl_chord = float(cfg.get("curl_chord", 0.80))
    curl_bend = float(cfg.get("curl_bend_deg", 90.0))
    ext_chord = float(cfg.get("ext_chord", 0.85))
    ext_bend = float(cfg.get("ext_bend_deg", 50.0))
    min_fingers = int(cfg.get("min_fingers", 4))
    p = np.asarray(pts, dtype=np.float64)
    out = {"bend_deg": {}, "chord": {}, "state": {}, "curled": [], "extended": [],
           "fist": False, "curl_score": 0.0, "n_curled": 0}
    if p.ndim != 2 or p.shape[0] < 21 or p.shape[1] < 2 or not np.isfinite(p[:21, :2]).all():
        return out
    curled = []
    extended = []
    bend_all = {}
    chord_all = {}
    state_all = {}
    scores = []
    for finger in CURL_FINGERS_ORDER:
        a, b, c, d = (p[i] for i in CURL_FINGERS[finger])
        v1, v2, v3 = b - a, c - b, d - c
        l1, l2, l3 = (float(np.linalg.norm(v)) for v in (v1, v2, v3))
        bend = _bend_deg(v1, v2) + _bend_deg(v2, v3)
        total = l1 + l2 + l3
        chord = float(np.linalg.norm(d - a)) / total if total > 1e-9 else 1.0
        bend_all[finger] = bend
        chord_all[finger] = chord
        if bend >= curl_bend and chord <= curl_chord:
            st = "curled"
            curled.append(finger)
        elif bend <= ext_bend and chord >= ext_chord:
            st = "extended"
            extended.append(finger)
        else:
            st = "partial"
        state_all[finger] = st
        # closedness: 0 extended .. 1 curled
        c_score = float(np.clip((1.0 - chord) / max(1.0 - curl_chord, 1e-3), 0.0, 1.0))
        b_score = float(np.clip(bend / max(curl_bend * 1.5, 1.0), 0.0, 1.0))
        scores.append(0.6 * c_score + 0.4 * b_score)
    main_curled = sum(1 for f in ("index", "middle", "ring", "pinky") if f in curled)
    out["bend_deg"] = bend_all
    out["chord"] = chord_all
    out["state"] = state_all
    out["curled"] = curled
    out["extended"] = extended
    out["n_curled"] = main_curled
    out["curl_score"] = float(np.mean(scores)) if scores else 0.0
    out["fist"] = bool(main_curled >= min_fingers)
    return out


def hand_plausibility(pts_full: np.ndarray, hand_size: float,
                      world_rel: np.ndarray | None = None,
                      hcfg: dict | None = None) -> tuple[bool, list[str]]:
    """Shape plausibility of a 21-landmark hand detection.

    pts_full: (21, 2) full-res pixels; hand_size: estimated hand length in
    full-res pixels; world_rel: optional (21, 3) 3D landmarks relative to the
    wrist in world axes (metres).  Checks: finite coordinates, hand length
    (wrist->middle MCP->tip chain) vs the estimated hand size, palm collapse,
    finger bone lengths vs the palm, 2D fingertip X-crossings of non-adjacent
    fingers, and a 3D edge-on palm normal (folded / flat garbage landmarks).
    Thresholds come from tracking.hands.plausibility.  Returns (ok, reasons)."""
    pl = (hcfg or {}).get("plausibility", {}) or {}
    size_lo, size_hi = pl.get("size_ratio", [0.4, 2.0])
    long_ratio = float(pl.get("max_bone_ratio", 2.5))
    cross_max = int(pl.get("max_self_intersections", 0))
    p = np.asarray(pts_full, dtype=np.float64)
    reasons: list[str] = []
    if p.shape != (21, 2) or not np.isfinite(p).all():
        return False, ["nonfinite"]
    chain = (np.linalg.norm(p[9] - p[0]) + np.linalg.norm(p[10] - p[9])
             + np.linalg.norm(p[11] - p[10]) + np.linalg.norm(p[12] - p[11]))
    if hand_size > 1e-6:
        ratio = float(chain / hand_size)
        if ratio < float(size_lo) or ratio > float(size_hi):
            reasons.append(f"size_ratio {ratio:.2f}")
    y = p[9] - p[0]
    ny = float(np.linalg.norm(y))
    if ny < 1e-6:
        return False, ["degenerate_palm"]
    lat = p[5] - p[17]
    if float(np.linalg.norm(lat)) < 0.08 * ny:
        reasons.append("palm_collapsed")
    yn = y / ny
    proj = (p[[5, 9, 13, 17]] - p[0]) @ yn
    if proj.min() < 0.1 * ny or proj.max() > 1.5 * ny:
        reasons.append("mcp_progression")
    # finger self-intersection: fingertips (last bone of each finger) of
    # NON-adjacent fingers crossing another finger's last bone with a clear
    # X crossing (crossing well inside both segments).  Sides of curled
    # fingers touching is normal and does not count.
    tips = ((7, 8, 3), (11, 12, 1), (15, 16, 2), (19, 20, 0), (3, 4, 4))
    crossings = 0
    for i in range(len(tips)):
        a1, b1, f1 = tips[i]
        for j in range(i + 1, len(tips)):
            a2, b2, f2 = tips[j]
            # adjacent fingers (and thumb/index) may legitimately touch
            if abs(f1 - f2) <= 1 or {f1, f2} == {0, 4}:
                continue
            if not _segments_cross(p[a1], p[b1], p[a2], p[b2]):
                continue
            r = p[b1] - p[a1]
            s = p[b2] - p[a2]
            den = float(r[0] * s[1] - r[1] * s[0])
            if abs(den) < 1e-12:
                continue
            qp = p[a2] - p[a1]
            tt = float((qp[0] * s[1] - qp[1] * s[0]) / den)
            uu = float((qp[0] * r[1] - qp[1] * r[0]) / den)
            if 0.25 < tt < 0.75 and 0.25 < uu < 0.75:
                crossings += 1
    if crossings > cross_max:
        reasons.append(f"self_intersection {crossings}")
    palm_len = ny
    for a, b, c in ((5, 6, 7), (6, 7, 8), (9, 10, 11), (10, 11, 12), (13, 14, 15),
                    (14, 15, 16), (17, 18, 19), (18, 19, 20), (1, 2, 3), (2, 3, 4)):
        l1 = float(np.linalg.norm(p[b] - p[a]))
        l2 = float(np.linalg.norm(p[c] - p[b]))
        if l1 > long_ratio * palm_len or l2 > long_ratio * palm_len:
            reasons.append("finger_too_long")
            break
        if min(l1, l2) < 0.02 * palm_len:
            reasons.append("finger_segment_tiny")
            break
    if world_rel is not None:
        w = np.asarray(world_rel, dtype=np.float64)
        if w.shape == (21, 3) and np.isfinite(w).all():
            wy = w[9] - w[0]
            wl = w[5] - w[17]
            n3 = np.cross(wy, wl)
            nn = float(np.linalg.norm(wy) * np.linalg.norm(wl))
            if nn > 1e-12:
                # a valid hand is never seen exactly edge-on in 3D; a palm
                # normal nearly parallel to the view axis means folded/flat
                # garbage landmarks (back-of-hand views are legitimate)
                if abs(float(n3[2])) / nn < float(pl.get("min_palm_side", 0.2)):
                    reasons.append("palm_edge_on")
    return (len(reasons) == 0), reasons


class HandTracker:
    """Runs the hand landmarker on oriented full-resolution crops."""

    def __init__(self, cfg: dict, *, threads: int = 4):
        hcfg = (cfg.get("tracking") or {}).get("hands") or {}
        self.cfg = hcfg
        self.threads = int(threads)
        self.backend = str(hcfg.get("backend", "mediapipe"))
        self.mode = str(hcfg.get("mode", "per_hand_video"))
        self.min_conf = float(hcfg.get("min_confidence", 0.25))
        self.min_validated = float(hcfg.get("min_confidence_validated", 0.25))
        self.max_wrist_offset_frac = float(hcfg.get("max_wrist_offset_frac", 0.75))
        self.orient = [float(a) for a in (hcfg.get("orientations") or [0, 90, 180, 270])]
        self.rotate_upright = bool(hcfg.get("rotate_upright", False))
        self.use_predict = bool(hcfg.get("predict_center", False))
        self.max_retry_extra = int(hcfg.get("max_orientation_retries", 0))
        self.redetect_scale = float(hcfg.get("redetect_scale", 1.6))
        self.time_s = 0.0
        self.calls = 0
        self.frames = 0
        self.duplicate_dropped = 0
        self.wrong_hand_rejected = 0
        self.rejected = 0
        self.flagged = 0
        self.redetects = 0
        self.invalid = 0
        self._last_ts = [0, 0, 0]
        self._prev_pts: dict[str, np.ndarray | None] = {"l": None, "r": None}
        self._world_axes = tuple(int(a) for a in cfg.get("skeleton", {}).get("world_axes", (0, -1, -2)))
        self._mp = None
        self._lm: dict[str, object] = {}
        self._rtm = None
        if self.backend == "mediapipe":
            self._init_mediapipe(cfg)
        elif self.backend == "rtmpose":
            self._init_rtmpose(cfg)
        else:
            raise ValueError(f"unknown tracking.hands.backend '{self.backend}' (mediapipe | rtmpose)")

    def _mp_options(self, mode: str, conf: float):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import HandLandmarkerOptions, RunningMode

        return HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path),
                                     cpu_num_threads=self.threads),
            running_mode=RunningMode.IMAGE if mode == "image" else RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf,
            min_tracking_confidence=conf,
        )

    def _init_mediapipe(self, cfg: dict) -> None:
        from ..config import resolve
        import mediapipe as mp
        from mediapipe.tasks.python.vision import HandLandmarker

        model_path = Path(resolve(cfg, self.cfg.get("model", "models/hand_landmarker.task")))
        if not model_path.is_file():
            raise MissingModelError(
                f"Hand model not found: '{model_path}'. "
                "Run: python scripts/download_models.py --only hands")
        self._model_path = model_path
        self._mp = mp
        if self.mode == "baseline":
            self._lm["shared"] = HandLandmarker.create_from_options(self._mp_options("video", self.min_conf))
        elif self.mode == "per_hand_video":
            for side in ("l", "r"):
                self._lm[side] = HandLandmarker.create_from_options(
                    self._mp_options("video", self.min_conf))
        elif self.mode == "per_hand_image":
            for side in ("l", "r"):
                self._lm[side] = HandLandmarker.create_from_options(
                    self._mp_options("image", self.min_conf))
        else:
            raise ValueError(f"unknown tracking.hands.mode '{self.mode}' "
                             "(baseline | per_hand_video | per_hand_image)")

    def _init_rtmpose(self, cfg: dict) -> None:
        from ..config import resolve
        try:
            from rtmlib import RTMPose
        except ImportError as exc:
            raise MissingModelError(
                "The RTMPose hand backend needs the 'rtmlib' package "
                "(Apache-2.0, ONNX Runtime only), which is not installed. "
                "Install it with: pip install rtmlib") from exc

        model_path = Path(resolve(cfg, self.cfg.get("rtmpose_model", "models/rtmpose_m_hand.onnx")))
        if not model_path.is_file():
            raise MissingModelError(
                f"RTMPose hand model not found: '{model_path}'. "
                "Run: python scripts/download_models.py --only hands")
        size = tuple(self.cfg.get("rtmpose_input_size", (256, 256)))
        self._rtm = RTMPose(str(model_path), model_input_size=size,
                            backend="onnxruntime", device="cpu")

    # ------------------------------------------------------------------ infer
    def _next_ts(self, key: int, timestamp: float) -> int:
        ts = max(int(round(timestamp * 1000.0)), self._last_ts[key] + 1)
        self._last_ts[key] = ts
        return ts

    def _detect_mp(self, crop_img: np.ndarray, landmarker, key: int, timestamp: float) -> dict | None:
        mp = self._mp
        rgb = np.ascontiguousarray(crop_img[:, :, ::-1])
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "per_hand_image":
            res = landmarker.detect(img)
        else:
            res = landmarker.detect_for_video(img, self._next_ts(key, timestamp))
        if not res.hand_landmarks:
            return None
        hl = res.hand_landmarks[0]
        ch, cw = crop_img.shape[:2]
        pts = np.array([(lm.x * cw, lm.y * ch) for lm in hl], dtype=np.float64)
        world = None
        if getattr(res, "hand_world_landmarks", None) and res.hand_world_landmarks:
            world = np.array([(lm.x, lm.y, lm.z) for lm in res.hand_world_landmarks[0]],
                             dtype=np.float64)
        score = 0.5
        label = ""
        if getattr(res, "handedness", None) and res.handedness:
            hd = res.handedness[0][0]
            score = float(hd.score)
            label = str(hd.category_name)
        return {"pts": pts, "world": world, "score": score, "label": label}

    def _detect_rtm(self, crop_img: np.ndarray) -> dict | None:
        h, w = crop_img.shape[:2]
        bboxes = np.array([[0, 0, w, h]], dtype=np.float32)
        kps, scs = self._rtm(crop_img, bboxes=bboxes)
        if not len(kps):
            return None
        pts = np.asarray(kps[0], dtype=np.float64)
        score = float(np.mean(scs[0])) if len(scs) else 0.0
        return {"pts": pts, "world": None, "score": score, "label": "?"}

    def _run_crop(self, crop: CropView, side: str, timestamp: float) -> dict | None:
        t0 = time.perf_counter()
        self.calls += 1
        try:
            if self.backend == "mediapipe":
                if self.mode == "baseline":
                    return self._detect_mp(crop.image, self._lm["shared"], 2, timestamp)
                return self._detect_mp(crop.image, self._lm[side], 1 if side == "r" else 0, timestamp)
            return self._detect_rtm(crop.image)
        finally:
            self.time_s += time.perf_counter() - t0

    def _evaluate(self, hit: dict | None, crop: CropView, hand_size: float,
                  wrist_xy=None, wrist_ref: float = 0.0) -> dict | None:
        """Score gate + plausibility check of one hit.

        A hit that misses detection gets no score.  A hit whose shape is not
        plausible is rejected unless its score is >= min_confidence_validated
        (then it is kept and flagged, `plausible: False`); the shape check
        therefore replaces the old high score gate."""
        if hit is None:
            return None
        pts_full = crop.to_full(hit["pts"])
        if wrist_xy is not None:
            ref = max(float(hand_size), float(wrist_ref))
            if float(np.linalg.norm(pts_full[0] - np.asarray(wrist_xy, dtype=float))) > self.max_wrist_offset_frac * ref:
                self.wrong_hand_rejected += 1
                return None
        world_rel = None
        if hit.get("world") is not None:
            w = _axis_convert(hit["world"], self._world_axes)
            world_rel = w - w[0]
        ok, reasons = hand_plausibility(pts_full, hand_size, world_rel, self.cfg)
        score = float(hit["score"])
        if not ok:
            if score < self.min_validated:
                self.rejected += 1
                return None
            self.flagged += 1
        curl = hand_curl_metrics(pts_full, self.cfg)
        return {"pts_full": pts_full, "world_cam": hit.get("world"),
                "score": score, "label": hit.get("label", ""),
                "plausible": bool(ok), "reasons": reasons,
                "fist": bool(curl["fist"]), "curl": curl}

    def _try_orientations(self, full_bgr, cx, cy, side_px, hs, side, timestamp,
                          angles, predicted_center: bool, wrist_xy=None,
                          wrist_ref: float = 0.0) -> dict | None:
        for k, ang in enumerate(angles):
            if k > self.max_retry_extra:
                break
            crop = CropView(full_bgr, cx, cy, side_px, ang)
            hit = self._run_crop(crop, side, timestamp)
            ev = self._evaluate(hit, crop, hs, wrist_xy, wrist_ref)
            if ev is not None:
                ev.update({"hand_size": float(hs), "crop_side": float(crop.side),
                           "crop_box": [float(crop.origin[0]), float(crop.origin[1]), float(crop.side)],
                           "redetect": k > 0, "angle": float(ang),
                           "center_predicted": predicted_center})
                return ev
        return None

    def detect(self, full_bgr: np.ndarray, kp_full: np.ndarray, conf: np.ndarray,
               timestamp: float) -> dict:
        """One frame: return {"l": rec|None, "r": rec|None} from body crops.

        kp_full: (24, 2) body keypoints in FULL-resolution pixels; conf: (24,).
        rec keys: pts_full (21,2), world_cam (21,3)|None, score, hand_size,
        crop_side, crop_box (x0,y0,side), label, redetect, angle, plausible,
        reasons, center_predicted.
        """
        hcfg = self.cfg
        self.frames += 1
        out = {"l": None, "r": None}
        for side in ("l", "r"):
            spec = hand_crop_spec(kp_full, conf, side, hcfg)
            if spec is None:
                self._prev_pts[side] = None
                continue
            cx, cy, hs, side_px = spec["cx"], spec["cy"], spec["hand_size"], spec["crop_side"]
            d = np.asarray(spec.get("dir", (0.0, 1.0)), dtype=float)
            base_ang = 0.0
            if self.rotate_upright and float(np.linalg.norm(d)) > 1e-6:
                base_ang = float(np.degrees(np.arctan2(d[0], -d[1])))
            angles = [base_ang + a for a in self.orient]
            predicted_center = False
            pp = self._prev_pts[side] if self.use_predict else None
            if pp is not None:
                palm = 0.5 * (pp[0] + pp[9])
                if float(np.linalg.norm(palm - spec["wrist"])) < 2.2 * hs:
                    cx = 0.65 * float(palm[0]) + 0.35 * cx
                    cy = 0.65 * float(palm[1]) + 0.35 * cy
                    predicted_center = True
            bh = body_height_px(kp_full, conf)
            hs_body = float(hcfg.get("hand_size_body_ratio", 0.11)) * bh if bh else 0.0
            wrist_ref = max(hs, hs_body)
            wrist_xy = np.asarray(spec["wrist"], dtype=float)
            best = self._try_orientations(full_bgr, cx, cy, side_px, hs, side, timestamp,
                                          angles, predicted_center, wrist_xy, wrist_ref)
            if best is None and predicted_center:
                # second pass with the body-wrist centre
                self.redetects += 1
                best = self._try_orientations(full_bgr, spec["cx"], spec["cy"], side_px, hs,
                                              side, timestamp, angles, False, wrist_xy, wrist_ref)
                if best is not None:
                    best["redetect"] = True
            if best is not None:
                self._prev_pts[side] = best["pts_full"]
                out[side] = best
            else:
                self._prev_pts[side] = None
        # never let one physical hand be assigned to both sides: if both
        # detections put the wrist within min_separation_frac * hand size,
        # keep only the higher-score one
        a, b = out["l"], out["r"]
        if a is not None and b is not None:
            sep = float(hcfg.get("min_separation_frac", 0.35))
            dist = float(np.linalg.norm(a["pts_full"][0] - b["pts_full"][0]))
            ref = min(a["hand_size"], b["hand_size"])
            if dist < sep * ref:
                self.duplicate_dropped += 1
                if a["score"] >= b["score"]:
                    out["r"] = None
                    self._prev_pts["r"] = None
                else:
                    out["l"] = None
                    self._prev_pts["l"] = None
        return out

    def close(self) -> None:
        self._lm = {}
        self._rtm = None


# ------------------------------------------------------------------ propagation
_PROP_BONES = ((5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14),
               (14, 15), (15, 16), (17, 18), (18, 19), (19, 20), (1, 2), (2, 3), (3, 4))


def _bone_dirs(pts: np.ndarray) -> np.ndarray:
    """Unit 2D direction of the 15 finger bones (21,2|3) -> (15,2)."""
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim == 2 and p.shape[1] > 2:
        p = p[:, :2]
    out = np.zeros((len(_PROP_BONES), 2), dtype=np.float64)
    for k, (a, b) in enumerate(_PROP_BONES):
        v = p[b] - p[a]
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            out[k] = v / n
    return out


def _shape_diff_deg(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Mean direction change (degrees) of the 15 finger bones between two
    hands; translation/scale invariant."""
    da = _bone_dirs(pts_a)
    db = _bone_dirs(pts_b)
    dots = np.clip(np.sum(da * db, axis=1), -1.0, 1.0)
    return float(np.degrees(np.arccos(dots)).mean())


def _chain_len(pts: np.ndarray) -> float:
    p = np.asarray(pts, dtype=np.float64)
    return float(np.linalg.norm(p[9] - p[0]) + np.linalg.norm(p[10] - p[9])
                 + np.linalg.norm(p[11] - p[10]) + np.linalg.norm(p[12] - p[11]))


def _buffer_gap_frames(video_path, wanted: set[int], cfg: dict, max_mb: float):
    """Second streaming decode pass: buffer only the missing frames we may
    re-detect as JPEG (bounded memory, ~0.15-0.3 MB per 1080p frame).  Returns
    (dict index->BGR, stats).  Full-resolution frames are needed because the
    ROI crops are tiny; the pass never keeps more than one decoded frame at a
    time beyond the buffered JPEGs."""
    import cv2
    from ..io import video_reader
    import time as _time

    t0 = _time.perf_counter()
    store: dict[int, bytes] = {}
    total = 0
    cap_bytes = int(max_mb * 1024 * 1024)
    truncated = 0
    last = max(wanted) if wanted else -1
    if wanted:
        st = video_reader.stream_video(
            video_path, max_side=int(cfg["video"].get("max_side", 960)),
            queue_size=int(cfg["video"].get("queue_size", 8)),
            target_fps=cfg["video"].get("constant_fps"), keep_full=True)
        for fr in st:
            if fr.index > last:
                break
            if fr.index in wanted:
                full = fr.full_image if fr.full_image is not None else fr.image
                ok, buf = cv2.imencode(".jpg", full, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ok and total + len(buf) <= cap_bytes:
                    store[fr.index] = bytes(buf.tobytes())
                    total += len(buf)
                else:
                    truncated += 1
    return store, {"frames": len(store), "mb": round(total / 1e6, 1),
                   "truncated": int(truncated), "time_s": round(_time.perf_counter() - t0, 2)}


def propagate_hands(video_path, raw: list, n_frames: int, cfg: dict, full_size,
                    fps: float = 30.0, body_wrist_full=None) -> tuple[list, dict]:
    """Offline bidirectional ROI propagation of hand detections across gaps.

    Starts from high-confidence, plausible detections (seeds) and walks
    forward (and backward) through each gap.  For every missing frame the crop
    is centred on the previous/next accepted hand landmarks (a hand-landmark
    ROI, not the body wrist), the model re-detects on that tight crop, and the
    result is kept only when it agrees with the neighbouring detection on:
      - wrist position continuity (step and linear interpolation between the
        gap boundaries, x hand size),
      - hand size (wrist->middle-tip chain length ratio),
      - finger shape (mean direction change of the 15 finger bones),
      - shape plausibility and score.
    Forward and backward candidates are merged (higher score wins).  Returns
    (new_raw, report); raw is modified copies of the per-frame dicts only where
    a propagated detection was accepted (`propagated`: "fwd"/"bwd"/"both")."""
    import time as _time
    hcfg = (cfg.get("tracking") or {}).get("hands") or {}
    pc = hcfg.get("propagation") or {}
    report = {"enabled": bool(pc.get("enabled", False)), "l": {}, "r": {}}
    if not pc.get("enabled", False):
        return raw, report
    t0 = _time.perf_counter()
    max_gap = int(pc.get("max_gap", 45))
    seed_conf = float(pc.get("seed_conf", 0.85))
    roi_scale = float(pc.get("roi_scale", 2.0))
    min_roi_ratio = float(pc.get("min_roi_hand_ratio", 0.8))
    max_wrist = float(pc.get("max_wrist_jump", 0.45))
    max_wrist_offset_frac = float(hcfg.get("max_wrist_offset_frac", 0.75))
    interp_wrist = float(pc.get("interp_wrist_jump", 0.6))
    size_lo, size_hi = (float(x) for x in pc.get("size_ratio", (0.7, 1.3)))
    max_shape = float(pc.get("max_finger_angle_deg", 45.0))
    min_score = float(pc.get("min_score", 0.5))
    world_axes = tuple(int(a) for a in cfg["skeleton"].get("world_axes", (0, 1, 2)))
    raw = [dict(r) if isinstance(r, dict) else {} for r in raw]
    recs = {s: [raw[t].get(s) if isinstance(raw[t], dict) else None for t in range(n_frames)]
            for s in ("l", "r")}

    def is_seed(r):
        return (r is not None and float(r.get("score", 0.0)) >= seed_conf
                and bool(r.get("plausible", True)))

    # plan gaps per side: only the frames near the seed can pass the wrist /
    # plausibility checks, so buffer only the first `fwd_len` frames after the
    # left seed and the last `bwd_len` frames before the right seed (bounds the
    # buffered bytes on long videos: the 5-minute stress clip buffered 11k
    # frames before this cap)
    fwd_len = max(1, int(pc.get("fwd_frames", 16)))
    bwd_len = max(1, int(pc.get("bwd_frames", 8)))
    plans = {}
    wanted: set[int] = set()
    for side in ("l", "r"):
        rs = recs[side]
        real = [r is not None for r in rs]
        gaps = []
        t = 0
        while t < n_frames:
            if real[t]:
                t += 1
                continue
            a = t
            while t < n_frames and not real[t]:
                t += 1
            b = t - 1
            if b - a + 1 > max_gap:
                continue
            left = a - 1 if a > 0 and real[a - 1] else None
            right = b + 1 if b + 1 < n_frames and real[b + 1] else None
            fwd_ok = left is not None and is_seed(rs[left])
            bwd_ok = right is not None and is_seed(rs[right])
            if not fwd_ok and not bwd_ok:
                continue
            gaps.append({"a": a, "b": b, "left": left, "right": right,
                         "fwd_ok": fwd_ok, "bwd_ok": bwd_ok})
            if fwd_ok:
                for f in range(a, min(b, a + fwd_len - 1) + 1):
                    wanted.add(f)
            if bwd_ok:
                for f in range(max(a, b - bwd_len + 1), b + 1):
                    wanted.add(f)
        plans[side] = gaps

    store, buf_stats = _buffer_gap_frames(
        video_path, wanted, cfg, float(pc.get("buffer_mb", 120)))
    # tiny LRU of full-res decoded frames (<= 2 frames, ~12 MB at 1080p):
    # never keep a whole decode cache in memory (HARD RULE 3)
    dec_cache: dict[int, np.ndarray] = {}

    def frame_at(t: int):
        if t in dec_cache:
            return dec_cache[t]
        import cv2
        buf = store.get(t)
        if buf is None:
            return None
        img = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        while len(dec_cache) >= 2:
            dec_cache.pop(next(iter(dec_cache)))
        dec_cache[t] = img
        return img

    # one stateless IMAGE landmarker for ROI re-detection
    from ..config import resolve
    from pathlib import Path
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    model_path = Path(resolve(cfg, hcfg.get("model", "models/hand_landmarker.task")))
    if not model_path.is_file():
        raise MissingModelError(
            f"Hand model not found: '{model_path}'. "
            "Run: python scripts/download_models.py --only hands")
    lm = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path),
                                 cpu_num_threads=int(pc.get("threads", 4))),
        running_mode=RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=float(pc.get("min_confidence", hcfg.get("min_confidence", 0.25))),
        min_hand_presence_confidence=float(pc.get("min_confidence", hcfg.get("min_confidence", 0.25))),
        min_tracking_confidence=float(pc.get("min_confidence", hcfg.get("min_confidence", 0.25))),
    ))

    calls = 0

    def try_frame(frame, ref_rec, side, t, all_recs, left, right, t_from, t_to, direction):
        nonlocal calls
        if frame is None:
            return None, "no_frame"
        ref = np.asarray(ref_rec["pts_full"], dtype=np.float64)
        hs = float(ref_rec["hand_size"])
        x0, y0 = ref[:, 0].min(), ref[:, 1].min()
        x1, y1 = ref[:, 0].max(), ref[:, 1].max()
        side_px = max(float(x1 - x0), float(y1 - y0), min_roi_ratio * hs) * roi_scale
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        crop = CropView(frame, cx, cy, side_px, 0.0)
        calls += 1
        rgb = np.ascontiguousarray(crop.image[:, :, ::-1])
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_landmarks:
            return None, "miss"
        hl = res.hand_landmarks[0]
        ch, cw = crop.image.shape[:2]
        pts_crop = np.array([(lm_.x * cw, lm_.y * ch) for lm_ in hl], dtype=np.float64)
        pts = crop.to_full(pts_crop)
        if not np.isfinite(pts).all():
            return None, "invalid"
        world_cam = None
        world_rel = None
        if getattr(res, "hand_world_landmarks", None) and res.hand_world_landmarks:
            world_cam = np.array([(lm_.x, lm_.y, lm_.z)
                                  for lm_ in res.hand_world_landmarks[0]], dtype=np.float64)
            w = _axis_convert(world_cam, world_axes)
            world_rel = w - w[0]
        score = 0.5
        label = ""
        if getattr(res, "handedness", None) and res.handedness:
            score = float(res.handedness[0][0].score)
            label = str(res.handedness[0][0].category_name)
        if score < min_score:
            return None, "score"
        # size continuity
        chain_new = _chain_len(pts)
        chain_ref = _chain_len(ref)
        if chain_ref <= 1e-9 or chain_new <= 1e-9:
            return None, "size"
        ratio = chain_new / chain_ref
        if ratio < size_lo or ratio > size_hi:
            return None, "size"
        hs_new = hs * ratio
        # wrist continuity: step from the reference accepted frame, and linear
        # interpolation between the gap boundaries when both are real
        wr_new = pts[0]
        tol_ref = max_wrist * hs
        if float(np.linalg.norm(wr_new - ref[0])) > tol_ref:
            return None, "wrist"
        # the accepted wrist must also belong to THIS side's body wrist:
        # propagation continuity alone can walk onto the other hand when
        # the hands are close (measured on DOOOOM.mp4 f53-59, where both
        # tracks ended up on the same physical hand)
        if body_wrist_full is not None:
            bw = np.asarray(body_wrist_full[side][t], dtype=np.float64)
            if np.isfinite(bw).all():
                ref_bw = max(hs_new, hs)
                if float(np.linalg.norm(wr_new - bw)) > max_wrist_offset_frac * ref_bw:
                    return None, "wrong_wrist"
        if left is not None and right is not None and all_recs[left] is not None and all_recs[right] is not None:
            u = (t - left) / float(max(right - left, 1))
            wr_l = np.asarray(all_recs[left]["pts_full"], dtype=np.float64)[0]
            wr_r = np.asarray(all_recs[right]["pts_full"], dtype=np.float64)[0]
            expected = (1.0 - u) * wr_l + u * wr_r
            if float(np.linalg.norm(wr_new - expected)) > interp_wrist * hs:
                return None, "wrist_interp"
        # finger shape continuity with the reference neighbour
        if _shape_diff_deg(pts, ref) > max_shape:
            return None, "shape"
        # plausibility
        ok, reasons = hand_plausibility(pts, hs_new, world_rel, hcfg)
        if not ok:
            return None, "plausible"
        curl = hand_curl_metrics(pts, hcfg)
        rec = {"pts_full": pts, "world_cam": world_cam, "score": score, "label": label,
               "plausible": True, "reasons": reasons, "fist": bool(curl["fist"]),
               "curl": curl, "hand_size": hs_new, "crop_side": float(crop.side),
               "crop_box": [float(crop.origin[0]), float(crop.origin[1]), float(crop.side)],
               "redetect": False, "angle": 0.0, "center_predicted": True,
               "propagated": direction, "prop_score": score,
               "prop_seed_score": float(ref_rec.get("score", 0.0)),
               "prop_gap": [int(left if left is not None else -1),
                            int(right if right is not None else -1)],
               "prop_from": int(t_from) if t_from is not None else -1,
               "prop_to": int(t_to) if t_to is not None else -1}
        return rec, "ok"

    top_stats = {"gaps": 0, "gap_frames": 0, "roi_calls": 0, "accepted": 0,
                 "fwd": 0, "bwd": 0, "both": 0, "rejected": {}}

    for side in ("l", "r"):
        rs = recs[side]
        side_stats = {"gaps": len(plans[side]), "gap_frames": 0, "fwd_candidates": 0,
                      "bwd_candidates": 0, "accepted": 0, "fwd": 0, "bwd": 0, "both": 0,
                      "rejected": {}}
        for gp in plans[side]:
            a, b, left, right = gp["a"], gp["b"], gp["left"], gp["right"]
            side_stats["gap_frames"] += b - a + 1
            top_stats["gap_frames"] += b - a + 1
            fwd: dict[int, dict] = {}
            bwd: dict[int, dict] = {}
            if gp["fwd_ok"]:
                prev_idx = left
                prev_rec = rs[left]
                for t in range(a, min(b, a + fwd_len - 1) + 1):
                    rec, why = try_frame(frame_at(t), prev_rec, side, t, rs, left, right,
                                         left, right, "fwd")
                    if rec is not None:
                        fwd[t] = rec
                        prev_idx = t
                        prev_rec = rec
                        side_stats["fwd_candidates"] += 1
                    else:
                        side_stats["rejected"]["fwd_" + why] = side_stats["rejected"].get("fwd_" + why, 0) + 1
                        break  # chain broken: stop forward walk
            if gp["bwd_ok"]:
                next_idx = right
                next_rec = rs[right]
                for t in range(b, max(a, b - bwd_len + 1) - 1, -1):
                    rec, why = try_frame(frame_at(t), next_rec, side, t, rs, left, right,
                                         right, left, "bwd")
                    if rec is not None:
                        bwd[t] = rec
                        next_idx = t
                        next_rec = rec
                        side_stats["bwd_candidates"] += 1
                    else:
                        side_stats["rejected"]["bwd_" + why] = side_stats["rejected"].get("bwd_" + why, 0) + 1
                        break
            for t in range(a, b + 1):
                rf, rb = fwd.get(t), bwd.get(t)
                if rf is None and rb is None:
                    continue
                if rf is not None and rb is not None:
                    # both validated individually: prefer the higher score
                    chosen = rf if rf["score"] >= rb["score"] else rb
                    chosen = dict(chosen)
                    chosen["propagated"] = "both"
                    side_stats["both"] += 1
                else:
                    chosen = rf if rf is not None else rb
                    side_stats["fwd" if rf is not None else "bwd"] += 1
                raw[t][side] = chosen
                rs[t] = chosen
                side_stats["accepted"] += 1

        report[side] = side_stats
        for k in ("gaps", "gap_frames"):
            top_stats[k] = top_stats.get(k, 0) + side_stats[k]
        top_stats["accepted"] += side_stats["accepted"]
        top_stats["both"] += side_stats["both"]
        top_stats["fwd"] += side_stats["fwd"]
        top_stats["bwd"] += side_stats["bwd"]
    lm.close()
    top_stats["roi_calls"] = int(calls)
    top_stats["buffer"] = buf_stats
    top_stats["time_s"] = round(_time.perf_counter() - t0, 2)
    top_stats["params"] = {"max_gap": max_gap, "seed_conf": seed_conf,
                           "roi_scale": roi_scale, "max_wrist_jump": max_wrist,
                           "interp_wrist_jump": interp_wrist,
                           "size_ratio": [size_lo, size_hi],
                           "max_finger_angle_deg": max_shape,
                           "min_score": min_score}
    report.update(top_stats)
    report["enabled"] = True
    return raw, report


# ------------------------------------------------------------------ temporal
def _norm_hand_size(records: list[dict | None]) -> float:
    sizes = [r["hand_size"] for r in records if r is not None]
    return float(np.median(sizes)) if sizes else 0.0


def _hermite(p0: np.ndarray, m0: np.ndarray, p1: np.ndarray, m1: np.ndarray, u: float) -> np.ndarray:
    u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0
            + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1)


def _blend_pose(p0, p1, u: float):
    """Blend two poses (rel2d, world_rel) at fraction u with a cubic Hermite
    (ease in/out) so the shape does not jump at the gap edges."""
    out = []
    for a, b in zip(p0, p1):
        span = 1.0
        m0 = (b - a) / span
        m1 = m0
        out.append(_hermite(a, m0, b, m1, u))
    return tuple(out)


def postprocess_hand(raw: list[dict], n_frames: int, cfg: dict, fps: float,
                     out_size: tuple[int, int], full_size: tuple[int, int],
                     body_wrist_out: dict[str, np.ndarray],
                     relaxed_frames: dict[str, np.ndarray] | None = None) -> dict:
    """Temporal gate / predict / fade / blend per hand (offline: uses both
    past and future frames).

    raw[t] = {"l": rec|None, "r": rec|None} from HandTracker.detect().
    body_wrist_out[side]: (T, 2) body wrist in the pipeline output frame
    (used to anchor 2D poses when predicted/faded).
    relaxed_frames[side]: optional (T, 3, 3) hand frames (columns x/y/z as
    hand_model) orienting the relaxed/fist fallback pose per frame along
    the forearm with the neutral palm; without it the fallback is a fixed
    fingers-up/palm-to-camera pose regardless of arm direction (wrong for
    a hanging or forward arm, kept only for callers without body pose).
    Returns {"l": track, "r": track, "report": {...}} where track has
    state (T,), detected (T,), score (T,), pts2d (T,21,2) in output-frame
    pixels, world_rel (T,21,3) world axes relative to the wrist, weight (T,).
    """
    hcfg = cfg.get("tracking", {}).get("hands", {})
    predict_frames = int(hcfg.get("predict_frames", 8))
    blend_frames = max(int(hcfg.get("blend_frames", 4)), 1)
    fade_frames = max(int(hcfg.get("fade_frames", 6)), 1)
    flex = float(hcfg.get("relaxed_flex_deg", 15.0))
    world_axes = tuple(int(a) for a in cfg.get("skeleton", {}).get("world_axes", (0, -1, -2)))
    ow, oh = out_size
    fw, fh = full_size
    sx, sy = ow / max(fw, 1), oh / max(fh, 1)
    # --- cross-side assignment repair -------------------------------------
    # Work on copies so the caller's raw records are not mutated.  When both
    # hands are detected in a frame but each root sits closer to the OTHER
    # side's body wrist, the side assignment is swapped (measured on
    # DOOOOM.mp4 f53: roots exchanged, correct-cost 213 px vs swapped 38 px);
    # swap the records back.  Then drop any remaining record whose root is
    # implausibly far from its own body wrist (the other hand inside the
    # crop, or a propagated walk onto the wrong hand) — downstream treats
    # it as a miss and predicts from the body wrist instead.
    raw2 = [dict(r) if isinstance(r, dict) else {} for r in raw]
    _sizes = [float(r["hand_size"]) for fr in raw2 for r in fr.values()
              if r is not None and "hand_size" in r]
    med_hs_out = float(np.median(_sizes)) * 0.5 * (sx + sy) if _sizes else 0.0
    hand_swaps_corrected = 0
    _bwl = body_wrist_out.get("l") if isinstance(body_wrist_out, dict) else None
    _bwr = body_wrist_out.get("r") if isinstance(body_wrist_out, dict) else None
    if med_hs_out > 0 and _bwl is not None and _bwr is not None:
        _scale = np.array([sx, sy])
        for t in range(min(n_frames, len(raw2))):
            fr = raw2[t]
            rl, rr = fr.get("l"), fr.get("r")
            if rl is None or rr is None:
                continue
            hl = np.asarray(rl["pts_full"], dtype=np.float64)[0] * _scale
            hr = np.asarray(rr["pts_full"], dtype=np.float64)[0] * _scale
            bl, br = np.asarray(_bwl[t], float), np.asarray(_bwr[t], float)
            if not (np.isfinite(bl).all() and np.isfinite(br).all()):
                continue
            correct = float(np.linalg.norm(hl - bl) + np.linalg.norm(hr - br))
            swapped = float(np.linalg.norm(hl - br) + np.linalg.norm(hr - bl))
            if swapped + 0.25 * med_hs_out < correct:
                fr["l"], fr["r"] = rr, rl
                hand_swaps_corrected += 1
    report_by_side = {}
    result = {}
    for side in ("l", "r"):
        recs = [raw2[t].get(side) if t < len(raw2) else None for t in range(n_frames)]
        wrong_wrist = 0
        if med_hs_out > 0:
            _frac = float(hcfg.get("max_wrist_offset_frac", 0.75))
            _scale = np.array([sx, sy])
            for _t in range(n_frames):
                _r = recs[_t]
                if _r is None:
                    continue
                _root = np.asarray(_r["pts_full"], dtype=np.float64)[0] * _scale
                _bwall = body_wrist_out.get(side) if isinstance(body_wrist_out, dict) else None
                _bw = np.asarray(_bwall[_t], dtype=float) if _bwall is not None else np.array([np.nan, np.nan])
                if not (np.isfinite(_root).all() and np.isfinite(_bw).all()):
                    continue
                _rec_hs = float(_r.get("hand_size", 0.0)) * 0.5 * (sx + sy)
                _ref = max(_rec_hs, med_hs_out)
                if float(np.linalg.norm(_root - _bw)) > _frac * _ref:
                    recs[_t] = None
                    wrong_wrist += 1
        detected = np.array([r is not None for r in recs], dtype=bool)
        score = np.zeros(n_frames, dtype=np.float64)
        score_raw = np.full(n_frames, np.nan, dtype=np.float64)
        pts2d = np.zeros((n_frames, HAND_JOINTS, 2), dtype=np.float64)
        world_rel = np.zeros((n_frames, HAND_JOINTS, 3), dtype=np.float64)
        state = np.zeros(n_frames, dtype=np.int8)
        weight = np.zeros(n_frames, dtype=np.float64)
        relaxed = default_hand_local(side, flex)
        fist_flex = float(hcfg.get("fist_flex_deg", 65.0))
        relaxed_fist = default_hand_local(side, fist_flex)
        wrist2d = body_wrist_out.get(side)
        if wrist2d is None:
            wrist2d = np.zeros((n_frames, 2))
        hand_size_full = _norm_hand_size(recs)
        hand_len_m = float(np.linalg.norm(relaxed[9]) + np.linalg.norm(relaxed[10] - relaxed[9])
                           + np.linalg.norm(relaxed[11] - relaxed[10])
                           + np.linalg.norm(relaxed[12] - relaxed[11]))
        scale2d = hand_size_full / hand_len_m if hand_size_full > 1.0 else 60.0
        labels = {}
        label_mismatch = 0
        detected_rel2d = np.zeros((n_frames, HAND_JOINTS, 2), dtype=np.float64)
        detected_world = np.zeros((n_frames, HAND_JOINTS, 3), dtype=np.float64)
        relaxed_rel2d = relaxed[:, :2] * scale2d * np.array([1.0, -1.0])
        relaxed_pose = (relaxed_rel2d, relaxed)
        fist_rel2d = relaxed_fist[:, :2] * scale2d * np.array([1.0, -1.0])
        fist_pose = (fist_rel2d, relaxed_fist)
        _rframes = (relaxed_frames or {}).get(side)

        def _fallback_pose(t, fist=False):
            if _rframes is None or t >= len(_rframes):
                return fist_pose if fist else relaxed_pose
            local = relaxed_fist if fist else relaxed
            world = local @ np.asarray(_rframes[t], dtype=np.float64).T
            rel2d = world[:, :2] * scale2d * np.array([1.0, -1.0])
            return (rel2d, world)
        fist_detected = np.zeros(n_frames, dtype=bool)
        fist_out = np.zeros(n_frames, dtype=bool)
        for t in range(n_frames):
            r = recs[t]
            if r is None:
                continue
            pfull = np.asarray(r["pts_full"], dtype=np.float64)
            p2d = pfull * np.array([sx, sy])
            detected_rel2d[t] = p2d - wrist2d[t]
            curl_t = r.get("curl")
            if curl_t is None:
                curl_t = hand_curl_metrics(pfull, hcfg)
            fist_detected[t] = bool(r.get("fist", curl_t.get("fist", False)))
            wc = r.get("world_cam")
            if wc is not None:
                ww = _axis_convert(wc, world_axes)
                detected_world[t] = ww - ww[0]
            else:
                xy = (p2d - p2d[0]) / max(scale2d, 1e-6)
                ww = np.zeros((HAND_JOINTS, 3))
                ww[:, 0] = xy[:, 0]
                ww[:, 1] = -xy[:, 1]
                detected_world[t] = ww
            score_raw[t] = r["score"]
            lab = r.get("label", "")
            if lab in ("Left", "Right"):
                labels[lab] = labels.get(lab, 0) + 1
                want = "Left" if side == "l" else "Right"
                if lab != want:
                    label_mismatch += 1

        det_ts = np.nonzero(detected)[0]
        pred_cache: dict[int, tuple] = {}

        def predict_at(t: int):
            if t in pred_cache:
                return pred_cache[t]
            prev_idx = det_ts[det_ts < t]
            next_idx = det_ts[det_ts > t]
            if len(prev_idx) and len(next_idx):
                a, b = int(prev_idx[-1]), int(next_idx[0])
                u = (t - a) / float(b - a)
                pose = _blend_pose((detected_rel2d[a], detected_world[a]),
                                   (detected_rel2d[b], detected_world[b]), u)
            elif len(prev_idx):
                a = int(prev_idx[-1])
                pa = (detected_rel2d[a], detected_world[a])
                if len(prev_idx) > 1 and not fist_detected[a]:
                    a2 = int(prev_idx[-2])
                    v = ((detected_rel2d[a] - detected_rel2d[a2]) * (t - a) / max(a - a2, 1),
                         (detected_world[a] - detected_world[a2]) * (t - a) / max(a - a2, 1))
                    n2 = float(np.linalg.norm(v[0], axis=1).max())
                    cap = 0.25 * scale2d
                    if n2 > cap:
                        v = (v[0] * (cap / n2), v[1] * (cap / n2))
                    pose = (pa[0] + v[0], pa[1] + v[1])
                else:
                    # single neighbour or a fist at the clip end: keep the
                    # fist shape (follows the body wrist, no shape drift)
                    pose = pa
            else:
                b = int(next_idx[0])
                pose = (detected_rel2d[b], detected_world[b])
            pred_cache[t] = pose
            return pose

        last_good = None
        last_disp = None
        gap = 0
        for t in range(n_frames):
            if detected[t]:
                score[t] = float(recs[t]["score"])
                new_pose = (detected_rel2d[t], detected_world[t])
                if last_disp is None or gap == 0:
                    disp = new_pose
                    st = STATE_TRACKED
                    w = 1.0
                else:
                    # return after a gap: blend from the predicted pose at t-1
                    a = min(1.0, 1.0 / float(blend_frames))
                    disp = ((1 - a) * last_disp[0] + a * new_pose[0],
                            (1 - a) * last_disp[1] + a * new_pose[1])
                    st = STATE_BLEND
                    w = a
                last_good = new_pose
                gap = 0
                fist_out[t] = fist_detected[t]
            else:
                gap += 1
                pi = det_ts[det_ts < t]
                ni = det_ts[det_ts > t]
                fist_near = bool((len(pi) and fist_detected[int(pi[-1])])
                                 or (len(ni) and fist_detected[int(ni[0])]))
                target = _fallback_pose(t, fist_near and last_good is not None)
                if last_good is not None and gap <= predict_frames:
                    disp = predict_at(t)
                    st = STATE_PREDICTED
                    w = max(0.3, 1.0 - 0.07 * gap)
                    fist_out[t] = fist_near
                elif last_good is not None and gap <= predict_frames + fade_frames:
                    k = gap - predict_frames
                    a = k / float(fade_frames)
                    base = predict_at(t)
                    disp = ((1 - a) * base[0] + a * target[0],
                            (1 - a) * base[1] + a * target[1])
                    st = STATE_FADED
                    w = max(0.0, 1.0 - a)
                    fist_out[t] = fist_near
                else:
                    disp = _fallback_pose(t)
                    st = STATE_RELAXED
                    w = 0.0
                    fist_out[t] = False
            last_disp = disp
            state[t] = st
            weight[t] = w
            if st != STATE_RELAXED:
                pts2d[t] = wrist2d[t] + disp[0]
                world_rel[t] = disp[1]
            else:
                world_rel[t] = disp[1]
        n_det = int(detected.sum())
        out_frames = int(np.isin(state, (STATE_TRACKED, STATE_PREDICTED, STATE_BLEND)).sum())
        st_counts = {STATE_NAMES[k]: int((state == k).sum()) for k in range(len(STATE_NAMES))}
        sc_det = score_raw[detected]
        report_by_side[side] = {
            "detected_frames": n_det,
            "detection_rate": float(n_det / max(n_frames, 1)),
            "tracked_output_frames": out_frames,
            "tracked_output_rate": float(out_frames / max(n_frames, 1)),
            "states": st_counts,
            "mean_score": float(np.mean(sc_det)) if len(sc_det) else None,
            "min_score": float(np.min(sc_det)) if len(sc_det) else None,
            "p05_score": float(np.percentile(sc_det, 5)) if len(sc_det) else None,
            "handedness_labels": labels,
            "handedness_label_mismatch": int(label_mismatch),
            "hand_size_px": float(hand_size_full),
            "wrong_wrist_rejected": int(wrong_wrist),
            "fist_detected_frames": int(fist_detected.sum()),
            "fist_output_frames": int(fist_out.sum()),
        }
        result[side] = {
            "state": state, "detected": detected, "score": score,
            "score_detected": score_raw, "pts2d": pts2d, "world_rel": world_rel,
            "weight": weight, "fist": fist_out, "fist_detected": fist_detected,
        }
    report = {
        "backend": cfg.get("tracking", {}).get("hands", {}).get("backend", "mediapipe"),
        "mode": cfg.get("tracking", {}).get("hands", {}).get("mode", "per_hand_video"),
        "l": report_by_side["l"], "r": report_by_side["r"],
        "l_det_rate": report_by_side["l"]["detection_rate"],
        "r_det_rate": report_by_side["r"]["detection_rate"],
        "l_mean_score": report_by_side["l"]["mean_score"],
        "r_mean_score": report_by_side["r"]["mean_score"],
        "state_names": list(STATE_NAMES),
        "hand_swaps_corrected": int(hand_swaps_corrected),
    }
    return {"l": result["l"], "r": result["r"], "report": report,
            "state_names": list(STATE_NAMES)}
