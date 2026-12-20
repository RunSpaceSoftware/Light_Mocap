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
palm normal).  With the default low score gate (0.25) implausible shapes are
kept but flagged (`plausible: False`, reasons recorded, counter `flagged`);
a detection whose score is below `tracking.hands.min_confidence_validated`
is rejected and counted in `rejected`.  The flag rate is reported.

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
from .crops import hand_crop_spec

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
        self.orient = [float(a) for a in (hcfg.get("orientations") or [0, 90, 180, 270])]
        self.rotate_upright = bool(hcfg.get("rotate_upright", False))
        self.use_predict = bool(hcfg.get("predict_center", False))
        self.max_retry_extra = int(hcfg.get("max_orientation_retries", 0))
        self.redetect_scale = float(hcfg.get("redetect_scale", 1.6))
        self.time_s = 0.0
        self.calls = 0
        self.frames = 0
        self.duplicate_dropped = 0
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
        from rtmlib import RTMPose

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

    def _evaluate(self, hit: dict | None, crop: CropView, hand_size: float) -> dict | None:
        """Score gate + plausibility check of one hit.

        A hit that misses detection gets no score.  A hit whose shape is not
        plausible is rejected unless its score is >= min_confidence_validated
        (then it is kept and flagged, `plausible: False`); the shape check
        therefore replaces the old high score gate."""
        if hit is None:
            return None
        pts_full = crop.to_full(hit["pts"])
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
        return {"pts_full": pts_full, "world_cam": hit.get("world"),
                "score": score, "label": hit.get("label", ""),
                "plausible": bool(ok), "reasons": reasons}

    def _try_orientations(self, full_bgr, cx, cy, side_px, hs, side, timestamp,
                          angles, predicted_center: bool) -> dict | None:
        for k, ang in enumerate(angles):
            if k > self.max_retry_extra:
                break
            crop = CropView(full_bgr, cx, cy, side_px, ang)
            hit = self._run_crop(crop, side, timestamp)
            ev = self._evaluate(hit, crop, hs)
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
            best = self._try_orientations(full_bgr, cx, cy, side_px, hs, side, timestamp,
                                          angles, predicted_center)
            if best is None and predicted_center:
                # second pass with the body-wrist centre
                self.redetects += 1
                best = self._try_orientations(full_bgr, spec["cx"], spec["cy"], side_px, hs,
                                              side, timestamp, angles, False)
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
                     body_wrist_out: dict[str, np.ndarray]) -> dict:
    """Temporal gate / predict / fade / blend per hand (offline: uses both
    past and future frames).

    raw[t] = {"l": rec|None, "r": rec|None} from HandTracker.detect().
    body_wrist_out[side]: (T, 2) body wrist in the pipeline output frame
    (used to anchor 2D poses when predicted/faded).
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
    report_by_side = {}
    result = {}
    for side in ("l", "r"):
        recs = [raw[t].get(side) if t < len(raw) else None for t in range(n_frames)]
        detected = np.array([r is not None for r in recs], dtype=bool)
        score = np.zeros(n_frames, dtype=np.float64)
        score_raw = np.full(n_frames, np.nan, dtype=np.float64)
        pts2d = np.zeros((n_frames, HAND_JOINTS, 2), dtype=np.float64)
        world_rel = np.zeros((n_frames, HAND_JOINTS, 3), dtype=np.float64)
        state = np.zeros(n_frames, dtype=np.int8)
        weight = np.zeros(n_frames, dtype=np.float64)
        relaxed = default_hand_local(side, flex)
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
        for t in range(n_frames):
            r = recs[t]
            if r is None:
                continue
            pfull = np.asarray(r["pts_full"], dtype=np.float64)
            p2d = pfull * np.array([sx, sy])
            detected_rel2d[t] = p2d - wrist2d[t]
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
                if len(prev_idx) > 1:
                    a2 = int(prev_idx[-2])
                    v = ((detected_rel2d[a] - detected_rel2d[a2]) * (t - a) / max(a - a2, 1),
                         (detected_world[a] - detected_world[a2]) * (t - a) / max(a - a2, 1))
                    n2 = float(np.linalg.norm(v[0], axis=1).max())
                    cap = 0.25 * scale2d
                    if n2 > cap:
                        v = (v[0] * (cap / n2), v[1] * (cap / n2))
                    pose = (pa[0] + v[0], pa[1] + v[1])
                else:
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
            else:
                gap += 1
                if last_good is not None and gap <= predict_frames:
                    disp = predict_at(t)
                    st = STATE_PREDICTED
                    w = max(0.3, 1.0 - 0.07 * gap)
                elif last_good is not None and gap <= predict_frames + fade_frames:
                    k = gap - predict_frames
                    a = k / float(fade_frames)
                    base = predict_at(t)
                    disp = ((1 - a) * base[0] + a * relaxed_pose[0],
                            (1 - a) * base[1] + a * relaxed_pose[1])
                    st = STATE_FADED
                    w = max(0.0, 1.0 - a)
                else:
                    disp = relaxed_pose
                    st = STATE_RELAXED
                    w = 0.0
            last_disp = disp
            state[t] = st
            weight[t] = w
            if st != STATE_RELAXED:
                pts2d[t] = wrist2d[t] + disp[0]
                world_rel[t] = disp[1]
            else:
                world_rel[t] = relaxed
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
        }
        result[side] = {
            "state": state, "detected": detected, "score": score,
            "score_detected": score_raw, "pts2d": pts2d, "world_rel": world_rel,
            "weight": weight,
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
    }
    return {"l": result["l"], "r": result["r"], "report": report,
            "state_names": list(STATE_NAMES)}
