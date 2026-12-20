"""Head/face tracking (MediaPipe FaceLandmarker on full-resolution head crops).

Gives per-frame head orientation (facial transformation matrix, converted to
world axes), 52 blendshape weights and 478 face landmarks.  Blendshape weights
are written as separate .face.json / .face.csv files next to the BVH (BVH has
no blendshape channels).  The face is gated by crop detection confidence
(MediaPipe thresholds) and yaw/pitch limits from config.yaml; hidden faces
hold the head rotation for a short gap, turned-away faces hold the rotation
and fade the expression, hidden faces hold then fade the expression.  All
state changes are reported so the GUI/CLI can say when the face was hidden.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..errors import MissingModelError
from .crops import head_crop_spec, square_crop

FACE_STATE_RELAXED = 0
FACE_STATE_TRACKED = 1
FACE_STATE_HELD = 2
FACE_STATE_TURNED_AWAY = 3
FACE_STATE_FADED = 4
FACE_STATE_NAMES = ("relaxed", "tracked", "held", "turned_away", "faded")

# MediaPipe FaceLandmarker's 52 blendshape categories (order used in exports)
BLENDSHAPE_NAMES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)


class FaceTracker:
    """Runs MediaPipe FaceLandmarker on full-resolution head crops."""

    def __init__(self, cfg: dict, *, threads: int = 4):
        fcfg = (cfg.get("tracking") or {}).get("face") or {}
        self.cfg = fcfg
        self.threads = int(threads)
        self.min_conf = float(fcfg.get("min_confidence", 0.5))
        self.time_s = 0.0
        self.calls = 0
        self.frames = 0
        self._last_ts = -1
        from ..config import resolve
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

        model_path = Path(resolve(cfg, fcfg.get("model", "models/face_landmarker.task")))
        if not model_path.is_file():
            raise MissingModelError(
                f"Face model not found: '{model_path}'. "
                "Run: python scripts/download_models.py --only face")
        self._mp = mp
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path),
                                     cpu_num_threads=self.threads),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=self.min_conf,
            min_face_presence_confidence=self.min_conf,
            min_tracking_confidence=self.min_conf,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def _next_ts(self, timestamp: float) -> int:
        ts = max(int(round(timestamp * 1000.0)), self._last_ts + 1)
        self._last_ts = ts
        return ts

    def detect(self, full_bgr: np.ndarray, kp_full: np.ndarray, conf: np.ndarray,
               timestamp: float) -> dict | None:
        """One frame: crop the head from full-res and detect the face."""
        fcfg = self.cfg
        spec = head_crop_spec(kp_full, conf, fcfg)
        if spec is None:
            return None
        self.frames += 1
        crop = square_crop(full_bgr, spec["cx"], spec["cy"], spec["crop_side"])
        t0 = time.perf_counter()
        self.calls += 1
        try:
            rgb = np.ascontiguousarray(crop.image[:, :, ::-1])
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect_for_video(img, self._next_ts(timestamp))
        finally:
            self.time_s += time.perf_counter() - t0
        if not res.face_landmarks:
            return None
        matrix = None
        if getattr(res, "facial_transformation_matrixes", None):
            matrix = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64).reshape(4, 4)
        bs = np.zeros(len(BLENDSHAPE_NAMES), dtype=np.float64)
        names = list(BLENDSHAPE_NAMES)
        if getattr(res, "face_blendshapes", None) and res.face_blendshapes:
            cats = res.face_blendshapes[0]
            got = {str(c.category_name): float(c.score) for c in cats}
            if len(got) and set(got) != set(names):
                # keep the model's own category order if it differs
                names = [str(c.category_name) for c in cats]
            for k, c in enumerate(cats):
                if k < len(bs):
                    bs[k] = float(c.score)
                else:
                    bs[k] = float(c.score)
            if len(cats) > len(bs):
                bs = np.array([float(c.score) for c in cats], dtype=np.float64)
        h, w = full_bgr.shape[:2]
        ch, cw = crop.image.shape[:2]
        pts = crop.to_full(np.array([(lm.x, lm.y) for lm in res.face_landmarks[0]], dtype=np.float64))
        return {
            "matrix": matrix, "blendshapes": bs, "blendshape_names": names,
            "pts_full": pts, "crop_box": [float(crop.origin[0]), float(crop.origin[1]),
                                          float(crop.side)],
            "score": 1.0,   # FaceLandmarker exposes no per-face score; gating is the model threshold
        }

    def close(self) -> None:
        self._landmarker = None


def _axis_convert_matrix(R_cam: np.ndarray, world_axes) -> np.ndarray:
    """Camera-space rotation -> world axes: D @ R @ D, D = diag(sign per axis)."""
    perm = [abs(int(a)) for a in world_axes]
    signs = np.array([-1.0 if int(a) < 0 else 1.0 for a in world_axes])
    R = np.asarray(R_cam, dtype=np.float64)[np.ix_(perm, perm)]
    return signs[:, None] * R * signs[None, :]


def _yaw_pitch_deg(R_world: np.ndarray) -> tuple[float, float, float]:
    """Head yaw/pitch/roll in degrees from the world rotation (face forward
    axis +Z at rest; yaw right-positive, pitch up-positive)."""
    fwd = R_world[:, 2]
    yaw = float(np.degrees(np.arctan2(fwd[0], fwd[2])))
    pitch = float(np.degrees(np.arcsin(np.clip(fwd[1], -1.0, 1.0))))
    right = R_world[:, 0]
    roll = float(np.degrees(np.arctan2(right[1], right[0])))
    return yaw, pitch, roll


def _cap_quat_steps(q: np.ndarray, max_step_deg: float) -> np.ndarray:
    from ..skeleton.smoothing import align_sign, slerp

    q = align_sign(q, 0).copy()
    T = len(q)
    if T < 2:
        return q
    lim = np.radians(max_step_deg)
    for _ in range(2):
        for t in range(1, T):
            dot = float(np.clip(abs(np.dot(q[t], q[t - 1])), 0.0, 1.0))
            ang = 2.0 * np.arccos(dot)
            if ang > lim:
                q[t] = slerp(q[t - 1], q[t], lim / ang)
        for t in range(T - 2, -1, -1):
            dot = float(np.clip(abs(np.dot(q[t], q[t + 1])), 0.0, 1.0))
            ang = 2.0 * np.arccos(dot)
            if ang > lim:
                q[t] = slerp(q[t + 1], q[t], lim / ang)
    return q


def postprocess_face(raw: list[dict | None], n_frames: int, cfg: dict, fps: float) -> dict:
    """Gate/hold/fade the face stream and smooth the head rotation in
    quaternion space.  Returns arrays + a JSON-safe report."""
    fcfg = (cfg.get("tracking") or {}).get("face") or {}
    hold_frames = int(fcfg.get("hold_frames", 8))
    fade_frames = max(int(fcfg.get("fade_frames", 6)), 1)
    max_yaw = float(fcfg.get("max_yaw_deg", 60.0))
    max_pitch = float(fcfg.get("max_pitch_deg", 40.0))
    world_axes = tuple(int(a) for a in cfg.get("skeleton", {}).get("world_axes", (0, -1, -2)))
    out_size = cfg.get("_out_size") or (0, 0)
    full_size = cfg.get("_full_size") or (0, 0)
    if out_size[0] and full_size[0]:
        sx, sy = out_size[0] / max(full_size[0], 1), out_size[1] / max(full_size[1], 1)
    else:
        sx = sy = 1.0
    names = list(BLENDSHAPE_NAMES)
    nb = len(names)
    rotation = np.tile(np.eye(3), (n_frames, 1, 1))
    weight = np.zeros(n_frames, dtype=np.float64)
    state = np.zeros(n_frames, dtype=np.int8)
    yaw = np.zeros(n_frames)
    pitch = np.zeros(n_frames)
    roll = np.zeros(n_frames)
    bs = np.zeros((n_frames, nb), dtype=np.float64)
    detected = np.zeros(n_frames, dtype=bool)
    valid = np.zeros(n_frames, dtype=bool)
    turned = np.zeros(n_frames, dtype=bool)
    pts2d = np.zeros((n_frames, 478, 2), dtype=np.float64)
    last_R = None
    last_bs = None
    last_ypr = (0.0, 0.0, 0.0)
    last_weight = 0.0
    hidden_gap = 0
    turned_gap = 0
    detected_frames = turned_away_frames = hidden_frames = 0
    for t in range(n_frames):
        rec = raw[t] if t < len(raw) else None
        if rec is not None and rec.get("pts_full") is not None:
            p = np.asarray(rec["pts_full"], dtype=np.float64)
            if p.shape == (478, 2):
                pts2d[t] = p * np.array([sx, sy])
        if rec is not None and rec.get("matrix") is not None:
            detected_frames += 1
            detected[t] = True
            R_cam = np.asarray(rec["matrix"], dtype=np.float64)[:3, :3]
            R_w = _axis_convert_matrix(R_cam, world_axes)
            # orthonormalise
            u, _, vt = np.linalg.svd(R_w)
            R_w = u @ vt
            if np.linalg.det(R_w) < 0:
                u[:, -1] *= -1
                R_w = u @ vt
            y, p, r = _yaw_pitch_deg(R_w)
            if abs(y) > max_yaw or abs(p) > max_pitch:
                turned[t] = True
                turned_away_frames += 1
                turned_gap += 1
                hidden_gap = 0
                if last_R is not None and last_weight > 0.0:
                    rotation[t] = last_R
                    weight[t] = last_weight
                    a = max(0.0, 1.0 - turned_gap / float(fade_frames))
                    bs[t] = last_bs * a
                    state[t] = FACE_STATE_TURNED_AWAY
                else:
                    weight[t] = 0.0
                    state[t] = FACE_STATE_TURNED_AWAY
                last_weight = weight[t]
                yaw[t], pitch[t], roll[t] = y, p, r
                continue
            # valid tracked frame
            valid[t] = True
            detected[t] = True
            hidden_gap = turned_gap = 0
            rotation[t] = R_w
            weight[t] = 1.0
            state[t] = FACE_STATE_TRACKED
            yaw[t], pitch[t], roll[t] = y, p, r
            names_rec = rec.get("blendshape_names")
            b = np.asarray(rec.get("blendshapes", np.zeros(nb)), dtype=np.float64)
            if names_rec and list(names_rec) != names and len(names_rec) == len(b):
                # model order differs: reorder by name
                want = {n: i for i, n in enumerate(names)}
                bb = np.zeros(nb)
                for k, nm in enumerate(names_rec):
                    if nm in want and k < len(b):
                        bb[want[nm]] = b[k]
                b = bb
            bs[t] = b[:nb] if len(b) >= nb else np.pad(b, (0, nb - len(b)))
            last_R, last_bs, last_ypr = R_w, bs[t].copy(), (y, p, r)
            last_weight = 1.0
            continue
        # no face detected
        hidden_frames += 1
        hidden_gap += 1
        turned_gap = 0
        if last_R is not None:
            rotation[t] = last_R
            yaw[t], pitch[t], roll[t] = last_ypr
            if hidden_gap <= hold_frames:
                weight[t] = 1.0
                bs[t] = last_bs
                state[t] = FACE_STATE_HELD
            elif hidden_gap <= hold_frames + fade_frames:
                a = 1.0 - (hidden_gap - hold_frames) / float(fade_frames)
                weight[t] = max(0.0, a)
                bs[t] = last_bs * max(0.0, a)
                state[t] = FACE_STATE_FADED
            else:
                weight[t] = 0.0
                bs[t] = 0.0
                state[t] = FACE_STATE_RELAXED
        else:
            state[t] = FACE_STATE_RELAXED
        last_weight = weight[t]
    # smooth the head rotation in quaternion space (savgol + step cap)
    from ..skeleton.smoothing import matrix_from_quat, quat_from_matrix, savgol_quat

    scfg = fcfg.get("smooth", {}) or {}
    win = int(scfg.get("window", 5))
    poly = int(scfg.get("polyorder", 2))
    max_step = float(scfg.get("max_step_deg", 45.0))
    q = quat_from_matrix(rotation)
    if win >= 3 and n_frames >= 3:
        q = savgol_quat(q, window=win, polyorder=poly)
    q = _cap_quat_steps(q, max_step)
    rotation_s = matrix_from_quat(q)
    n_det = int(detected.sum())
    n_valid = int(valid.sum())
    report = {
        "enabled": True,
        "frames": int(n_frames),
        "detected_frames": n_det,
        "detection_rate": float(n_det / max(n_frames, 1)),
        "valid_frames": n_valid,
        "valid_rate": float(n_valid / max(n_frames, 1)),
        "turned_away_frames": int(turned_away_frames),
        "hidden_frames": int(hidden_frames),
        "no_face_frames": int(hidden_frames),
        "states": {FACE_STATE_NAMES[k]: int((state == k).sum()) for k in range(len(FACE_STATE_NAMES))},
        "max_yaw_deg": float(np.max(np.abs(yaw))) if n_frames else 0.0,
        "max_pitch_deg": float(np.max(np.abs(pitch))) if n_frames else 0.0,
        "max_yaw_valid_deg": float(np.max(np.abs(yaw[valid]))) if n_valid else 0.0,
        "max_pitch_valid_deg": float(np.max(np.abs(pitch[valid]))) if n_valid else 0.0,
        "blendshape_names": names,
    }
    return {
        "rotation": rotation_s, "weight": weight, "state": state,
        "yaw": yaw, "pitch": pitch, "roll": roll, "blendshapes": bs,
        "blendshape_names": names, "detected": detected, "valid": valid,
        "turned": turned, "pts2d": pts2d, "report": report,
    }


def write_face_files(out_bvh: str | Path, face: dict, fps: float) -> list[str]:
    """Write <bvh stem>.face.json and .face.csv next to the BVH.  BVH cannot
    hold blendshape weights, so expression curves live in these side files."""
    import json
    from pathlib import Path

    out = Path(out_bvh)
    base = out.with_suffix("")
    names = list(face.get("blendshape_names") or BLENDSHAPE_NAMES)
    bs = np.asarray(face.get("blendshapes"), dtype=np.float64)
    state = face.get("state")
    yaw = face.get("yaw")
    pitch = face.get("pitch")
    T = int(bs.shape[0]) if bs.ndim == 2 else 0
    def _list(a):
        return [] if a is None else list(a)

    payload = {
        "format": "light_mocap_face_blendshapes_v1",
        "fps": float(fps),
        "n_frames": T,
        "blendshape_names": names,
        "states": [FACE_STATE_NAMES[int(s)] for s in _list(state)],
        "yaw_deg": [float(v) for v in _list(yaw)],
        "pitch_deg": [float(v) for v in _list(pitch)],
        "blendshapes": [[round(float(v), 5) for v in row] for row in bs] if T else [],
        "report": {k: v for k, v in (face.get("report") or {}).items() if k != "blendshape_names"},
    }
    jpath = base.with_suffix(".face.json")
    jpath.write_text(json.dumps(payload), encoding="utf-8")
    cpath = base.with_suffix(".face.csv")
    with open(cpath, "w", encoding="utf-8", newline="") as fh:
        fh.write("frame,time," + ",".join(names) + "\n")
        for t in range(T):
            row = [str(t), f"{t / max(fps, 1e-6):.4f}"] + [f"{float(v):.5f}" for v in bs[t]]
            fh.write(",".join(row) + "\n")
    return [str(jpath), str(cpath)]
