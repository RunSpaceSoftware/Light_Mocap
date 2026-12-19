"""Hand / finger tracking from full-resolution body-anchored crops.

Backends (selected by tracking.hands.backend in config.yaml):
  - mediapipe: HandLandmarker (VIDEO mode, 21 2D + 21 world landmarks)
  - rtmpose:   RTMPose hand ONNX through rtmlib (21 2D keypoints, no 3D)

Left/right is ALWAYS the body pose wrist the crop came from; the model's
handedness label is recorded for diagnostics only and never used to assign a
hand.  A square crop is cut from the full-resolution source frame, centred on
the body wrist continuing the forearm, side = crop_scale x estimated hand
length.  When a crop is lost a single larger retry crop is attempted; if the
two hands' detections land on the same hand only the better one is kept.

Temporal post-processing (per hand, after all frames are seen):
  - confidence gate (tracking.hands.min_confidence)
  - gaps up to `hold_frames`: hold the last good pose
  - longer gaps: fade to a relaxed hand over `fade_frames`, then relaxed
  - when tracking returns after a gap: blend in over `blend_frames`
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..errors import MissingModelError
from ..skeleton.hand_model import default_hand_local
from .crops import hand_crop_spec, square_crop

STATE_RELAXED = 0
STATE_TRACKED = 1
STATE_HELD = 2
STATE_BLEND = 3
STATE_FADED = 4
STATE_NAMES = ("relaxed", "tracked", "held", "blend_in", "faded")
HAND_JOINTS = 21


def _axis_convert(points: np.ndarray, world_axes) -> np.ndarray:
    """Camera-space points (..., 3) -> world axes (same rule as the pipeline)."""
    out = np.asarray(points, dtype=np.float64)[..., [abs(int(a)) for a in world_axes]]
    for k, a in enumerate(world_axes):
        if int(a) < 0:
            out[..., k] *= -1.0
    return out


class HandTracker:
    """Runs the hand landmarker on body-anchored full-resolution crops."""

    def __init__(self, cfg: dict, *, threads: int = 4):
        hcfg = (cfg.get("tracking") or {}).get("hands") or {}
        self.cfg = hcfg
        self.threads = int(threads)
        self.backend = str(hcfg.get("backend", "mediapipe"))
        self.min_conf = float(hcfg.get("min_confidence", 0.5))
        self.time_s = 0.0
        self.calls = 0
        self.frames = 0
        self.duplicate_dropped = 0
        self._last_ts = -1
        if self.backend == "mediapipe":
            from ..config import resolve
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

            model_path = Path(resolve(cfg, hcfg.get("model", "models/hand_landmarker.task")))
            if not model_path.is_file():
                raise MissingModelError(
                    f"Hand model not found: '{model_path}'. "
                    "Run: python scripts/download_models.py --only hands")
            self._mp = mp
            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path),
                                         cpu_num_threads=self.threads),
                running_mode=RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=self.min_conf,
                min_hand_presence_confidence=self.min_conf,
                min_tracking_confidence=self.min_conf,
            )
            self._landmarker = HandLandmarker.create_from_options(options)
        elif self.backend == "rtmpose":
            from ..config import resolve
            from rtmlib import RTMPose

            model_path = Path(resolve(cfg, hcfg.get("rtmpose_model", "models/rtmpose_m_hand.onnx")))
            if not model_path.is_file():
                raise MissingModelError(
                    f"RTMPose hand model not found: '{model_path}'. "
                    "Run: python scripts/download_models.py --only hands")
            size = tuple(hcfg.get("rtmpose_input_size", (256, 256)))
            self._rtm = RTMPose(str(model_path), model_input_size=size,
                                backend="onnxruntime", device="cpu")
            self._landmarker = None
        else:
            raise ValueError(f"unknown tracking.hands.backend '{self.backend}' (mediapipe | rtmpose)")

    # ------------------------------------------------------------------ infer
    def _next_ts(self, timestamp: float) -> int:
        ts = max(int(round(timestamp * 1000.0)), self._last_ts + 1)
        self._last_ts = ts
        return ts

    def _detect_mp(self, crop: np.ndarray, timestamp: float) -> dict | None:
        mp = self._mp
        rgb = np.ascontiguousarray(crop[:, :, ::-1])
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(img, self._next_ts(timestamp))
        if not res.hand_landmarks:
            return None
        hl = res.hand_landmarks[0]
        ch, cw = crop.shape[:2]
        pts = np.array([(lm.x * cw, lm.y * ch) for lm in hl], dtype=np.float64)
        world = None
        if getattr(res, "hand_world_landmarks", None):
            world = np.array([(lm.x, lm.y, lm.z) for lm in res.hand_world_landmarks[0]],
                             dtype=np.float64)
        score = 0.5
        label = ""
        if getattr(res, "handedness", None) and res.handedness:
            hd = res.handedness[0][0]
            score = float(hd.score)
            label = str(hd.category_name)
        return {"pts": pts, "world": world, "score": score, "label": label}

    def _detect_rtm(self, crop: np.ndarray) -> dict | None:
        h, w = crop.shape[:2]
        bboxes = np.array([[0, 0, w, h]], dtype=np.float32)
        kps, scs = self._rtm(crop, bboxes=bboxes)
        if not len(kps):
            return None
        pts = np.asarray(kps[0], dtype=np.float64)
        score = float(np.mean(scs[0])) if len(scs) else 0.0
        return {"pts": pts, "world": None, "score": score, "label": "?"}

    def _run_crop(self, crop: SquareCrop, timestamp: float) -> dict | None:
        t0 = time.perf_counter()
        self.calls += 1
        try:
            if self.backend == "mediapipe":
                return self._detect_mp(crop.image, timestamp)
            return self._detect_rtm(crop.image)
        finally:
            self.time_s += time.perf_counter() - t0

    def detect(self, full_bgr: np.ndarray, kp_full: np.ndarray, conf: np.ndarray,
               timestamp: float) -> dict:
        """One frame: return {"l": rec|None, "r": rec|None} from body crops.

        kp_full: (24, 2) body keypoints in FULL-resolution pixels; conf: (24,).
        rec keys: pts_full (21,2), world_cam (21,3)|None, score, hand_size,
        crop_side, crop_box (x0,y0,side), label, redetect (bool).
        """
        hcfg = self.cfg
        self.frames += 1
        out = {"l": None, "r": None}
        redetect_scale = float(hcfg.get("redetect_scale", 1.6))
        for side in ("l", "r"):
            spec = hand_crop_spec(kp_full, conf, side, hcfg)
            if spec is None:
                continue
            crop = square_crop(full_bgr, spec["cx"], spec["cy"], spec["crop_side"])
            hit = self._run_crop(crop, timestamp)
            redetect = False
            if hit is not None and hit["score"] < self.min_conf:
                hit = None
            if hit is None and redetect_scale > 1.0:
                # on loss: one larger crop around the same centre
                crop = square_crop(full_bgr, spec["cx"], spec["cy"],
                                   spec["crop_side"] * redetect_scale)
                hit = self._run_crop(crop, timestamp)
                redetect = True
                if hit is not None and hit["score"] < self.min_conf:
                    hit = None
            if hit is None:
                continue
            # backend landmarks are in crop pixels -> full-res pixels
            p = np.asarray(hit["pts"], dtype=np.float64)
            pts_full = p + np.asarray(crop.origin, dtype=np.float64)
            out[side] = {
                "pts_full": pts_full,
                "world_cam": hit["world"],
                "score": float(hit["score"]),
                "label": hit.get("label", ""),
                "hand_size": float(spec["hand_size"]),
                "crop_side": float(crop.side),
                "crop_box": [float(crop.origin[0]), float(crop.origin[1]), float(crop.side)],
                "redetect": redetect,
            }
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
                else:
                    out["l"] = None
        return out

    def close(self) -> None:
        self._landmarker = None
        self._rtm = None


# ------------------------------------------------------------------ temporal
def _norm_hand_size(records: list[dict | None]) -> float:
    sizes = [r["hand_size"] for r in records if r is not None]
    return float(np.median(sizes)) if sizes else 0.0


def postprocess_hand(raw: list[dict], n_frames: int, cfg: dict, fps: float,
                     out_size: tuple[int, int], full_size: tuple[int, int],
                     body_wrist_out: dict[str, np.ndarray]) -> dict:
    """Temporal gate / hold / blend / fade per hand.

    raw[t] = {"l": rec|None, "r": rec|None} from HandTracker.detect().
    body_wrist_out[side]: (T, 2) body wrist in the pipeline output frame
    (used to anchor 2D poses when held/faded).
    Returns {"l": track, "r": track, "report": {...}} where track has
    state (T,), detected (T,), score (T,), pts2d (T,21,2) in output-frame
    pixels, world_rel (T,21,3) world axes relative to the wrist.
    """
    hcfg = cfg.get("tracking", {}).get("hands", {})
    hold_frames = int(hcfg.get("hold_frames", 8))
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
        relaxed = default_hand_local(side, flex)  # (21,3) local; wrist at 0
        wrist2d = body_wrist_out.get(side)
        if wrist2d is None:
            wrist2d = np.zeros((n_frames, 2))
        hand_size_full = _norm_hand_size(recs)
        # expected physical hand length (wrist -> middle tip, straight chain)
        # from the default rest hand, so 2D-only backend metres stay in scale
        hand_len_m = float(np.linalg.norm(relaxed[9]) + np.linalg.norm(relaxed[10] - relaxed[9])
                           + np.linalg.norm(relaxed[11] - relaxed[10])
                           + np.linalg.norm(relaxed[12] - relaxed[11]))
        scale2d = hand_size_full / hand_len_m if hand_size_full > 1.0 else 60.0
        labels = {}
        label_mismatch = 0
        detected_rel2d = np.zeros((n_frames, HAND_JOINTS, 2), dtype=np.float64)
        detected_world = np.zeros((n_frames, HAND_JOINTS, 3), dtype=np.float64)
        # 2D relaxed pose in the same units as detected_rel2d (pixels)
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
                # 2D-only backend: flat hand in the camera plane (metres)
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
        # per-frame state machine: hold short gaps, fade long ones, blend in
        # when tracking returns
        last_good = None       # (rel2d, world_rel)
        last_disp = None
        gap = 0
        blend_from = None
        blend_step = 0
        for t in range(n_frames):
            r = recs[t]
            if r is not None:
                score[t] = float(r["score"])
                new_pose = (detected_rel2d[t], detected_world[t])
                if last_disp is None or gap == 0:
                    disp = new_pose
                    st = STATE_TRACKED
                    w = 1.0
                    blend_from = None
                    blend_step = 0
                else:
                    if blend_from is None:
                        blend_from = last_disp
                        blend_step = 0
                    blend_step += 1
                    a = min(1.0, blend_step / float(blend_frames))
                    disp = ((1 - a) * blend_from[0] + a * new_pose[0],
                            (1 - a) * blend_from[1] + a * new_pose[1])
                    st = STATE_BLEND if a < 1.0 else STATE_TRACKED
                    w = a
                    if a >= 1.0:
                        blend_from = None
                last_good = new_pose
                gap = 0
            else:
                gap += 1
                blend_from = None
                blend_step = 0
                if last_good is not None and gap <= hold_frames:
                    disp = last_good
                    st = STATE_HELD
                    w = 1.0
                elif last_good is not None and gap <= hold_frames + fade_frames:
                    k = gap - hold_frames
                    a = k / float(fade_frames)
                    disp = ((1 - a) * last_good[0] + a * relaxed_pose[0],
                            (1 - a) * last_good[1] + a * relaxed_pose[1])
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
        out_frames = int(np.isin(state, (STATE_TRACKED, STATE_HELD, STATE_BLEND)).sum())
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
        "l": report_by_side["l"], "r": report_by_side["r"],
        "l_det_rate": report_by_side["l"]["detection_rate"],
        "r_det_rate": report_by_side["r"]["detection_rate"],
        "l_mean_score": report_by_side["l"]["mean_score"],
        "r_mean_score": report_by_side["r"]["mean_score"],
    }
    return {"l": result["l"], "r": result["r"], "report": report,
            "state_names": list(STATE_NAMES)}
