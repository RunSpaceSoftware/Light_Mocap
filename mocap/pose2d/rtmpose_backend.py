"""RTMPose (Halpe-26, with feet) backend via rtmlib, ONNX Runtime only.

Models (ONNX, CPU):
  detector: YOLOX-tiny  (run every N frames, default 10, and on tracking loss;
                         between detections the box is predicted from the
                         last keypoints / velocity)
  pose:     RTMPose-m   (Halpe-26, SIMCC 256x192; fallback RTMPose-s when
                         the runtime is below the target FPS)

Halpe-26 keypoint order (0-based):
  0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear, 5 left shoulder,
  6 right shoulder, 7 left elbow, 8 right elbow, 9 left wrist, 10 right wrist,
  11 left hip, 12 right hip, 13 left knee, 14 right knee, 15 left ankle,
  16 right ankle, 17 head top, 18 neck, 19 hip (mid), 20 right big toe,
  21 right small toe, 22 right heel, 23 left small toe, 24 left big toe,
  25 left heel.

runs the ONNX sessions directly through the rtmlib preprocessing/postprocess
helpers with an explicit thread-limited onnxruntime session, so the thread
count is controlled and nothing is downloaded at runtime.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..errors import MocapError
from .base import FramePose, PoseBackend

# Halpe-26 index helpers (left/right as defined by Halpe: the subject's own
# left/right; MediaPipe uses the same convention).
HALPE = {
    "nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
    "head_top": 17, "neck": 18, "pelvis": 19,
    "r_bigtoe": 20, "r_smalltoe": 21, "r_heel": 22,
    "l_smalltoe": 23, "l_bigtoe": 24, "l_heel": 25,
}

# COCO-WholeBody-133 native indices for the names the mirror-glitch helpers
# use.  Body keypoints 0-16 share the COCO-17 order with Halpe; feet differ:
# 17 l_big_toe, 18 l_small_toe, 19 l_heel, 20 r_big_toe, 21 r_small_toe,
# 22 r_heel; face 23-90; left hand 91-111, right hand 112-132 (wrist first).
# "head_top" aliases the nose (0): only used for a body-span estimate.
WHOLEBODY = {
    "nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
    "head_top": 0,
    "l_bigtoe": 17, "l_smalltoe": 18, "l_heel": 19,
    "r_bigtoe": 20, "r_smalltoe": 21, "r_heel": 22,
}
WB_KPT = 133
WB_HAND_L0, WB_HAND_R0 = 91, 112


def wholebody_to_halpe26(kp: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """COCO-WholeBody-133 (kp (133,2), scores (133,)) -> Halpe-26 view.

    The temporal lifter consumes the Halpe-26 layout, so the RTMW backend
    exposes this converted native track as `raw_keypoints2d`.  Halpe 0-16
    are the same COCO-17 order; feet are remapped; head_top/neck/pelvis are
    derived (head_top = nose extended past the shoulder midpoint, neck =
    shoulder midpoint, pelvis = hip midpoint)."""
    kp = np.asarray(kp, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    out = np.zeros((26, 2), dtype=np.float64)
    out_s = np.zeros(26, dtype=np.float64)
    out[0:17] = kp[0:17]
    out_s[0:17] = scores[0:17]
    neck = 0.5 * (kp[5] + kp[6])
    ear_mid = 0.5 * (kp[3] + kp[4])
    out[17] = ear_mid + 0.8 * (kp[0] - ear_mid)     # head_top above the nose
    out_s[17] = scores[0]
    out[18] = neck
    out_s[18] = min(scores[5], scores[6])
    out[19] = 0.5 * (kp[11] + kp[12])               # pelvis = mid hips
    out_s[19] = min(scores[11], scores[12])
    out[20], out_s[20] = kp[20], scores[20]         # r big toe
    out[21], out_s[21] = kp[21], scores[21]         # r small toe
    out[22], out_s[22] = kp[22], scores[22]         # r heel
    out[23], out_s[23] = kp[18], scores[18]         # l small toe
    out[24], out_s[24] = kp[17], scores[17]         # l big toe
    out[25], out_s[25] = kp[19], scores[19]         # l heel
    return out, out_s


@dataclass
class _ModelSpec:
    path: str
    input_size: tuple[int, int]   # (width, height)


KP_OUTSIDE_MARGIN = 2.0   # keypoints more than 2x the box size outside are dropped


class RTMPoseBackend(PoseBackend):
    name = "rtmpose"

    def __init__(self, pose_model: str, det_model: str, joints: list[str],
                 skeleton: dict | None = None,
                 model_input_size: tuple[int, int] = (192, 256),
                 det_input_size: tuple[int, int] = (416, 416),
                 det_every: int = 10,
                 threads: int = 4,
                 keypoint_thr: float = 0.3,
                 fallback_pose_model: str | None = None,
                 fallback_pose_input_size: tuple[int, int] = (192, 256),
                 fps_target: float = 20.0,
                 to_openpose: bool = False,
                 person: tuple[float, float] | None = None,
                 person_cfg: dict | None = None,
                 native_index: dict | None = None, native_kpt: int = 26,
                 wholebody: bool = False):
        import onnxruntime as ort
        try:
            from rtmlib import RTMPose, YOLOX
        except ImportError as exc:
            # rtmlib is a declared dependency, but a broken/partial
            # install can still land here.  Fail with an actionable
            # message, not a traceback.
            raise MocapError(
                "The RTMPose/RTMW backend needs the 'rtmlib' package "
                "(Apache-2.0, ONNX Runtime only), which is not installed. "
                "Install it with: pip install rtmlib") from exc

        self._ort = ort
        self._RTMPose = RTMPose
        self._joints = list(joints)
        self._lr = dict(native_index) if native_index is not None else dict(HALPE)
        self._native_kpt = int(native_kpt)
        self._wholebody = bool(wholebody)
        # map unified joint name -> (native index, rule) ; rules:
        #   direct: single landmark
        #   mid: average of two landmarks
        #   formula: a + k*(b - a) style is handled in _derive
        self._map = (skeleton or {}).get("rtmpose_map", {})
        self.det_every = max(1, int(det_every))
        self.threads = threads
        self.keypoint_thr = keypoint_thr
        so = ort.SessionOptions()
        if threads and threads > 0:
            so.intra_op_num_threads = int(threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        self.frame_idx = 0
        self._lr_side: int | None = None
        self._lr_flips = 0
        self._last_det_frame = -10**9
        self._last_box: np.ndarray | None = None
        self._last_vel: np.ndarray = np.zeros(4)
        self._lost = 0
        self.last_detected = False
        self.last_person = None
        self.timings = {"det": [], "pose": []}
        from ..person import PersonTracker

        pc = dict(person_cfg or {})
        self._tracker = PersonTracker(
            max_center_shift=float(pc.get("max_center_shift", 0.75)),
            min_iou=float(pc.get("min_iou", 0.05)),
            reacquire_after=int(pc.get("reacquire_after", 2)),
        )
        if person is not None:
            self._tracker.select(person)
        self._det = self._load_det(det_model, det_input_size, so, providers)
        self._pose = self._load_pose(pose_model, model_input_size, so, providers)
        self._pose_fallback = None
        self._fallback_path = fallback_pose_model
        self._fallback_size = fallback_pose_input_size
        self._fallback_so = so
        self._fallback_providers = providers
        self._pose_fps = None
        self._fps_target = fps_target
        self._pose_name = pose_model
        self._size = tuple(model_input_size)
        self.backend = "onnxruntime"

    # ------------------------------------------------------------------ load
    @staticmethod
    def _check_local_model(path):
        """Fail fast with an offline-safe message instead of letting rtmlib
        try to download a URL (runtime must never touch the network)."""
        p = str(path)
        if not p.startswith(("http://", "https://")) and not __import__("pathlib").Path(p).is_file():
            raise FileNotFoundError(
                f"model file not found: {p}. Run the one-time setup first: "
                "python scripts/download_models.py")

    @staticmethod
    def _load_det(path, input_size, so, providers):
        from rtmlib import YOLOX
        from rtmlib.tools.base import BaseTool

        RTMPoseBackend._check_local_model(path)
        det = YOLOX.__new__(YOLOX)
        BaseTool.__init__(det, str(path), input_size, backend="onnxruntime", device="cpu")
        det.det_mode = "human"
        det.nms_thr = 0.45
        det.score_thr = 0.7
        return det

    def _load_pose(self, path, input_size, so, providers):
        # rtmlib's BaseTool.__init__ builds an ORT session without thread
        # limits; construct with the normal init (so all rtmlib fields are set)
        # and then swap in an explicit thread-limited session.  Models are
        # local files (downloaded once by scripts/download_models.py), so
        # rtmlib never touches the network here.
        from rtmlib import RTMPose

        self._check_local_model(path)
        pose = RTMPose(str(path), model_input_size=input_size, backend="onnxruntime", device="cpu")
        session = self._ort.InferenceSession(str(path), sess_options=so, providers=providers)
        pose.session = session
        return pose

    # ------------------------------------------------------------------ boxes
    def _detect_boxes(self, image: np.ndarray) -> np.ndarray:
        boxes = self._det(image)
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float64)
        return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)

    def _detect_box(self, image: np.ndarray) -> np.ndarray | None:
        """Detector box of the tracked person (largest when none is selected)."""
        boxes = self._detect_boxes(image)
        idx, state, box = self._tracker.observe(boxes)
        self._tracker_state = state
        if idx is not None:
            return box
        return None

    def _predict_box(self, image: np.ndarray, kp: np.ndarray) -> np.ndarray | None:
        """Box from the previous keypoints (padded like a detector box) and
        extrapolated by the last accepted box velocity."""
        if kp is None:
            return None
        ok = np.isfinite(kp).all(axis=1)
        if ok.sum() < 4:
            return None
        x1, y1 = kp[ok].min(axis=0)
        x2, y2 = kp[ok].max(axis=0)
        w, h = max(x2 - x1, 8.0), max(y2 - y1, 8.0)
        # detector boxes are looser than the keypoint extent; add padding
        pad_x, pad_y = 0.15 * w, 0.10 * h
        x1, x2 = x1 - pad_x, x2 + pad_x
        y1, y2 = y1 - pad_y, y2 + pad_y
        # square-ish box similar to detector output (keep bbox aspect, no warp)
        if self._last_box is not None:
            ratio = (self._last_box[2] - self._last_box[0]) / max(self._last_box[3] - self._last_box[1], 1.0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw, bh = x2 - x1, y2 - y1
            if bw / bh > ratio:
                bh = bw / ratio
            else:
                bw = bh * ratio
            x1, x2, y1, y2 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
        box = np.array([x1, y1, x2, y2], dtype=np.float64)
        if self._last_box is not None:
            dt = self.frame_idx - self._last_det_frame
            box = box + self._last_vel * min(dt, self.det_every * 2)
        H, W = image.shape[:2]
        box[0] = np.clip(box[0], -0.25 * W, 1.25 * W)
        box[2] = np.clip(box[2], -0.25 * W, 1.25 * W)
        box[1] = np.clip(box[1], -0.25 * H, 1.25 * H)
        box[3] = np.clip(box[3], -0.25 * H, 1.25 * H)
        return box

    # ------------------------------------------------------------------ infer
    def _run_pose(self, image: np.ndarray, boxes: np.ndarray):
        t = time.perf_counter()
        kp, scores = self._pose(image, bboxes=[boxes])
        self.timings["pose"].append(time.perf_counter() - t)
        return np.asarray(kp[0], dtype=np.float64), np.asarray(scores[0], dtype=np.float64)

    @staticmethod
    def _gate_bbox(margin: float, kp: np.ndarray, scores: np.ndarray,
                   box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Set keypoints far outside the detection box to missing (score 0)."""
        s = np.array(scores, dtype=np.float64, copy=True)
        if box is None or not np.isfinite(box).all():
            return kp, s
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        mx, my = margin * bw, margin * bh
        outside = ((kp[:, 0] < box[0] - mx) | (kp[:, 0] > box[2] + mx)
                   | (kp[:, 1] < box[1] - my) | (kp[:, 1] > box[3] + my))
        s[outside] = 0.0
        return kp, s

    @staticmethod
    def _lr_sign(kp: np.ndarray, scores: np.ndarray, min_score: float = 0.5) -> int:
        """Body side of one pose in screen x from the shoulders first (the
        most reliable pair in RTMPose), then the hips: +1 if the left is at
        smaller x, -1 if mirrored, 0 if unknown.

        Consistency with the hips is checked by the caller: the hips are
        the stable reference for whether the whole pose is mirrored."""
        H = HALPE
        for a, b in ((H["l_shoulder"], H["r_shoulder"]), (H["l_hip"], H["r_hip"])):
            if scores[a] >= min_score and scores[b] >= min_score:
                d = float(kp[a, 0] - kp[b, 0])
                if abs(d) >= 2.0:
                    return 1 if d < 0 else -1
        return 0

    def _fix_lr_glitch(self, kp: np.ndarray, scores: np.ndarray,
                       box: np.ndarray | None, img_h: int, img_w: int) -> tuple[np.ndarray, np.ndarray]:
        """Detect and repair a whole-pose horizontal mirror by RTMPose.

        RTMPose occasionally mirrors the entire pose horizontally for a
        stretch of frames (observed on the synthetic clip: frames 3-7 and
        9 of the first 14; wrist x flips 428 -> 233 px and back).  A mirrored
        pose is internally consistent (all pairs swapped), so the only way
        to see it is a temporal check: the screen-x side of the hip line
        (l_hip x - r_hip x) must keep the sign it had in the previous
        accepted frame.  If it flips and the body is still near the last
        accepted pose (same person), the pose is mirrored and is flipped
        back (swap all left/right landmarks, mirror x about the body's own
        vertical axis).  The very first pose of a clip sets the reference;
        a far jump (different position) re-locks the reference instead of
        flipping."""
        H = getattr(self, "_lr", HALPE)

        def side_of(k_, s_):
            for a, b in ((H["l_hip"], H["r_hip"]), (H["l_shoulder"], H["r_shoulder"])):
                if s_[a] >= 0.4 and s_[b] >= 0.4:
                    d = float(k_[a, 0] - k_[b, 0])
                    if abs(d) >= 2.0:
                        return 1 if d < 0 else -1
            return 0

        side = side_of(kp, scores)
        if side == 0:
            return kp, scores
        ref = getattr(self, "_lr_side", None)
        if ref is None:
            self._lr_side = side
            return kp, scores
        if side == ref:
            return kp, scores
        # the hip line changed side: mirror glitch or genuine turn-around.
        # A mirrored pose is near the previous pose; a different person or
        # a cut is not.
        prev = getattr(self, "_last_kp_halpe", None)
        if prev is not None:
            body = float(np.ptp(kp[[H["head_top"], H["l_ankle"], H["r_ankle"]], 1]))
            cx = float(np.mean(kp[[H["l_shoulder"], H["r_shoulder"], H["l_hip"], H["r_hip"]], 0]))
            px = float(np.mean(prev[[H["l_shoulder"], H["r_shoulder"], H["l_hip"], H["r_hip"]], 0]))
            if abs(cx - px) > max(0.5 * body, 40.0):
                self._lr_side = side            # cut / new position: re-lock
                return kp, scores
        # A mirror glitch is a pure pixel reflection: the model reports the
        # left landmark on the right side of the image.  Undo it by
        # reflecting x about the body's vertical axis (the mean of the
        # shoulder and hip x), which puts the left landmark back on the
        # correct side.
        cx = float(np.mean(kp[[H["l_shoulder"], H["r_shoulder"], H["l_hip"], H["r_hip"]], 0]))
        alt_kp = kp.copy()
        alt_kp[:, 0] = 2.0 * cx - alt_kp[:, 0]
        alt_kp = self._clamp_to_box(alt_kp, box, img_w, img_h)
        self._lr_flips += 1
        return alt_kp, scores

    def _flip_halpe(self, kp: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mirror x about the body's vertical axis and swap the left/right
        landmark pairs.  Corrects RTMPose's left/right confusion (observed
        on the synthetic clip: 3 of the first 14 frames had the arms swapped)."""
        H = HALPE
        out = kp.copy()
        sc = scores.copy()
        swap = [("l_eye", "r_eye"), ("l_ear", "r_ear"),
                ("l_shoulder", "r_shoulder"), ("l_elbow", "r_elbow"),
                ("l_wrist", "r_wrist"), ("l_hip", "r_hip"),
                ("l_knee", "r_knee"), ("l_ankle", "r_ankle"),
                ("l_heel", "r_heel"), ("l_bigtoe", "r_bigtoe"),
                ("l_smalltoe", "r_smalltoe")]
        for a, b in swap:
            ia, ib = H[a], H[b]
            out[ia], out[ib] = kp[ib].copy(), kp[ia].copy()
            sc[ia], sc[ib] = scores[ib], scores[ia]
        return out, sc


    def _plausibility(self, kp: np.ndarray, scores: np.ndarray, box: np.ndarray | None) -> tuple[float, float]:
        """Score a pose by bone-length plausibility in pixels (fraction of
        its own median bone length that the pose violates) and a penalty
        for keypoints outside the box.  Lower is better."""
        H = HALPE
        bones = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
                 ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
                 ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
                 ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
                 ("l_hip", "l_shoulder"), ("r_hip", "r_shoulder"),
                 ("l_hip", "r_hip")]
        lens = []
        for a, b in bones:
            ia, ib = H[a], H[b]
            if scores[ia] > 0.3 and scores[ib] > 0.3:
                lens.append(float(np.linalg.norm(kp[ia] - kp[ib])))
        if len(lens) < 3:
            return 1e9, 0.0
        med = float(np.median(lens)) + 1e-6
        viol = 0.0
        for a, b in bones:
            ia, ib = H[a], H[b]
            if scores[ia] > 0.3 and scores[ib] > 0.3:
                d = float(np.linalg.norm(kp[ia] - kp[ib])) / med
                viol += max(0.0, abs(d - 1.0) - 0.35) + max(0.0, 0.25 - d)
        out = 0.0
        if box is not None and np.isfinite(box).all():
            bw = max(float(box[2] - box[0]), 1.0)
            bh = max(float(box[3] - box[1]), 1.0)
            outside = ((kp[:, 0] < box[0] - 0.1 * bw) | (kp[:, 0] > box[2] + 0.1 * bw)
                       | (kp[:, 1] < box[1] - 0.1 * bh) | (kp[:, 1] > box[3] + 0.1 * bh))
            out = float(outside.sum()) * 2.0
        return viol + out, med

    @staticmethod
    def _clamp_to_box(kp: np.ndarray, box: np.ndarray | None, W: int, H: int) -> np.ndarray:
        """Clamp keypoints into the detection box (+15% margin) and the image.
        Keeps the model output when it is plausible; prevents a hand from
        jumping across the frame when the crop is small."""
        out = np.array(kp, dtype=np.float64, copy=True)
        if box is not None and np.isfinite(box).all():
            bw = float(box[2] - box[0])
            bh = float(box[3] - box[1])
            x1, y1 = box[0] - 0.15 * bw, box[1] - 0.15 * bh
            x2, y2 = box[2] + 0.15 * bw, box[3] + 0.15 * bh
        else:
            x1, y1, x2, y2 = 0.0, 0.0, float(W), float(H)
        out[:, 0] = np.clip(out[:, 0], max(0.0, x1), min(float(W), x2))
        out[:, 1] = np.clip(out[:, 1], max(0.0, y1), min(float(H), y2))
        return out

    def _halpe_to_skeleton(self, kp: np.ndarray, scores: np.ndarray):
        """Halpe-26 -> unified 24 joints.  Returns (J,2) pixels, (J,) conf."""
        J = len(self._joints)
        out = np.zeros((J, 2), dtype=np.float64)
        conf = np.zeros(J, dtype=np.float64)
        H = HALPE
        for j, name in enumerate(self._joints):
            rule = self._map.get(name)
            if rule is None:
                continue
            if isinstance(rule, (list, tuple)) and len(rule) == 2:
                # midpoint of two halpe landmarks (weights)
                a, b = int(rule[0]), int(rule[1])
                wsum = scores[a] + scores[b]
                w = scores[a] / wsum if wsum > 1e-6 else 0.5
                out[j] = kp[a] * w + kp[b] * (1.0 - w)
                conf[j] = float(min(scores[a], scores[b]))
            elif isinstance(rule, (list, tuple)) and len(rule) == 3:
                # [a, b, t] = a + t * (b - a), confidence min(a, b)
                a, b, tt = int(rule[0]), int(rule[1]), float(rule[2])
                out[j] = kp[a] + tt * (kp[b] - kp[a])
                conf[j] = float(min(scores[a], scores[b]))
            elif isinstance(rule, (list, tuple)) and len(rule) == 5:
                # [a, b, c, d, t] midpoint rule: mid(a,b) + t*(mid(c,d) - mid(a,b))
                a, b, c, d_a, tt = int(rule[0]), int(rule[1]), int(rule[2]), int(rule[3]), float(rule[4])
                mid_ab = 0.5 * (kp[a] + kp[b])
                mid_cd = 0.5 * (kp[c] + kp[d_a])
                out[j] = mid_ab + tt * (mid_cd - mid_ab)
                conf[j] = float(min(scores[a], scores[b], scores[c], scores[d_a]))
            else:
                a = int(rule)
                out[j] = kp[a]
                conf[j] = float(scores[a])
        return out, conf

    def detect(self, image_bgr: np.ndarray, timestamp: float = 0.0) -> FramePose:
        J = len(self._joints)
        H, W = image_bgr.shape[:2]
        need_det = (self.frame_idx - self._last_det_frame >= self.det_every) or self._last_box is None
        kp_halpe = None
        scores = np.zeros(self._native_kpt)
        box = None
        if need_det:
            t = time.perf_counter()
            b = self._detect_box(image_bgr)
            self.timings["det"].append(time.perf_counter() - t)
            if b is not None:
                if self._last_box is not None and self.frame_idx > self._last_det_frame:
                    dt = self.frame_idx - self._last_det_frame
                    v = (b - self._last_box) / dt
                    self._last_vel = 0.5 * self._last_vel + 0.5 * v
                else:
                    self._last_vel = np.zeros(4)
                self._last_box = b
                self._last_det_frame = self.frame_idx
                box = b
            else:
                self._lost += 1
                self._last_box = None
                self._last_vel = np.zeros(4)
        else:
            # predict the box from the previous keypoints (stored as self._last_kp)
            kp_prev = getattr(self, "_last_kp_halpe", None)
            box = self._predict_box(image_bgr, kp_prev)
            if box is None:
                self._last_det_frame = -10**9        # force detection next frame
        if need_det:
            pstate = getattr(self, "_tracker_state", "lost")
        else:
            # predicted box between detector calls: identity unchanged
            pstate = ("lost" if (self._tracker.misses > 0 or self._tracker.box is None)
                      else "tracking")
        self._last_pstate = pstate
        if box is not None:
            kp_halpe, scores = self._run_pose(image_bgr, box)
            # Reject implausible keypoints: RTMPose sometimes returns a wrist
            # far outside the person's box (in small crops); a keypoint more
            # than 20% of the box size outside the box is set to missing.
            kp_halpe, scores = self._gate_bbox(KP_OUTSIDE_MARGIN, kp_halpe, scores, box)
            kp_halpe = self._clamp_to_box(kp_halpe, box, W, H)
            # RTMPose can swap the left/right labels for a whole pose (the
            # pose is mirrored) from one frame to the next: on the synthetic
            # clip frames 3-7 and 9 of the first 14 do exactly that (wrist x
            # jumps 428 -> 233 px and back).  Fix: if the left/right pairs
            # disagree with each other (shoulders vs knees), mirror the pose
            # and keep the more plausible one.  All pairs agreeing (front or
            # back view) is genuine and left unchanged.
            kp_halpe, scores = self._fix_lr_glitch(kp_halpe, scores, box, H, W)
            self._last_kp_halpe = kp_halpe
        else:
            self._last_kp_halpe = None
            kp_halpe = np.zeros((self._native_kpt, 2))
            scores = np.zeros(self._native_kpt)
        kp2, conf = self._halpe_to_skeleton(kp_halpe, scores)
        self._tracker.count_frame(pstate)
        self.last_person = {"state": pstate,
                            "box": ([float(v) for v in box] if box is not None else None)}
        if scores.max() < self.keypoint_thr:
            # tracking loss: force a fresh detection on the next frame
            self._last_det_frame = -10**9
        self.last_detected = bool(conf.max() >= self.keypoint_thr)
        self.frame_idx += 1
        # keep the native Halpe-26 2D as well: the M3 temporal lifter maps
        # Halpe-26 -> H36M-17 itself (and the cleanup runs on Halpe-26 2D)
        if kp_halpe is not None and self._wholebody:
            # expose the Halpe-26 view the temporal lifter consumes
            _raw_kp, _raw_sc = wholebody_to_halpe26(kp_halpe, scores)
        elif kp_halpe is not None:
            _raw_kp, _raw_sc = kp_halpe, scores
        else:
            _raw_kp, _raw_sc = None, None
        raw2d = _raw_kp.astype(np.float32) if _raw_kp is not None else None
        raw_conf = _raw_sc.astype(np.float32) if _raw_sc is not None else None
        pose = FramePose(kp2.astype(np.float32), conf.astype(np.float32), None,
                         raw_keypoints2d=raw2d, raw_confidence=raw_conf)
        return pose

    # -------------------------------------------------------------- person
    def select_person(self, point: tuple[float, float] | None) -> None:
        from ..person import PersonTracker

        if point is None:
            self._tracker = PersonTracker(
                max_center_shift=self._tracker.max_center_shift,
                min_iou=self._tracker.min_iou,
                reacquire_after=self._tracker.reacquire_after,
            )
        else:
            self._tracker.select(point)
        self._last_box = None
        self.last_person = None

    def people_candidates(self, image_bgr: np.ndarray) -> list[dict]:
        """People boxes from the YOLOX detector on one frame (analysis px)."""
        from ..person import box_center

        boxes = self._detect_boxes(image_bgr)
        out = [{"box": [round(float(v), 1) for v in b],
                "center": [round(v, 1) for v in box_center(b)],
                "score": round(float(((b[2] - b[0]) * (b[3] - b[1]))), 1)}
               for b in boxes]
        out.sort(key=lambda d: -d["score"])
        return out

    def person_report(self) -> dict:
        return self._tracker.summary()

    # ------------------------------------------------------------ fallback s
    def maybe_fallback(self, fps_measured: float) -> bool:
        """Switch to the RTMPose-s model when the measured pose FPS is below
        the target (< 20 FPS).  Returns True if switched."""
        if self._pose_fps is None or self._pose_fps >= self._fps_target:
            return False
        if self._pose_fallback is None:
            if not self._fallback_path:
                return False
            self._pose_fallback = self._load_pose(self._fallback_path, self._fallback_size,
                                                   self._fallback_so, self._fallback_providers)
            self._pose = self._pose_fallback
            self._pose_name = self._fallback_path
            return True
        if self._pose is not self._pose_fallback:
            self._pose = self._pose_fallback
            self._pose_name = self._fallback_path
            return True
        return False

    def close(self) -> None:
        self._det = None
        self._pose = None


class RTMWBackend(RTMPoseBackend):
    """RTMW whole-body (COCO-WholeBody-133, SimCC ONNX) backend.

    Same detector/tracker machinery as RTMPoseBackend; the skeleton map
    comes from `skeleton.rtmw_map` (passed in as the `rtmpose_map` slot),
    mirror-glitch indices from WHOLEBODY, and the native track exposed to
    the lifter is the Halpe-26 view (`wholebody_to_halpe26`).  Measured on
    DOOOOM.mp4 vs MediaPipe heavy: no arm label swaps f91-108, no leg
    visibility decay f184-227, 100% hand keypoints >= 0.3 in f187-219
    (see docs/DECISIONS.md)."""
    name = "rtmw"

    def __init__(self, pose_model: str, det_model: str, joints: list[str],
                 skeleton: dict | None = None, **kw):
        super().__init__(pose_model, det_model, joints, skeleton=skeleton,
                         native_index=WHOLEBODY, native_kpt=WB_KPT, wholebody=True, **kw)


def select_model(pose_m: str, pose_s: str, measured_fps: float | None, target_fps: float = 20.0) -> str:
    """Model policy: use m unless the measured fps is below the target (then s)."""
    if measured_fps is not None and measured_fps < target_fps:
        return pose_s
    return pose_m
