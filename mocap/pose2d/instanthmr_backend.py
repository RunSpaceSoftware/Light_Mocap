"""InstantHMR backend (optional, ONNX Runtime CPU only).

InstantHMR (Naturalpad-studio, code Apache-2.0) regresses MHR pose/shape
from a 288x288 person crop; the shared mhr-body graph turns parameters into
70 MHR joints (metres, camera axes x right / y down / z forward).  Default
weights are `medium-commercial` (trained only on commercially usable
images; SAM License terms pass through for the SAM 3D Body training
labels).  The non-commercial `medium` weights must never be the default.

Person boxes come from the existing YOLOX-tiny detector (rtmlib, already a
dependency) every `det_every` frames, predicted from the last 2D keypoints
in between -- no new dependency.  Preprocessing follows upstream
inference.py: square 1.2x crop, ImageNet normalisation, CLIFF conditioning
[atan((cx-w/2)/f), atan((cy-h/2)/f), size/f] with f = 1.05 * diagonal
unless configured.  joints_2d come back in [-1, 1] crop coordinates.

MHR70 -> unified 24-joint mapping is in MHR_MAP below.  MHR also gives
finger joints; they are NOT used for hands (existing palm-default hand
tracking stays authoritative), only the palm centre (index/pinky knuckle
midpoint) feeds hand_l/hand_r like the MediaPipe map.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..errors import MissingModelError, MocapError
from ..person import PersonTracker, box_center
from .base import FramePose, PoseBackend

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP_EXPAND = 1.2

# unified joint -> MHR70 indices (mean) or special derived (spine/neck/head)
MHR_MAP: dict[str, list[int]] = {
    "pelvis": [9, 10], "l_hip": [9], "r_hip": [10],
    "l_knee": [11], "r_knee": [12], "l_ankle": [13], "r_ankle": [14],
    "l_heel": [17], "r_heel": [20], "l_toe": [15], "r_toe": [18],
    "thorax": [5, 6], "neck": [69], "head": [3, 4], "head_top": [0],
    "l_shoulder": [5], "r_shoulder": [6], "l_elbow": [7], "r_elbow": [8],
    "l_wrist": [62], "r_wrist": [41],
    "hand_l": [49, 61],   # index/pinky knuckle midpoint (palm centre)
    "hand_r": [28, 40],
}


def map_mhr70(pts: np.ndarray, joints: list[str]) -> np.ndarray:
    """(70, D) MHR joints -> (len(joints), D) unified skeleton. Spine is
    derived like the MediaPipe map: hips + 0.25 * (shoulders - hips)."""
    out = np.zeros((len(joints), pts.shape[1]), dtype=np.float32)
    for name, idx in MHR_MAP.items():
        if name in joints:
            out[joints.index(name)] = pts[idx].mean(axis=0)
    if "spine" in joints:
        hips, sh = pts[[9, 10]].mean(0), pts[[5, 6]].mean(0)
        out[joints.index("spine")] = hips + 0.25 * (sh - hips)
    return out


def cliff_vector(box: np.ndarray, h: int, w: int, focal: float) -> np.ndarray:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    size = max(box[2] - box[0], box[3] - box[1])
    return np.array([math.atan((cx - w / 2) / focal),
                     math.atan((cy - h / 2) / focal), size / focal], np.float32)


def crop_square(image_rgb: np.ndarray, box: np.ndarray, size: int = 288):
    """Square 1.2x crop resized to size x size (upstream sampling).
    Returns (crop uint8 HWC, (x1, y1, w, h) pixel square)."""
    import cv2

    x1, y1, x2, y2 = box.astype(np.float64)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * CROP_EXPAND
    ix1, iy1 = math.floor(cx - side / 2), math.floor(cy - side / 2)
    ix2, iy2 = math.ceil(cx - side / 2 + side), math.ceil(cy - side / 2 + side)
    sx, sy = (ix2 - ix1) / size, (iy2 - iy1) / size
    m = np.array([[sx, 0, ix1 + 0.5 * sx - 0.5], [0, sy, iy1 + 0.5 * sy - 0.5]])
    crop = cv2.warpAffine(image_rgb, m, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return crop, (float(ix1), float(iy1), float(ix2 - ix1), float(iy2 - iy1))


def normalise(crop: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        ((crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))


class InstantHMRBackend(PoseBackend):
    name = "instanthmr"

    def __init__(self, model_path, body_path, det_model, *, joints: list[str],
                 det_input_size=(416, 416), det_every: int = 10, threads: int = 4,
                 focal_diag: float = 1.05, person=None, person_cfg: dict | None = None):
        for p in (model_path, body_path, det_model):
            if not Path(p).is_file():
                raise MissingModelError(
                    f"Model file not found: '{p}'. Run: python scripts/download_models.py --only instanthmr")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.log_severity_level = 3
        self._net = ort.InferenceSession(str(model_path), sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self._body = ort.InferenceSession(str(body_path), sess_options=opts,
                                          providers=["CPUExecutionProvider"])
        meta = self._net.get_modelmeta().custom_metadata_map
        self._input_size = int(meta.get("image_size", 288))
        self._joints = list(joints)
        self._det_every = max(1, int(det_every))
        self._focal_diag = float(focal_diag)
        self._frame = 0
        self._last_box: np.ndarray | None = None
        self._last_kp2d: np.ndarray | None = None
        self.last_detected = False
        self.last_person = None
        pc = dict(person_cfg or {})
        self._tracker = PersonTracker(
            max_center_shift=float(pc.get("max_center_shift", 0.75)),
            min_iou=float(pc.get("min_iou", 0.05)),
            reacquire_after=int(pc.get("reacquire_after", 2)))
        if person is not None:
            self.select_person(person)
        try:
            from rtmlib import YOLOX
            from rtmlib.tools.base import BaseTool
        except ImportError as exc:
            raise MocapError("rtmlib is required for the InstantHMR detector (YOLOX)") from exc
        det = YOLOX.__new__(YOLOX)
        BaseTool.__init__(det, str(det_model), tuple(det_input_size),
                          backend="onnxruntime", device="cpu")
        det.det_mode = "human"
        det.nms_thr = 0.45
        det.score_thr = 0.5
        self._det = det

    def _detect_boxes(self, image_bgr):
        boxes = self._det(image_bgr)  # rtmlib YOLOX: (N, 4) boxes, no scores
        if boxes is None or len(boxes) == 0:
            return [], []
        arr = np.asarray(boxes, np.float32).reshape(-1, 4)
        return [b for b in arr], [0.9] * len(arr)

    def _predicted_box(self):
        if self._last_kp2d is None:
            return None
        kp = self._last_kp2d
        x1, y1 = kp.min(0)
        x2, y2 = kp.max(0)
        pad_x, pad_y = 0.15 * (x2 - x1), 0.10 * (y2 - y1)
        return np.array([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], np.float32)

    def detect(self, image_bgr: np.ndarray, timestamp: float = 0.0) -> FramePose:
        n = len(self._joints)
        h, w = image_bgr.shape[:2]
        need_det = (self._frame % self._det_every == 0 or self._last_box is None)
        self._frame += 1
        box, score = None, 0.9
        if need_det:
            boxes, scores = self._detect_boxes(image_bgr)
            idx, state, tbox = self._tracker.observe([tuple(b) for b in boxes])
            self._tracker.count_frame(state)
            if idx is not None:
                box, score = boxes[idx], scores[idx]
                self.last_person = {"state": state, "box": [float(v) for v in tbox]}
            elif boxes:  # lost: largest box, flagged via tracker state
                idx = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
                box, score = boxes[idx], scores[idx]
                self.last_person = {"state": state, "box": [float(v) for v in box]}
            else:
                self.last_person = {"state": state, "box": None}
        else:
            box = self._predicted_box()
            if box is not None:
                self.last_person = {"state": "tracking", "box": [float(v) for v in box]}
        if box is None:
            self.last_detected = False
            self._last_box = None
            return FramePose(np.zeros((n, 2), np.float32), np.zeros(n, np.float32), None)
        self._last_box = box
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        crop, sq = crop_square(rgb, box, self._input_size)
        focal = self._focal_diag * math.hypot(h, w)
        mhr, shape, cam, j2d = self._net.run(
            ["mhr_params", "shape_params", "cam_trans", "joints_2d"],
            {"image": normalise(crop)[None], "cliff_cond": cliff_vector(box, h, w, focal)[None]})
        joints3d = self._body.run(["joints_3d"], {"mhr_params": mhr, "shape_params": shape})[0][0]
        j2d_px = (j2d[0] + 1.0) * 0.5 * np.array(sq[2:], np.float32) + np.array(sq[:2], np.float32)
        kp2d = map_mhr70(j2d_px.astype(np.float32), self._joints)
        kp3d = map_mhr70(joints3d.astype(np.float32), self._joints)
        kp3d = kp3d - kp3d[self._joints.index("pelvis")]  # root-centred, camera axes
        self._last_kp2d = kp2d
        self.last_detected = True
        conf = np.full(n, 0.9 * max(min(score, 1.0), 0.0), np.float32)
        return FramePose(keypoints2d=kp2d, confidence=conf, keypoints3d=kp3d,
                         root_cam=np.asarray(cam[0], np.float32))

    def select_person(self, point) -> None:
        if point is None:
            self._tracker = PersonTracker(self._tracker.max_center_shift,
                                          self._tracker.min_iou, self._tracker.reacquire_after)
        else:
            self._tracker.select(point)
        self.last_person = None

    def people_candidates(self, image_bgr):
        boxes, scores = self._detect_boxes(image_bgr)
        out = [{"box": [round(float(v), 1) for v in b],
                "center": [round(float(c), 1) for c in box_center(tuple(b))],
                "score": round(s, 3)} for b, s in zip(boxes, scores)]
        out.sort(key=lambda d: -((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])))
        return out

    def person_report(self) -> dict:
        return self._tracker.summary()

    def close(self) -> None:
        self._net = self._body = self._det = None
