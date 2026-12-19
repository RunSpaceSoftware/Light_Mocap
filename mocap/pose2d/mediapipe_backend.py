"""MediaPipe Pose backend (MediaPipe Tasks API, PoseLandmarker in VIDEO mode).

MediaPipe 1.x dropped the legacy `mp.solutions` API, so this uses
mediapipe.tasks with the pose_landmarker_*.task model. It is the M1 backend
and feeds the unified skeleton via the mapping table in config.yaml.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import MissingModelError
from .base import FramePose, PoseBackend


class MediaPipeBackend(PoseBackend):
    name = "mediapipe"

    def __init__(self, model_path: str | Path, *, skeleton: dict,
                 min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 use_world_landmarks: bool = True,
                 min_visibility: float = 0.5,
                 num_threads: int = 4):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise MissingModelError(
                f"Model file not found: '{model_path}'. "
                "Run the model setup script first: python scripts/download_models.py"
            )
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            PoseLandmarker,
            PoseLandmarkerOptions,
            RunningMode,
        )

        self._mp = mp
        self._joints = list(skeleton["joints"])
        self._map = skeleton["mediapipe_map"]
        self._use_world = use_world_landmarks
        self._min_vis = min_visibility
        self._last_ts_ms = -1
        self.last_detected = False

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path), cpu_num_threads=num_threads
            ),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)

    # -- mapping -----------------------------------------------------------
    def _build(self, raw_pts: np.ndarray, raw_conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((len(self._joints), raw_pts.shape[1]), dtype=np.float32)
        out_c = np.zeros(len(self._joints), dtype=np.float32)
        for name, spec in self._map.items():
            if name not in self._joints:
                continue  # mapping keys that are not unified joints are ignored
            j = self._joints.index(name)
            idx = [spec] if isinstance(spec, int) else list(spec)
            if name == "pelvis":
                pts, conf = raw_pts[idx].mean(axis=0), raw_conf[idx].mean()
            elif name == "thorax":
                pts, conf = raw_pts[idx].mean(axis=0), raw_conf[idx].mean()
            elif name == "head":
                pts, conf = raw_pts[idx].mean(axis=0), raw_conf[idx].mean()
            elif name == "spine":
                hips = raw_pts[idx[:2]].mean(axis=0)
                sh = raw_pts[idx[2:4]].mean(axis=0)
                pts, conf = hips + 0.25 * (sh - hips), raw_conf[idx].mean()
            elif name == "neck":
                hips = raw_pts[idx[2:4]].mean(axis=0)
                sh = raw_pts[idx[:2]].mean(axis=0)
                pts, conf = sh + 0.25 * (sh - hips), raw_conf[idx].mean()
            else:
                pts, conf = raw_pts[idx[0]], raw_conf[idx[0]]
            out[j] = pts
            out_c[j] = conf
        return out, out_c

    # -- per-frame detection ------------------------------------------------
    def detect(self, image_bgr: np.ndarray, timestamp: float = 0.0) -> FramePose:
        n = len(self._joints)
        ts_ms = max(int(round(timestamp * 1000)), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts_ms)

        self.last_detected = bool(result.pose_landmarks)
        if not self.last_detected:
            return FramePose(
                keypoints2d=np.zeros((n, 2), dtype=np.float32),
                confidence=np.zeros(n, dtype=np.float32),
                keypoints3d=None,
            )

        h, w = image_bgr.shape[:2]
        p2d = np.array([(lm.x * w, lm.y * h) for lm in result.pose_landmarks[0]], dtype=np.float32)
        c2d = np.array(
            [lm.visibility if lm.visibility > 0 else lm.presence for lm in result.pose_landmarks[0]],
            dtype=np.float32,
        )
        kp2d, conf = self._build(p2d, c2d)
        conf[conf < self._min_vis] = 0.0

        kp3d = None
        if self._use_world and result.pose_world_landmarks:
            world = result.pose_world_landmarks[0]
            p3d = np.array([(lm.x, lm.y, lm.z) for lm in world], dtype=np.float32)
            c3d = np.array([lm.visibility for lm in world], dtype=np.float32)
            kp3d, _ = self._build(p3d, c3d)
        return FramePose(keypoints2d=kp2d, confidence=conf, keypoints3d=kp3d)

    def close(self) -> None:
        # MediaPipe's close() joins its worker thread and takes ~1 s; a done
        # backend has nothing more to process, so dropping the reference and
        # letting interpreter exit reap it is enough.
        self._landmarker = None
