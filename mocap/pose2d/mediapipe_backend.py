"""MediaPipe Pose backend (MediaPipe Tasks API, PoseLandmarker in VIDEO mode).

MediaPipe 1.x dropped the legacy `mp.solutions` API, so this uses
mediapipe.tasks with the pose_landmarker_*.task model. It is the M1 backend
and feeds the unified skeleton via the mapping table in config.yaml.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import MissingModelError
from ..person import PersonTracker, box_center, keypoints_box
from .base import FramePose, PoseBackend


class MediaPipeBackend(PoseBackend):
    name = "mediapipe"

    def __init__(self, model_path: str | Path, *, skeleton: dict,
                 min_detection_confidence: float = 0.5,
                 min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 use_world_landmarks: bool = True,
                 min_visibility: float = 0.5,
                 num_threads: int = 4,
                 num_poses: int = 1,
                 person: tuple[float, float] | None = None,
                 person_cfg: dict | None = None,
                 candidate_poses: int = 5):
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
        self._model_path = str(model_path)
        self._num_threads = int(num_threads)
        self._det_conf = min_detection_confidence
        self._pres_conf = min_presence_confidence
        self._trk_conf = min_tracking_confidence
        self._candidate_poses = max(int(candidate_poses), 1)
        self._image_landmarker = None
        pc = dict(person_cfg or {})
        self._tracker = PersonTracker(
            max_center_shift=float(pc.get("max_center_shift", 0.75)),
            min_iou=float(pc.get("min_iou", 0.05)),
            reacquire_after=int(pc.get("reacquire_after", 2)),
        )
        self._num_poses = max(int(num_poses), 1)
        if person is not None:
            self.select_person(person)
            self._num_poses = max(self._num_poses, 3)
        self.last_person = None

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path), cpu_num_threads=num_threads
            ),
            running_mode=RunningMode.VIDEO,
            num_poses=self._num_poses,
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
            elif len(idx) == 2:
                # [a, b] = midpoint (e.g. hand_l = midpoint(index, pinky))
                pts, conf = raw_pts[idx].mean(axis=0), raw_conf[idx].mean()
            else:
                pts, conf = raw_pts[idx[0]], raw_conf[idx[0]]
            out[j] = pts
            out_c[j] = conf
        return out, out_c

    # -- per-frame detection ------------------------------------------------
    def _pose_boxes(self, poses, h: int, w: int) -> list:
        from ..person import keypoints_box as _kbox

        boxes = []
        for pose in poses:
            p2d = np.array([(lm.x * w, lm.y * h) for lm in pose], dtype=np.float32)
            vis = np.array([lm.visibility if lm.visibility > 0 else lm.presence for lm in pose],
                           dtype=np.float32)
            b = _kbox(p2d, vis, 0.2)
            boxes.append(b if b is not None else (0.0, 0.0, 1.0, 1.0))
        return boxes

    def detect(self, image_bgr: np.ndarray, timestamp: float = 0.0) -> FramePose:
        n = len(self._joints)
        ts_ms = max(int(round(timestamp * 1000)), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts_ms)

        poses = list(result.pose_landmarks or [])
        self.last_detected = bool(poses)
        if not self.last_detected:
            _, state, _ = self._tracker.observe([])
            self._tracker.count_frame(state)
            self.last_person = {"state": state, "box": None}
            return FramePose(
                keypoints2d=np.zeros((n, 2), dtype=np.float32),
                confidence=np.zeros(n, dtype=np.float32),
                keypoints3d=None,
            )

        h, w = image_bgr.shape[:2]
        boxes = self._pose_boxes(poses, h, w)
        idx, state, box = self._tracker.observe(boxes)
        self._tracker.count_frame(state)
        if idx is None:
            # lost: fall back to the most prominent pose (largest box), flagged
            idx = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
            self.last_person = {"state": state, "box": [float(v) for v in boxes[idx]]}
        else:
            self.last_person = {"state": state, "box": [float(v) for v in box]}

        p2d = np.array([(lm.x * w, lm.y * h) for lm in poses[idx]], dtype=np.float32)
        c2d = np.array(
            [lm.visibility if lm.visibility > 0 else lm.presence for lm in poses[idx]],
            dtype=np.float32,
        )
        kp2d, conf = self._build(p2d, c2d)
        # Keep the raw visibility: cleanup.conf_gate decides what is missing,
        # and its long-gap rescue needs the true sub-gate values (zeroing here
        # destroyed them; measured harm on DOOOOM knees/ankles f198-221).
        # `min_visibility` is retained as a constructor parameter for config
        # compatibility but no longer gates the returned confidence.

        kp3d = None
        worlds = list(result.pose_world_landmarks or [])
        if self._use_world and len(worlds) > idx:
            world = worlds[idx]
            p3d = np.array([(lm.x, lm.y, lm.z) for lm in world], dtype=np.float32)
            c3d = np.array([lm.visibility for lm in world], dtype=np.float32)
            kp3d, _ = self._build(p3d, c3d)
        return FramePose(keypoints2d=kp2d, confidence=conf, keypoints3d=kp3d)

    # -- person selection ---------------------------------------------------
    def select_person(self, point: tuple[float, float] | None) -> None:
        if point is None:
            self._tracker = PersonTracker(
                max_center_shift=self._tracker.max_center_shift,
                min_iou=self._tracker.min_iou,
                reacquire_after=self._tracker.reacquire_after,
            )
        else:
            self._tracker.select(point)
        self.last_person = None

    def _ensure_image_landmarker(self):
        if self._image_landmarker is None:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

            options = PoseLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=self._model_path, cpu_num_threads=self._num_threads
                ),
                running_mode=RunningMode.IMAGE,
                num_poses=self._candidate_poses,
                min_pose_detection_confidence=self._det_conf,
                min_pose_presence_confidence=self._pres_conf,
                output_segmentation_masks=False,
            )
            self._image_landmarker = PoseLandmarker.create_from_options(options)
        return self._image_landmarker

    def people_candidates(self, image_bgr: np.ndarray) -> list[dict]:
        """People on one frame (IMAGE-mode landmarker, up to `candidate_poses`).

        Returns [{box, center, score}] in analysis-frame pixels, largest first.
        """
        lm = self._ensure_image_landmarker()
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = lm.detect(image)
        h, w = image_bgr.shape[:2]
        out = []
        for pose in (res.pose_landmarks or []):
            p2d = np.array([(l.x * w, l.y * h) for l in pose], dtype=np.float32)
            vis = np.array([l.visibility if l.visibility > 0 else l.presence for l in pose],
                           dtype=np.float32)
            b = keypoints_box(p2d, vis, 0.2)
            if b is None:
                continue
            c = box_center(b)
            out.append({"box": [round(float(v), 1) for v in b],
                        "center": [round(float(c[0]), 1), round(float(c[1]), 1)],
                        "score": round(float(vis.mean()), 3)})
        out.sort(key=lambda d: -((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])))
        return out

    def person_report(self) -> dict:
        return self._tracker.summary()

    def close(self) -> None:
        # MediaPipe's close() joins its worker thread and takes ~1 s; a done
        # backend has nothing more to process, so dropping the reference and
        # letting interpreter exit reap it is enough.
        self._landmarker = None
        self._image_landmarker = None
