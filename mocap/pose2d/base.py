"""Common interface every 2D pose backend implements."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FramePose:
    """One frame of unified-skeleton pose.

    keypoints2d: (J, 2) pixel coordinates (x right, y down) in the frame after
                 video downscaling.
    confidence:  (J,) in [0, 1]; 0 means "missing / not seen".
    keypoints3d: (J, 3) metres, root-centred camera-space estimate, or None.
                 Camera convention: x right, y down, z into the scene.
    raw_keypoints2d: optional (K, 2) native 2D keypoints of the backend
                 BEFORE mapping to the unified skeleton (e.g. Halpe-26 for
                 RTMPose).  Used by the M3 temporal lifter, which maps them
                 to H36M-17 itself.  None = not provided.
    raw_confidence: optional (K,) confidence of raw_keypoints2d.
    root_cam: optional (3,) model-estimated root translation in camera
              space (metres, x right / y down / z into scene), e.g.
              InstantHMR cam_trans.  None = backend has no root estimate;
              the approximate 2D root path is used instead.
    """
    keypoints2d: np.ndarray
    confidence: np.ndarray
    keypoints3d: np.ndarray | None = None
    raw_keypoints2d: np.ndarray | None = None
    raw_confidence: np.ndarray | None = None
    root_cam: np.ndarray | None = None

    def detected(self, min_conf: float = 0.3) -> bool:
        return bool(self.confidence.size and self.confidence.max() >= min_conf)


class PoseBackend:
    """Lifecycle: __init__ loads the model, detect() per frame, close() frees it."""

    name: str = ""
    last_detected: bool = False  # set by detect() when a body was found in the frame
    last_person: dict | None = None  # person state of the last detect() (see mocap.person)

    def __init__(self, **kwargs):
        raise NotImplementedError

    def detect(self, image_bgr: np.ndarray, timestamp: float = 0.0) -> FramePose:
        """Return a FramePose. `timestamp` (seconds) is only needed for video-mode trackers."""
        raise NotImplementedError

    def select_person(self, point: tuple[float, float] | None) -> None:
        """Track the person nearest to `point` (analysis-frame pixels); None = auto."""
        self.last_person = None

    def people_candidates(self, image_bgr: np.ndarray) -> list[dict]:
        """Candidate people on one frame: [{box: [x1,y1,x2,y2], center: [cx,cy],
        score}], largest first (analysis-frame pixels).  Empty if unsupported."""
        return []

    def person_report(self) -> dict:
        """Identity-continuity summary of the last run ({} = no tracker)."""
        return {}

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
