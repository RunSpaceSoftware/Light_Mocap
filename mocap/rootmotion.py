"""Cheap approximate root motion (correction 3, first version before M4).

Single-view monocular 3D from MediaPipe is hip-centred (root at the origin),
so the character does not travel.  This module estimates a root path from
the 2D hip position and the apparent body size:

    X_cam = (u - cx) / f * Z          Z = f * body_height_m / scale_px
    root_x = X_cam, root_z = Z - Z0   (Z is depth; positive = away from camera)

with a pinhole camera of horizontal FOV `fov_deg` (default 60):
    f = 0.5 * width / tan(fov/2)
`scale_px` is the apparent body height in pixels (vertical extent of the
tracked 2D joints, e.g. head to ankles, not the full image).  The result is
smoothed heavily (One Euro on the 3D path) and is marked APPROXIMATE:
- camera height / pitch unknown unless the camera was level with the hips at
  body height; Y is left at zero (root Y is not estimated);
- the absolute scale depends on the assumed body height (default 1.7 m);
- any camera pan / zoom / subject rotation looks like root motion.  When the
  apparent body size drifts by more than `camera_motion_warn` (12%) a warning
  is returned so the caller can show it.

The output axes follow the world convention of the pipeline (x right, y up,
z towards the camera after `world_axes`), so the depth axis is converted
explicitly: root z = -(Z - Z0) when the world z points towards the camera
(the config default `world_axes: [0, -1, -2]`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .skeleton.smoothing import _alpha


@dataclass
class RootMotionResult:
    path: np.ndarray            # (T, 3) metres, world axes (x, y, z)
    report: dict                # scale statistics, drift, warnings


def estimate_root_motion(keypoints2d: np.ndarray, confidence: np.ndarray,
                         width: int, height: int, fps: float,
                         idx: dict, detected: np.ndarray | None = None,
                         fov_deg: float = 60.0, body_height_m: float = 1.7,
                         smooth_min_cutoff: float = 0.4, smooth_beta: float = 0.01,
                         camera_motion_warn: float = 0.12,
                         world_axes: tuple[int, int, int] = (0, -1, -2)) -> RootMotionResult:
    """Approximate root path from 2D keypoints (pixels) and body scale."""
    kp = np.asarray(keypoints2d, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    T = kp.shape[0]
    if detected is None:
        detected = conf.max(axis=1) >= 0.3
    if T == 0 or not np.any(detected):
        return RootMotionResult(np.zeros((T, 3)), {"warning": "no detection", "drift": 0.0})
    w = float(width)
    h = float(height)
    f = 0.5 * w / np.tan(np.radians(fov_deg) / 2.0)
    # apparent body height in pixels: vertical extent of the reliable joints
    # (all 2D joints with confidence above the gate)
    ys = kp[:, :, 1].copy()
    xs = kp[:, :, 0].copy()
    valid = conf > 0.3
    # use robust percentiles per frame to ignore outliers (hands, toes cut off)
    scale_px = np.full(T, np.nan)
    hip_x = np.full(T, np.nan)
    for t in range(T):
        if not detected[t] or valid[t].sum() < 4:
            continue
        v = valid[t]
        y = ys[t, v]
        x = xs[t, v]
        scale_px[t] = max(float(np.percentile(y, 95) - np.percentile(y, 5)), 1.0)
        hip_x[t] = float(np.median(x))
    good = np.isfinite(scale_px)
    if good.sum() < 1:
        return RootMotionResult(np.zeros((T, 3)), {"warning": "no usable 2D", "drift": 0.0})
    # fill gaps linearly from the neighbours
    idx_t = np.nonzero(good)[0]
    scale_px = _fill(scale_px, idx_t)
    hip_x = _fill(hip_x, idx_t)
    # depth: Z = f * body_height_m / scale_px (scale_px is the whole body
    # height in pixels, so the median over the clip is the reference depth)
    Z = f * body_height_m / np.maximum(scale_px, 1.0)
    X = (hip_x - w / 2.0) * Z / f
    Z0 = float(np.median(Z[good]))
    x6 = np.zeros((T, 3))
    x6[:, 0] = X
    x6[:, 1] = 0.0
    x6[:, 2] = Z - Z0                 # camera depth (positive = away from camera)
    # smooth heavily (One Euro on the 3D path, min_cutoff 0.4 Hz)
    x6 = _one_euro_vec(x6, fps, smooth_min_cutoff, smooth_beta)
    # convert camera axes to the world axes used by the pipeline
    wa = tuple(int(a) for a in world_axes)
    path = np.empty_like(x6)
    for k, a in enumerate(wa):
        path[:, k] = x6[:, abs(a)] * (-1.0 if a < 0 else 1.0)
    # camera-motion hint: drift of the apparent body size over the clip
    sc_good = scale_px[good]
    drift = float((np.percentile(sc_good, 95) - np.percentile(sc_good, 5)) / max(np.median(sc_good), 1e-6))
    warning = None
    if drift > camera_motion_warn:
        warning = (f"Camera may be moving: apparent body size changes by {drift * 100:.0f}% "
                   f"over the clip (root motion is approximate and may be wrong).")
    return RootMotionResult(path, {
        "warning": warning,
        "drift": drift,
        "fov_deg": fov_deg,
        "body_height_m": body_height_m,
        "depth_range_m": float(np.ptp(path[:, 2])),
        "root_range_m": [float(v) for v in np.ptp(path, axis=0)],
    })


def _fill(series: np.ndarray, good_idx: np.ndarray) -> np.ndarray:
    out = series.copy()
    T = len(series)
    if len(good_idx) == 0:
        return np.zeros(T)
    for t in range(T):
        if np.isfinite(out[t]):
            continue
        left = good_idx[good_idx < t]
        right = good_idx[good_idx > t]
        if len(left) and len(right):
            a, b = int(left[-1]), int(right[0])
            w = (t - a) / (b - a)
            out[t] = series[a] * (1 - w) + series[b] * w
        elif len(left):
            out[t] = series[int(left[-1])]
        else:
            out[t] = series[int(right[0])]
    return out


def _one_euro_vec(x: np.ndarray, fps: float, min_cutoff: float, beta: float) -> np.ndarray:
    """Simple One Euro filter on a (T, D) vector path."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    out[0] = x[0]
    dx = np.zeros(x.shape[1])
    a_d = _alpha(min_cutoff, 1.0, fps)
    for t in range(1, len(x)):
        d = (x[t] - x[t - 1]) * fps
        dx = a_d * d + (1.0 - a_d) * dx
        cutoff = min_cutoff + beta * dx
        a = _alpha(cutoff, 1.0, fps)
        out[t] = a * x[t] + (1.0 - a) * out[t - 1]
    return out
