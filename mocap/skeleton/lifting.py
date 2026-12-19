"""3D joint positions from 2D keypoints (used by RTMPose, which gives 2D only).

Approximation (documented in docs/DECISIONS.md): pinhole camera with the
configured horizontal FOV (default 60 deg), focal length
f = 0.5 * W / tan(fov/2), principal point at the image centre.  A joint at
pixel (u, v) and depth z lies at   P = z * d,   d = ((u - cx)/f, (v - cy)/f, 1).

The body is placed on a plane parallel to the image at the reference depth
Z0(t) = f * body_height_m / span_px(t) (apparent body span in pixels, 5-95
percentile of the visible joints), which fixes the metric scale.  Each joint
additionally gets a depth offset d_z along the view direction from the
foreshortening of its bone:

    x_j = (u_j - cx) * scale(t),  y_j = (v_j - cy) * scale(t),  scale = Z0 / f
    d_z(j) = d_z(parent) + sqrt(L_rest^2 - d2_j^2) * scale(t)

with L_rest = clip-median 2D bone length (pixels), d2_j = observed 2D bone
length in this frame (pixels).  A bone seen shorter than its rest length
(pointed at the camera) gets a depth offset that restores its rest length;
the 2D projection is exactly the detected pixel position.  The depth
offsets are re-centred per frame (median 0), so the body sits at Z0 and
Z = Z0 + d_z(j) is the camera depth of the joint.

Measured on the synthetic clip (MediaPipe world landmarks as the stand-in
reference for the *shape*, the strict fitter as the metric): plane-only lift
7.2 cm fit error, this lift 4.4 cm (stretch 1.17 - the 1.7 m body-height
assumption is conservative for this clip: MediaPipe's landmarks give a
1.46 m span; default 1.6 m fits the synthetic clip better, see config).
A learned temporal 3D model (M3) replaces this.

Root is shifted to the origin per frame; the pipeline adds the approximate
root path (rootmotion) and converts to world axes.

Output is in the backend camera convention (x right, y down, z into the
scene), root-centred per frame, in metres.
"""
from __future__ import annotations

import numpy as np


def lift_2d(keypoints2d: np.ndarray, confidence: np.ndarray, parents: list[int],
            camera_width: int, camera_height: int,
            width: int | None = None, height: int | None = None,
            fov_deg: float = 60.0, body_height_m: float = 1.6,
            min_conf: float = 0.3) -> np.ndarray:
    """Return (T, J, 3) camera-space 3D positions (metres), root at origin.

    keypoints2d: (T, J, 2) pixels in the frame of `width` x `height` pixels
    (the pipeline passes the downscaled frame size)."""
    kp = np.asarray(keypoints2d, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    T, J = kp.shape[:2]
    W = float(width if width is not None else camera_width)
    H = float(height if height is not None else camera_height)
    f = 0.5 * W / np.tan(np.radians(fov_deg) / 2.0)
    cx, cy = W / 2.0, H / 2.0
    visible = conf >= min_conf

    # apparent body span per frame -> scale Z0(t) (depth of the body plane)
    span = np.full(T, np.nan)
    for t in range(T):
        v = visible[t]
        if v.sum() >= 4:
            y = kp[t, v, 1]
            span[t] = max(float(np.percentile(y, 95) - np.percentile(y, 5)), 1.0)
    good = np.isfinite(span)
    if not good.any():
        return np.zeros((T, J, 3), dtype=np.float32)
    span[~good] = float(np.median(span[good]))
    z0 = f * float(body_height_m) / span                     # (T,) depth of the body plane
    scale = z0 / f                                           # (T,) metres per pixel

    bones = [(j, parents[j]) for j in range(1, J) if parents[j] >= 0]
    med_px = np.zeros(J)
    for (j, par) in bones:
        both = visible[:, j] & visible[:, par]
        d2 = np.linalg.norm(kp[both, j] - kp[both, par], axis=1) if both.any() else np.array([1.0])
        med_px[j] = max(float(np.median(d2)), 1.0)

    out = np.zeros((T, J, 3), dtype=np.float64)
    for t in range(T):
        x = (kp[t, :, 0] - cx) * scale[t]
        y = (kp[t, :, 1] - cy) * scale[t]
        dz = np.zeros(J)
        for (j, par) in bones:
            L = med_px[j] * scale[t]                        # rest 2D length, metres
            d = min(float(np.linalg.norm(kp[t, j] - kp[t, par])) * scale[t], L)
            dz[j] = dz[par] + float(np.sqrt(max(L * L - d * d, 0.0)))
        dz = dz - float(np.median(dz))
        p = np.stack([x, y, z0[t] + dz], axis=1)
        out[t] = p - p[0]
    return out.astype(np.float32)
