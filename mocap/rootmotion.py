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
                         world_axes: tuple[int, int, int] = (0, -1, -2),
                         bone_parents: list[int] | None = None,
                         scale_min_valid_frac: float = 0.6) -> RootMotionResult:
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
    # Apparent body size in pixels.  Estimator: the SELF-NORMALIZED
    # torso+leg bone-length ratio.  Per frame:
    #     ratio(t) = median over torso/leg bones of len_b(t) / median_t len_b
    # and scale_px(t) = clip_median_span * ratio(t).  This design is the
    # measured result of three failed alternatives on DOOOOM.mp4 (subject
    # standing still, root must not move in depth):
    #  1. y-span percentile extent: collapsed 487 -> 205 px at f203-210
    #     when leg/ankle confidence decayed, sliding the root 1.6 m.
    #  2. median bone length (all bones): composition changes as joints
    #     drop out (76 -> 43 px over the clip) -> 140 cm phantom drift.
    #  3. per-frame switching between span and bone estimators: the two
    #     disagree systematically late in a clip, so every switch jumps.
    # Self-normalization makes each bone contribute only its RELATIVE
    # change, so dropouts cannot bias the median; torso+legs (arms
    # excluded) avoid foreshortening when hands point at the camera.
    # Measured p90 frame step: 0.66% (DOOOOM), 0.78-3.16% (other clips).
    # The y-span is kept only as a fallback for frames/hips.
    ys = kp[:, :, 1].copy()
    xs = kp[:, :, 0].copy()
    valid = conf > 0.3
    J = kp.shape[1]
    span_px = np.full(T, np.nan)
    hip_x = np.full(T, np.nan)
    hip_pairs = [(idx[n], idx[n]) for n in ("l_hip", "r_hip") if n in idx]
    CORE = ("pelvis", "spine", "thorax", "neck", "l_hip", "r_hip",
            "l_knee", "r_knee", "l_ankle", "r_ankle")
    bone_pairs: list[tuple[int, int]] = []
    if bone_parents is not None:
        for name in CORE:
            if name not in idx:
                continue
            j = idx[name]
            p = int(bone_parents[j]) if j < len(bone_parents) else -1
            if p >= 0:
                bone_pairs.append((j, p))
    bone_len = np.full((T, len(bone_pairs)), np.nan) if bone_pairs else np.zeros((T, 0))
    for t in range(T):
        if not detected[t] or valid[t].sum() < 4:
            continue
        v = valid[t]
        y = ys[t, v]
        x = xs[t, v]
        span_px[t] = max(float(np.percentile(y, 95) - np.percentile(y, 5)), 1.0)
        if hip_pairs:
            hip_x[t] = float(np.mean([xs[t, a] for a, _ in hip_pairs if v[a]])) \
                if any(v[a] for a, _ in hip_pairs) else float(np.median(x))
        else:
            hip_x[t] = float(np.median(x))
        for k, (a, b) in enumerate(bone_pairs):
            if v[a] and v[b]:
                bone_len[t, k] = float(np.linalg.norm(kp[t, a] - kp[t, b]))
    scale_px = span_px.copy()
    n_bone_used = 0
    if bone_pairs:
        with np.errstate(all="ignore"):
            med_bone = np.nanmedian(bone_len, axis=0)
            ratio_t = np.nanmedian(bone_len / np.where(med_bone > 0, med_bone, np.nan), axis=1)
        have_ratio = np.isfinite(ratio_t) & (np.sum(np.isfinite(bone_len), axis=1) >= 3)
        span_med = float(np.nanmedian(span_px)) if np.isfinite(span_px).any() else np.nan
        if have_ratio.any() and np.isfinite(span_med):
            bone_scale = _median_filter(ratio_t * span_med, 5)
            use = have_ratio & np.isfinite(bone_scale)
            n_bone_used = int(use.sum())
            scale_px[use] = bone_scale[use]
            scale_px = _median_filter(scale_px, 3)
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
    if not np.isfinite(path).all():
        # last-resort guard: a NaN root makes BVH export fail outright;
        # interpolate/zero the bad samples instead (root is approximate)
        for k in range(path.shape[1]):
            col = path[:, k]
            finite = np.nonzero(np.isfinite(col))[0]
            path[:, k] = _fill(col, finite) if len(finite) else 0.0
    # Jitter guard: spike rejection + median/Savitzky cleanup (real
    # constant-velocity travel passes through; see clean_root_path).
    path, _guard = clean_root_path(path, fps)
    # Camera-motion hint: TREND of the apparent body size over the clip
    # (median of the last decile vs the first decile, in time order).
    # The previous p95-p5 spread measured gait oscillation, not drift:
    # on 9 static-camera synthetic clips it reported 13-20% "camera may
    # be moving" every time.  A zoom / subject approach is a trend; a
    # walking gait is periodic and cancels between the deciles.
    sc_good = scale_px[good]
    k = max(1, len(sc_good) // 10)
    drift = float(abs(np.median(sc_good[-k:]) - np.median(sc_good[:k]))
                  / max(np.median(sc_good), 1e-6))
    warning = None
    if drift > camera_motion_warn:
        warning = (f"Camera may be moving: apparent body size changes by {drift * 100:.0f}% "
                   f"over the clip (root motion is approximate and may be wrong).")
    return RootMotionResult(path, {
        "warning": warning,
        "bone_scale_frames": n_bone_used,
        "drift": drift,
        "fov_deg": fov_deg,
        "body_height_m": body_height_m,
        "depth_range_m": float(np.ptp(path[:, 2])),
        "root_range_m": [float(v) for v in np.ptp(path, axis=0)],
    })


def _median_filter(series: np.ndarray, k: int) -> np.ndarray:
    """Running median (window k, NaN-aware); single-frame glitches removed."""
    x = np.asarray(series, dtype=np.float64)
    if k <= 1 or len(x) == 0:
        return x.copy()
    out = np.full_like(x, np.nan)
    h = k // 2
    for t in range(len(x)):
        w = x[max(0, t - h): t + h + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[t] = float(np.median(w))
    return out


def _fill(series: np.ndarray, good_idx: np.ndarray) -> np.ndarray:
    out = series.copy()
    T = len(series)
    # Only finite samples may anchor the interpolation.  The caller passes
    # the frames where the SCALE is finite, but hip_x can be NaN on some of
    # them (the median filter spreads finite scale into undetected frames);
    # interpolating from a NaN anchor poisoned the whole root path with
    # NaNs and BVH export then failed (sparse-detection clip, 70/300
    # frames detected).
    good_idx = np.asarray([i for i in good_idx if np.isfinite(series[i])], dtype=int)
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


def clean_root_path(path: np.ndarray, fps: float, *,
                    max_speed_ms: float = 3.0,
                    median_window: int = 5,
                    smooth_window_s: float = 0.3) -> tuple[np.ndarray, dict]:
    """Robust cleanup of a root path (T, 3) metres, world axes.

    Frame-to-frame root steps above `max_speed_ms` are detector spikes,
    not travel (a sprinting subject root moves < 3 m/s vertically
    averaged; 0.1 m/frame at 30 fps): those samples are dropped and
    interpolated.  A short median filter then a Savitzky-Golay pass
    (window `smooth_window_s`) remove frame jitter while keeping real
    travel -- a constant-velocity path passes through unchanged, which
    the tests pin.  Y is left to the ground step (only spikes/median).
    """
    x = np.asarray(path, dtype=np.float64).copy()
    T = len(x)
    rep = {"spikes_rejected": 0}
    if T < 3:
        return x, rep
    # Velocity clip: integrate the path with per-frame horizontal steps
    # capped at max_speed_ms.  Rejecting spike samples fails when most
    # steps are spikes (InstantHMR cam_trans on Annabelle: median step
    # 0.148 m/frame); clipping bounds the path while keeping the travel
    # direction, and a constant-velocity path below the cap is exact.
    d = np.diff(x[:, [0, 2]], axis=0)
    step = np.linalg.norm(d, axis=1)
    lim = max_speed_ms / max(fps, 1.0)
    over = step > lim
    rep["spikes_rejected"] = int(over.sum())
    if over.any():
        d[over] *= (lim / step[over])[:, None]
        x[1:, [0, 2]] = x[0, [0, 2]] + np.cumsum(d, axis=0)
    k = int(median_window)
    if k > 1:
        k = k if k % 2 else k + 1
        for c in (0, 2):
            x[:, c] = _median_filter(x[:, c], k)
    w = int(round(smooth_window_s * fps))
    if w >= 5:
        w = w if w % 2 else w + 1
        w = min(w, T if T % 2 else T - 1)
        if w >= 5:
            from scipy.signal import savgol_filter
            x[:, [0, 2]] = savgol_filter(x[:, [0, 2]], w, 2, axis=0, mode="interp")
    return x, rep


def model_root_path(root_cam: np.ndarray, fps: float, *,
                    world_axes: tuple[int, int, int] = (0, -1, -2),
                    max_speed_ms: float = 3.0,
                    min_coverage: float = 0.8) -> RootMotionResult | None:
    """Root path from a backend's model root translation (camera space).

    InstantHMR regresses cam_trans (metres) directly; the approximate
    2D-scale path instead wandered 1.7 m in depth on Annabelle (dress
    occludes the legs the scale estimator reads), giving an 11.7 m root
    path on a stage dance.  Returns None when coverage is too low so the
    caller falls back to the approximate path.  Y is zeroed: the ground
    step owns root height.  Path is centred on its median.
    """
    rc = np.asarray(root_cam, dtype=np.float64)
    if rc.ndim != 2 or rc.shape[1] != 3 or len(rc) == 0:
        return None
    finite = np.isfinite(rc).all(axis=1)
    if finite.mean() < min_coverage or finite.sum() < 3:
        return None
    filled = rc.copy()
    good = np.nonzero(finite)[0]
    for c in range(3):
        filled[:, c] = _fill(np.where(finite, rc[:, c], np.nan), good)
    wa = tuple(int(a) for a in world_axes)
    path = np.empty_like(filled)
    for k, a in enumerate(wa):
        path[:, k] = filled[:, abs(a)] * (-1.0 if a < 0 else 1.0)
    path[:, 1] = 0.0
    path[:, [0, 2]] -= np.median(path[:, [0, 2]], axis=0)
    path, rep = clean_root_path(path, fps, max_speed_ms=max_speed_ms)
    rep.update({"source": "model_cam", "coverage": float(finite.mean()),
                "depth_range_m": float(np.ptp(path[:, 2])),
                "root_range_m": [float(v) for v in np.ptp(path, axis=0)],
                "warning": None, "drift": 0.0})
    return RootMotionResult(path, rep)
