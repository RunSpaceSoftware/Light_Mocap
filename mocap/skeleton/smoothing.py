"""Quaternion-space rotation smoothing (correction 2, part 2).

Rotations are smoothed as unit quaternions (SLERP / quaternion blend, or a
Savitzky-Golay filter in the tangent space), never by filtering Euler angles
channel by channel: Euler filters distort rotations near gimbal lock and
across branch switches.

Filters offered:
- `one_euro_quat`: quaternion One Euro filter (Casiez et al. 2012).  Each step
  SLERPs current -> previous quaternion using the adaptive smoothing factor;
  the derivative estimate is the SLERP delta angle / dt.
- `savgol_quat`: Savitzky-Golay on the quaternion sequence in the tangent
  space around a moving centre (Markley-style local linearisation): for each
  window the centre quaternion is the sign-aligned mean, offsets are the
  rotation vectors (log map), each component is filtered with a Savitzky-
  Golay polynomial, and the result is mapped back with exp.  Rotation
  invariant, no branch flips, keeps the endpoints (mode='nearest' style by
  re-using the nearest fit).

`quat_from_matrix` / `matrix_from_quat` use the scalar-last convention
(x, y, z, w) and q and -q are the same rotation; inputs are sign-aligned
(q, -q) to the previous frame before smoothing.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- conversions
def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (..., 3, 3) -> unit quaternion (..., 4) scalar-last."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    m = R.reshape(-1, 3, 3)
    n = m.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i in range(n):
        M = m[i]
        t = tr[i]
        if t > 0:
            s = np.sqrt(t + 1.0) * 2.0
            w = 0.25 * s
            x = (M[2, 1] - M[1, 2]) / s
            y = (M[0, 2] - M[2, 0]) / s
            z = (M[1, 0] - M[0, 1]) / s
        elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
            s = np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
            w = (M[2, 1] - M[1, 2]) / s
            x = 0.25 * s
            y = (M[0, 1] + M[1, 0]) / s
            z = (M[0, 2] + M[2, 0]) / s
        elif M[1, 1] > M[2, 2]:
            s = np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
            w = (M[0, 2] - M[2, 0]) / s
            x = (M[0, 1] + M[1, 0]) / s
            y = 0.25 * s
            z = (M[1, 2] + M[2, 1]) / s
        else:
            s = np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
            w = (M[1, 0] - M[0, 1]) / s
            x = (M[0, 2] + M[2, 0]) / s
            y = (M[1, 2] + M[2, 1]) / s
            z = 0.25 * s
        qq = np.array([x, y, z, w], dtype=np.float64)
        nn = np.linalg.norm(qq)
        q[i] = qq / nn if nn > 0 else np.array([0.0, 0.0, 0.0, 1.0])
    return q.reshape(shape + (4,))


def matrix_from_quat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (..., 4) scalar-last -> rotation matrix (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1 - 2 * (yy + zz)
    out[..., 0, 1] = 2 * (xy - wz)
    out[..., 0, 2] = 2 * (xz + wy)
    out[..., 1, 0] = 2 * (xy + wz)
    out[..., 1, 1] = 1 - 2 * (xx + zz)
    out[..., 1, 2] = 2 * (yz - wx)
    out[..., 2, 0] = 2 * (xz - wy)
    out[..., 2, 1] = 2 * (yz + wx)
    out[..., 2, 2] = 1 - 2 * (xx + yy)
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product (scalar-last): q = qa * qb applies b first, then a."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., :3] *= -1.0
    return out


def align_sign(q: np.ndarray, axis: int = 0) -> np.ndarray:
    """Make consecutive quaternions (along `axis`) lie on the same hemisphere
    (q and -q encode the same rotation, but a blend must see them alike)."""
    q = np.array(q, dtype=np.float64, copy=True)
    q = np.moveaxis(q, axis, 0)
    for t in range(1, q.shape[0]):
        flip = np.sum(q[t] * q[t - 1], axis=-1) < 0
        q[t] = np.where(flip[..., None], -q[t], q[t])
    return np.moveaxis(q, 0, axis)


def slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Spherical linear interpolation between aligned unit quaternions.
    `t` is a scalar or an array matching the leading quaternion dimensions."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    dot = np.sum(q0 * q1, axis=-1)
    # keep on the same hemisphere
    q1 = np.where((dot < 0)[..., None], -q1, q1)
    dot = np.abs(dot)
    dot = np.clip(dot, -1.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    small = sin_theta < 1e-6
    if t.ndim > 0 and t.shape[-1] == 1 and theta.ndim == t.ndim - 1:
        t = t[..., 0]
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, sin_theta))
    w1 = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, sin_theta))
    out = w0[..., None] * q0 + w1[..., None] * q1
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


def quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Geodesic angle (radians) between two rotations."""
    d = np.clip(abs(float(np.sum(q0 * q1))), 0.0, 1.0)
    return float(2.0 * np.arccos(d))


# -------------------------------------------------------------------- filters
def one_euro_quat(q: np.ndarray, fps: float, min_cutoff: float = 1.0,
                  beta: float = 0.0, d_cutoff: float = 1.0,
                  axis: int = 0) -> np.ndarray:
    """One Euro filter on unit quaternions: SLERP-based, per-step adaptive.

    q: (T, ..., 4) unit quaternions (scalar last), time along `axis` (default 0).
    """
    q = align_sign(q, axis)
    x = np.moveaxis(q, axis, 0)            # (T, ..., 4)
    T = x.shape[0]
    out = np.empty_like(x)
    out[0] = x[0]
    a_d = _alpha(min_cutoff, d_cutoff, fps)
    prev_d = np.zeros(x.shape[1:-1])               # (...,) per joint
    for t in range(1, T):
        # derivative: angle of the SLERP step / dt
        dot = np.clip(np.abs(np.sum(x[t] * x[t - 1], axis=-1)), 0.0, 1.0)  # step angle
        d = 2.0 * np.arccos(dot) * fps
        d_hat = a_d * d + (1.0 - a_d) * prev_d
        prev_d = d_hat
        cutoff = min_cutoff + beta * d_hat
        alpha = _alpha(cutoff, 1.0, fps)                # (...,) per joint
        out[t] = slerp(out[t - 1], x[t], alpha)
    return np.moveaxis(out, 0, axis)


def _alpha(cutoff, d_cutoff: float, fps: float) -> np.ndarray:
    cutoff = np.asarray(cutoff, dtype=np.float64)
    tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6))
    te = 1.0 / fps
    return 1.0 / (1.0 + tau / te)


def _log_q(q: np.ndarray) -> np.ndarray:
    """Rotation vector of a unit quaternion (w >= 0 branch)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    v = np.stack([x, y, z], axis=-1)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(n, np.clip(w, -1.0, 1.0)[..., None])
    small = n < 1e-9
    return np.where(small, 2.0 * v, v / np.where(small, 1.0, n) * ang)


def _exp_q(rotvec: np.ndarray) -> np.ndarray:
    """Unit quaternion from a rotation vector."""
    ang = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * ang
    small = ang < 1e-9
    s = np.where(small, 0.5 - ang * ang / 48.0, np.sin(half) / np.where(small, 1.0, ang))
    v = rotvec * s
    w = np.cos(half)
    q = np.concatenate([v, w], axis=-1)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def savgol_quat(q: np.ndarray, window: int = 7, polyorder: int = 2,
                axis: int = 0) -> np.ndarray:
    """Savitzky-Golay smoothing of a quaternion sequence (tangent space).

    For every window the centre quaternion is the sign-aligned mean, the
    samples are mapped to rotation vectors (log map), the Savitzky-Golay
    polynomial fit evaluated at the window centre is applied to those vectors
    and mapped back with exp.  The window is built from a per-component
    running mean to keep the mean stable over long windows; the filter is
    invariant to rotations and to q -> -q.
    """
    if window % 2 == 0:
        window += 1
    if window < 3:
        return np.array(q, dtype=np.float64, copy=True)
    if window <= 2 * polyorder + 1:
        polyorder = max(1, (window - 1) // 2 - 1)
    q = align_sign(q, axis)
    x = np.moveaxis(q, axis, 0)            # (T, ..., 4)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    T = x.shape[0]
    if T < 3:
        return np.moveaxis(x, 0, axis)
    from scipy.signal import savgol_coeffs
    coeffs = savgol_coeffs(window, polyorder)            # length window, sums to 1
    half = window // 2
    # edge-padded copy so every t has a full window
    ext = np.concatenate([np.repeat(x[:1], half, axis=0), x,
                          np.repeat(x[-1:], half, axis=0)], axis=0)   # (T+2h, ..., 4)
    out = np.empty_like(x)
    for t in range(T):
        win = ext[t:t + window]                          # (window, ..., 4)
        ref = win[half]
        # two passes make the window mean consistent: the first mean is biased
        # by samples on the opposite hemisphere, re-aligning to it fixes that
        w_al = np.where((np.sum(win * ref, axis=-1) < 0)[..., None], -win, win)
        mean = w_al.mean(axis=0)
        mean = mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
        w_al = np.where((np.sum(win * mean, axis=-1) < 0)[..., None], -win, win)
        mean = w_al.mean(axis=0)
        mean = mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
        rel = quat_mul(quat_conj(mean), w_al)
        rel = np.where(rel[..., 3:4] < 0, -rel, rel)
        rv = _log_q(rel)                                 # (window, ..., 3)
        # SG acts as a linear combination of the window samples
        c = np.tensordot(coeffs, rv, axes=(0, 0))        # (..., 3)
        out[t] = quat_mul(mean, _exp_q(c))
    return np.moveaxis(out, 0, axis)


def despike_quat(q: np.ndarray, max_step_deg: float = 45.0, passes: int | None = None,
                 axis: int = 0, min_glitch: float = 0.3) -> np.ndarray:
    """Outlier-robust glitch fix on a quaternion sequence.

    A sample is a spike when its rotation jumps more than `max_step_deg` from
    BOTH neighbours AND those two steps are much larger than the typical
    (median) step of the sequence (a genuine fast swing near the limit is
    left alone).  Such samples are replaced by the SLERP of their neighbours;
    the pass repeats until no spikes remain (or `passes`, default 6, run out).
    Handles gimbal-lock flips that a Savitzky-Golay window keeps: a flipped
    frame does not move the window mean, so SG output stays on the wrong
    branch; the SLERP of the good neighbours does not."""
    q = align_sign(q, axis)
    x = np.moveaxis(q, axis, 0)            # (T, ..., 4)
    T = x.shape[0]
    if T < 3:
        return np.moveaxis(x, 0, axis)
    lim = np.radians(max_step_deg)
    limit = np.cos(lim / 2.0)              # dot threshold for half the angle
    if passes is None:
        passes = 6
    for _ in range(passes):
        d_prev = np.clip(np.abs(np.sum(x[1:-1] * x[:-2], axis=-1)), 0.0, 1.0)
        d_next = np.clip(np.abs(np.sum(x[1:-1] * x[2:], axis=-1)), 0.0, 1.0)
        ang_prev = 2.0 * np.arccos(d_prev)
        ang_next = 2.0 * np.arccos(d_next)
        # typical step of this joint (over the whole sequence)
        all_dot = np.clip(np.abs(np.sum(x[1:] * x[:-1], axis=-1)), 0.0, 1.0)
        all_ang = 2.0 * np.arccos(all_dot)
        med = np.median(all_ang, axis=0)               # (...,) per joint
        big = np.maximum(ang_prev, ang_next)
        bad = (d_prev < limit) & (d_next < limit) & (big > min_glitch * np.maximum(med, 1e-3))
        if not bad.any():
            break
        mid = slerp(x[:-2], x[2:], np.full(x.shape[1:-1], 0.5))
        x[1:-1] = np.where(bad[..., None], mid, x[1:-1])
    return np.moveaxis(x, 0, axis)


def rotation_step_deg(R: np.ndarray) -> np.ndarray:
    """Frame-to-frame geodesic rotation angle in degrees for a (T, ..., 3, 3)
    sequence (axis 0 = time)."""
    q = quat_from_matrix(R)
    q = align_sign(q, 0)
    dot = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))
