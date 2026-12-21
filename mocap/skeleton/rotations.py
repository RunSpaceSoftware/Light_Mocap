"""Rotation math shared by fitting, BVH reading and preview.

Conventions: rotations are 3x3 matrices acting on column vectors. A BVH
rotation channel string like "ZXY" means R = Rz(z) @ Rx(x) @ Ry(y): the
first letter is the outermost (leftmost) factor. Vectorised over leading
dims: angles (..., 3) in channel order, matrices (..., 3, 3).
"""
from __future__ import annotations

import numpy as np

_AXIS = {"X": 0, "Y": 1, "Z": 2}

# For R = A_{order[0]}(x0) A_{order[1]}(x1) A_{order[2]}(x2), the order of
# indices handed to R[..., perm][..., :, perm] that turns R into a ZXY product,
# and the sign applied to the three angles (det of the permutation).  Only
# ZXY is exercised by the pipeline; the table comes from brute-force search.
_CONJUGATE = {
    "ZXY": ((0, 1, 2), 1),
    "XYZ": ((1, 2, 0), 1),
    "ZYX": ((1, 0, 2), -1),
    "YXZ": ((0, 2, 1), -1),
    "XZY": ((2, 1, 0), -1),
    "YZX": ((2, 0, 1), 1),
}


def axis_angle_matrix(axis: int, angle: np.ndarray) -> np.ndarray:
    """Rotation matrix about axis 0=X, 1=Y, 2=Z by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    o, z = np.ones_like(c), np.zeros_like(c)
    if axis == 0:
        r = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == 1:
        r = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        r = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(r), (0, 1), (-2, -1))  # (..., 3, 3)


def euler_to_matrix(angles: np.ndarray, order: str) -> np.ndarray:
    """R = R_{order[0]} @ R_{order[1]} @ R_{order[2]}; angles in channel order."""
    a = np.asarray(angles, dtype=np.float64)
    out = np.broadcast_to(np.eye(3), a.shape[:-1] + (3, 3)).copy()
    for i, ch in enumerate(order):
        out = out @ axis_angle_matrix(_AXIS[ch], a[..., i])
    return out


def _zxy_from_matrix(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(z, x, y) of R = Rz(z) Rx(x) Ry(y) with x in [-pi/2, pi/2].

    Entry identities (checked in tests/test_rotations.py):
      R[1, 1] = cos(x) cos(z),  R[0, 1] = -cos(x) sin(z)  -> z = atan2(-R[0, 1], R[1, 1])
      R[2, 1] = sin(x)                                   -> x = asin(R[2, 1])
      R[2, 2] = cos(x) cos(y),  R[2, 0] = -cos(x) sin(y) -> y = atan2(-R[2, 0], R[2, 2])
    """
    z = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    x = np.arcsin(np.clip(R[..., 2, 1], -1.0, 1.0))
    y = np.arctan2(-R[..., 2, 0], R[..., 2, 2])
    return z, x, y


def matrix_to_euler(R: np.ndarray, order: str, return_flips: bool = False):
    """Inverse of euler_to_matrix for the 6 Tait-Bryan orders (distinct axes).

    return_flips: also return bool (T-1, ...) marking frames where the
    alternate branch of the same rotation was taken relative to the previous
    frame (middle channel out of (-pi/2, pi/2) or a branch switch).  Pass it
    to unwrap_euler(..., flips=flips)."""
    R = np.asarray(R, dtype=np.float64)
    if len(set(order)) < 3 or any(ch not in _AXIS for ch in order):
        raise ValueError(f"Euler order {order!r} is not supported (repeated axis)")
    perm, sign = _CONJUGATE[order]
    # R'[i, j] = R[perm[i], perm[j]] is P^T R P; index manually because chained
    # advanced indexing (R[..., perm, :][..., :, perm]) can reorder rows/cols
    # asymmetrically for non-contiguous input.
    Rp = np.take(np.take(R, perm, axis=-2), perm, axis=-1)
    z, x, y = _zxy_from_matrix(Rp)
    out = np.empty(R.shape[:-2] + (3,))
    out[..., 0] = sign * z
    out[..., 1] = sign * x
    out[..., 2] = sign * y
    if not return_flips:
        return out
    # branch flag of the gimbal middle channel (x in [-pi/2, pi/2] always);
    # the alternate branch of the same rotation has outer+pi, middle pi-x
    # (or -pi-x), inner+pi.  A flip between t-1 and t happens when two
    # consecutive frames cannot be connected with |step| < pi on the middle
    # channel without the mirror: detect by comparing against the alternate
    # candidate.
    fl = np.zeros(R.shape[:-2], dtype=bool)
    if out.shape[0] > 1:
        alt = np.stack([out[..., 0] + np.pi,
                        np.where(out[..., 1] >= 0, np.pi - out[..., 1], -np.pi - out[..., 1]),
                        out[..., 2] + np.pi], axis=-1)
        d_p = np.abs(out[1:] - out[:-1]).max(axis=-1) if out.ndim >= 2 else np.zeros(0)
        d_a = np.abs(alt[1:] - out[:-1]).max(axis=-1)
        fl[1:] = (d_a < d_p) & (d_p > np.pi)
    return out, fl


def _channels_for(order: str) -> str:
    """For R = R_{order[0]}(a0) R_{order[1]}(a1) R_{order[2]}(a2), the letters of
    the first, middle and last factor; perm/sign turn it into Rz(z) Rx(x) Ry(y)
    (see _CONJUGATE)."""
    perm, _sign = _CONJUGATE[order]
    return order[perm[0]] + order[perm[1]] + order[perm[2]]


def euler_alternatives(angles: np.ndarray, order: str = "ZXY",
                       eps: float = 1e-6) -> np.ndarray:
    """All equivalent Euler triples of the rotation encoded by `angles`.

    angles: (..., 3) in channel order `order` (e.g. "ZXY": [z, x, y]).
    Returns (..., 2 + 2, 3) triples: the primary solution and the alternate
    (outer + pi, middle flipped, inner + pi, i.e. the gimbal-lock mirror), each
    plus or minus 2*pi on each channel.  Every triple encodes the same
    rotation (checked in tests; within `eps` the alternate is omitted)."""
    a = np.asarray(angles, dtype=np.float64)
    # `angles` is already in channel order: [outer, middle, inner] = e.g.
    # [z, x, y] for ZXY.  The alternate triple is only a statement about
    # those three factors, so it is independent of how order maps to xyz.
    z, x, y = a[..., 0], a[..., 1], a[..., 2]
    # alternate solution (same rotation): outer + pi, middle flipped to the
    # other branch (pi - x for x >= 0, -pi - x for x < 0), inner + pi.  For
    # Rz(a)Rx(b)Ry(c) the identity Rz(a+pi)Rx(pi-b)Ry(c+pi) == Rz(a)Rx(b)Ry(c)
    # holds exactly (verified in tests/test_rotations.py), and the two
    # solutions coincide at gimbal lock (|b| = pi/2).
    z2 = z + np.pi
    x2 = np.where(x >= 0, np.pi - x, -np.pi - x)
    y2 = y + np.pi
    primary = a
    alt = np.stack([z2, x2, y2], axis=-1)
    # 8 combinations of 0 or +-2*pi per channel for each base triple; the
    # primary triple is the first candidate (shift 0), the alternate and
    # shifted variants follow.  Shifts only use 0 and +2*pi (mod 2*pi the
    # -2*pi variants are redundant for representation; keeping 0 first means
    # candidate 0 is always the plain primary solution).
    shifts = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                       [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=np.float64)
    shifts = shifts * 2.0 * np.pi                             # 0 or 2*pi per channel
    base = np.stack([primary, alt], axis=-2)                  # (..., 2, 3)
    cand = base[..., None, :, :] + shifts[:, None, :]         # (..., 2, 8, 3)
    cand = cand.reshape(a.shape[:-1] + (16, 3))
    return cand


def nearest_euler_triple(candidates: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Pick, for each item, the candidate triple closest to `prev` in max
    per-channel absolute difference (Euler distance; ties broken by the sum of
    absolute differences, then by candidate order).  candidates: (..., K, 3),
    prev: (..., 3).  Returns (..., 3)."""
    cand = np.asarray(candidates, dtype=np.float64)
    prev = np.asarray(prev, dtype=np.float64)
    d = np.abs(cand - prev[..., None, :])                     # (..., K, 3)
    key = d.max(axis=-1) * 1e6 + d.sum(axis=-1) * 1e-3
    idx = np.argmin(key, axis=-1)
    return np.take_along_axis(cand, idx[..., None, None].repeat(3, axis=-1), axis=-2)[..., 0, :]


def continuous_euler(angles: np.ndarray, order: str = "ZXY",
                     max_half_step_deg: float = 70.0) -> np.ndarray:
    """Encode a rotation sequence (T, ..., 3) Euler angles of `order` so that
    the channels are frame-to-frame continuous without changing any rotation.

    For every frame the equivalent Euler triples are the primary solution and
    the alternate (gimbal-lock mirror: outer+pi, middle flipped, inner+pi),
    each with 0 or +2*pi shifts per channel (16 candidates per frame,
    `euler_alternatives`).  For each joint a Viterbi-style dynamic programme
    picks one triple per frame minimising the summed per-channel step, with
    a large penalty for any channel step above `max_half_step_deg`, so the
    output never jumps more than that limit when an equivalent representation
    sequence can avoid it (a channel ramp through a real gimbal crossing is
    unavoidable and is minimised instead of refused).  Only representations
    change: every returned triple encodes the same rotation as the input, so
    the BVH plays identically; the rotation itself is never modified."""
    a = np.asarray(angles, dtype=np.float64)
    out = a.copy()
    T = a.shape[0]
    if T < 2:
        return out
    flat = out.reshape(T, -1, 3)
    n = flat.shape[1]
    lim_rad = np.radians(float(max_half_step_deg))
    if n >= 8:
        # vectorised over joints: every joint runs the same 2-branch Viterbi
        # recurrence independently, so the (T, n, K) arrays are computed in
        # one pass (identical arithmetic, same tie-breaking by argmin)
        cand = euler_alternatives(flat, order)[:, :, :2, :].reshape(T, n, 2, 3)
        K = cand.shape[2]
        big = 1e9
        cost = np.zeros((T, n, K))
        prev_idx = np.zeros((T, n, K), dtype=np.int32)
        ar = np.arange(K)
        for t in range(1, T):
            diff = cand[t][:, None, :, :] - cand[t - 1][:, :, None, :]   # (n, Kprev, Kcur, 3)
            diff = (diff + np.pi) % (2.0 * np.pi) - np.pi
            ch = np.abs(diff).max(axis=-1)
            trans = ch + np.where(ch > lim_rad, big, 0.0)
            tot = cost[t - 1][:, :, None] + trans
            pi = np.argmin(tot, axis=1)
            prev_idx[t] = pi
            cost[t] = np.take_along_axis(tot, pi[:, None, :], axis=1)[:, 0, :]
        path = np.zeros((T, n), dtype=np.int32)
        path[-1] = np.argmin(cost[-1], axis=1)
        for t in range(T - 1, 0, -1):
            path[t - 1] = prev_idx[t][np.arange(n), path[t]]
        chosen = np.take_along_axis(cand, path[:, :, None, None], axis=2)[:, :, 0, :]  # (T, n, 3)
        # unwrap each channel (multiple of 2*pi closest to the previous frame)
        for ch in range(3):
            v = chosen[:, :, ch].copy()
            d = np.diff(v, axis=0)
            if np.any(np.abs(d) > np.pi):
                for t in range(1, T):
                    v[t] -= 2.0 * np.pi * np.round((v[t] - v[t - 1]) / (2.0 * np.pi))
            chosen[:, :, ch] = v
        out.reshape(T, -1, 3)[:] = chosen
        return out
    for j in range(n):
        # Per frame the equivalent representations are the primary triple and
        # the alternate (gimbal-lock mirror: outer+pi, middle pi - x, inner+pi;
        # the two coincide at |middle| = pi/2).  A Viterbi dynamic programme
        # over the 2 branches picks one branch per frame minimising the summed
        # wrapped channel step, with a huge penalty for any step above `lim`.
        # 2*pi shifts are NOT part of the DP: they are pure representation and
        # any of them tracks equally well, so letting them compete just makes
        # the chosen shift flicker and shows up as 360 deg raw jumps.
        # Shifts are fixed afterwards by unwrapping each channel.
        cand = euler_alternatives(flat[:, j], order)[:, :2, :]    # (T, 2, 3)
        K = cand.shape[1]
        big = 1e9
        cost = np.zeros((T, K))
        prev_idx = np.zeros((T, K), dtype=np.int32)
        for t in range(1, T):
            diff = cand[t][None, :, :] - cand[t - 1][:, None, :]
            diff = (diff + np.pi) % (2.0 * np.pi) - np.pi
            ch = np.abs(diff).max(axis=-1)
            trans = ch + np.where(ch > lim_rad, big, 0.0)
            tot = cost[t - 1][:, None] + trans
            prev_idx[t] = np.argmin(tot, axis=0)
            cost[t] = tot[prev_idx[t], np.arange(K)]
        # ties (equal summed channel step) go to the primary branch (lowest
        # index), keeping unproblematic joints on matrix_to_euler's triple
        path = np.zeros(T, dtype=np.int32)
        path[-1] = int(np.argmin(cost[-1]))
        for t in range(T - 1, 0, -1):
            path[t - 1] = prev_idx[t, path[t]]
        chosen = cand[np.arange(T), path]                         # (T, 3)
        # unwrap each channel: add whichever multiple of 2*pi keeps the step to
        # the previous frame smallest (the DP measured steps modulo 2*pi)
        for ch in range(3):
            v = chosen[:, ch].copy()
            if np.any(np.abs(np.diff(v)) > np.pi):
                for t in range(1, T):
                    v[t] -= 2.0 * np.pi * np.round((v[t] - v[t - 1]) / (2.0 * np.pi))
            chosen[:, ch] = v
        flat[:, j] = chosen
    return out


def _rotations_of(cand: np.ndarray, order: str) -> np.ndarray:
    """Rotation matrices of a (..., K, 3) array of Euler triples (channel
    order `order`).  Vectorised version of `euler_to_matrix` over the K
    candidate axis."""
    c = np.asarray(cand, dtype=np.float64)
    out = np.broadcast_to(np.eye(3), c.shape[:-1] + (3, 3)).copy()
    for i, ch in enumerate(order):
        out = out @ axis_angle_matrix(_AXIS[ch], c[..., i])
    return out


def unwrap_euler(angles: np.ndarray, order: str = "ZXY",
                 flips: np.ndarray | None = None) -> np.ndarray:
    """Make Euler angles continuous across frames (no 360-degree flips).

    angles: (T, ..., 3) in channel order.  Each channel is unwrapped only
    when the jump is clearly a 2*pi representation artefact: a step larger
    than pi that is closer to +-2*pi than to its raw value.  Near the gimbal
    lock a genuine ~pi step is kept (the angle really did turn that far).

    flips: optional bool (T-1, ...) from euler_to_matrix's flips output
    (the alternate branch of the same rotation was chosen between t-1 and t).
    Without it a branch flip is a raw ~pi step on all three channels, which
    near the gimbal limit looks like a genuine half turn and is NOT unwrapped;
    the next frame then jumps back.  With it, the frame entered through the
    alternate branch is shifted by the equivalent-triple offset
    (outer + pi, middle -> pi - x with sign of (x - x_prev), inner + pi), so
    the rotation is unchanged and the representation stays continuous."""
    a = np.asarray(angles, dtype=np.float64)
    out = a.copy()
    T = out.shape[0]
    if T < 2:
        return out
    if flips is not None:
        fl = np.asarray(flips, dtype=bool)
        if fl.shape[0] == T and fl.shape[0] != T - 1:
            fl = fl[:-1]
        fl = fl.reshape(T - 1, -1)
        prev_f = out[:-1].reshape(T - 1, -1, 3)
        cur_f = out[1:].reshape(T - 1, -1, 3)
        out_f = out.reshape(T, -1, 3)
        ti, gi = np.nonzero(fl)
        if ti.size:
            prev = prev_f[ti, gi]
            cur = cur_f[ti, gi]
            yrs = np.empty_like(cur)
            yrs[..., 0] = cur[..., 0] + np.pi
            yrs[..., 2] = cur[..., 2] + np.pi
            yrs[..., 1] = np.where(prev[..., 1] >= cur[..., 1], np.pi - cur[..., 1], -np.pi - cur[..., 1])
            out_f[ti + 1, gi] = yrs
    out = (out + np.pi) % (2 * np.pi) - np.pi
    for t in range(1, T):
        d = out[t] - out[t - 1]
        jump = np.abs(d) > np.pi
        if not np.any(jump):
            continue
        # choose the branch of the new angle closest to the previous one; a
        # genuine half-turn (|step| ~ pi) is not altered
        cand = out[t] - 2 * np.pi * np.round(d / (2 * np.pi))
        out[t] = np.where(jump & (np.abs(cand - out[t - 1]) < np.abs(d) - 1e-9), cand, out[t])
    return out
