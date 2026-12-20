"""Rest-pose handling for BVH export.

`output.bvh.rest_pose`:
  - "frame0" (legacy): the rest offsets take the frame-0 bone DIRECTIONS and
    the median bone LENGTHS.  Frame 0 is an arbitrary pose (a dancer's arms up),
    so the rest skeleton is a dancer pose, not a T-pose; retargeting such a
    BVH onto a normal character gives twisted limbs.  Kept as an option.
  - "tpose" (default): a canonical T-pose skeleton scaled to the subject's
    median bone lengths, with every frame's rotations recomputed so that the
    POSED world positions are IDENTICAL to the legacy export (zero fit change).

How the re-parameterisation works
--------------------------------
The legacy world positions satisfy  P[t,j] = P[t,parent] + W[t,j] @ O[j]
with O[j] the legacy (frame-0-direction) offset.  The T-pose export keeps the
same world positions, with new offsets F[j] (T-pose directions, legacy
lengths).  For each joint j we need a world rotation W'[t,j] with
    W'[t,j] @ F[j] = W[t,j] @ O[j]      (the posed bone direction is kept)
i.e. W'[t,j] is the minimal rotation taking F[j] to the posed direction
D[t,j] = W[t,j] @ O[j] (unit).  (A rotation about F[j] is free; we choose the
minimal rotation.  The free twist is included in the child's relative
rotation, so children are unaffected.)  The local rotation is then
    L'[t,j] = W'[t,parent]^T @ W'[t,j],
and the root keeps its legacy local rotation.  For a parent with exactly one
child, W'[t,j] is forced to equal the child's direction, so no twist ever
enters that joint — this is exactly the "child-preserving" rest transfer.
Frame 0 is a pure re-expression of the rotation (zero pose change).
"""
from __future__ import annotations

import numpy as np

# canonical T-pose bone directions (unit vectors, world axes: Y-up, +X left,
# +Z forward).  Fingers are placed in the T-pose hand frame: fingers along
# +-X, palm down (back of the hand up).
TPOSE_DIRS = {
    "pelvis": (0.0, 1.0, 0.0), "spine": (0.0, 1.0, 0.0), "thorax": (0.0, 1.0, 0.0),
    "neck": (0.0, 1.0, 0.0), "head": (0.0, 1.0, 0.0), "head_top": (0.0, 1.0, 0.0),
    "l_shoulder": (1.0, 0.0, 0.0), "r_shoulder": (-1.0, 0.0, 0.0),
    "l_elbow": (1.0, 0.0, 0.0), "r_elbow": (-1.0, 0.0, 0.0),
    "l_wrist": (1.0, 0.0, 0.0), "r_wrist": (-1.0, 0.0, 0.0),
    "l_hip": (0.0, -1.0, 0.0), "r_hip": (0.0, -1.0, 0.0),
    "l_knee": (0.0, -1.0, 0.0), "r_knee": (0.0, -1.0, 0.0),
    "l_ankle": (0.0, 0.0, 1.0), "r_ankle": (0.0, 0.0, 1.0),   # foot forward (+Z)
    "l_toe": (0.0, 0.0, 1.0), "r_toe": (0.0, 0.0, 1.0),
    "l_heel": (0.0, 0.0, -1.0), "r_heel": (0.0, 0.0, -1.0),
    "hand_l": (1.0, 0.0, 0.0), "hand_r": (-1.0, 0.0, 0.0),
}

_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_SEGS = ("cmc", "mcp", "pip", "dip", "ip", "tip")


def tpose_offset(name: str, legacy_offset: np.ndarray, parent_name: str | None,
                 hand_fn=None) -> np.ndarray:
    """Canonical T-pose offset for joint `name` with the legacy bone length.

    hand_fn(side) -> 21x3 default hand local geometry (metres); finger joints
    are placed in the T-pose hand frame: fingers along +-X, palm down (y is
    up, i.e. the hand local +y (fingers) -> +-X and local palm normal +z ->
    -Y)."""
    L = float(np.linalg.norm(legacy_offset))
    if name in TPOSE_DIRS:
        d = np.asarray(TPOSE_DIRS[name], dtype=np.float64)
        return d / np.linalg.norm(d) * L
    if "_" in name and name.split("_")[0] in ("l", "r"):
        parts = name.split("_")
        if len(parts) == 3 and parts[1] in _FINGERS and parts[2] in _SEGS and hand_fn is not None:
            side = parts[0]
            h = hand_fn(side)                      # (21, 3): x lateral, y fingers, z palm
            from ..skeleton.hand_model import FINGER_LANDMARKS

            segs = FINGER_LANDMARKS[parts[1]]
            k = ("cmc", "mcp", "ip", "tip") if parts[1] == "thumb" else ("mcp", "pip", "dip", "tip")
            idx = k.index(parts[2])
            lm = segs[idx]
            par_lm = 0 if idx == 0 else segs[idx - 1]
            # world T-pose hand frame: fingers along side*X, palm normal -Y
            # (palm down), lateral axis = y x z = (side*X) x (-Y) = -side*Z
            sx = 1.0 if side == "l" else -1.0
            v = h[lm] - h[par_lm]
            w = np.array([sx * v[1], -v[2], -sx * v[0]])
            n = float(np.linalg.norm(w))
            if n > 1e-9:
                return w / n * L
            return np.array([sx * L, 0.0, 0.0])
    return np.asarray(legacy_offset, dtype=np.float64).copy()


def tpose_offsets(legacy_offsets: np.ndarray, names: list[str], parents: list[int],
                  hand_fn=None) -> np.ndarray:
    """T-pose offsets for every joint from the legacy (parent-relative)
    offsets: same bone lengths, canonical directions."""
    off = np.asarray(legacy_offsets, dtype=np.float64)
    out = np.zeros_like(off)
    for j, nm in enumerate(names):
        par = parents[j]
        out[j] = [0.0, 0.0, 0.0] if par < 0 else tpose_offset(
            nm, off[j], names[par] if par >= 0 else None, hand_fn)
    return out


def _min_rots(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Minimal rotation matrices (T, 3, 3) each taking unit v[t] to unit u[t]."""
    v = np.asarray(v, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    c = np.clip(np.sum(v * u, axis=-1), -1.0, 1.0)
    ax = np.cross(v, u)
    s = np.linalg.norm(ax, axis=-1)
    ax = ax / np.maximum(s, 1e-12)[:, None]
    K = np.zeros((v.shape[0], 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -ax[:, 2], ax[:, 1]
    K[:, 1, 0], K[:, 1, 2] = ax[:, 2], -ax[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -ax[:, 1], ax[:, 0]
    I = np.broadcast_to(np.eye(3), (v.shape[0], 3, 3)).copy()
    R = I + s[:, None, None] * K + (1.0 - c)[:, None, None] * (K @ K)
    # 180 deg flips: any axis perpendicular to v works
    flip = c < -1.0 + 1e-9
    if flip.any():
        for t in np.nonzero(flip)[0]:
            perp = np.cross(v[t], [1.0, 0.0, 0.0])
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(v[t], [0.0, 1.0, 0.0])
            perp = perp / np.linalg.norm(perp)
            Kt = np.array([[0, -perp[2], perp[1]], [perp[2], 0, -perp[0]], [-perp[1], perp[0], 0]])
            R[t] = np.eye(3) + 2.0 * (Kt @ Kt)
    return R


def rotate_local_to_rest(euler: np.ndarray, offsets: np.ndarray, tpose_off: np.ndarray,
                         parents: list[int], channels: str = "ZXY") -> np.ndarray:
    """Recompute the legacy local rotations as local rotations relative to the
    T-pose rest skeleton.  Posed world positions are preserved exactly.
    Returns euler (T, J, 3) in `channels` order, continuous in time."""
    from ..skeleton.rotations import euler_to_matrix, matrix_to_euler, unwrap_euler

    eu = np.asarray(euler, dtype=np.float64)
    R = euler_to_matrix(eu, channels)              # (T, J, 3, 3)
    off = np.asarray(offsets, dtype=np.float64)
    tp = np.asarray(tpose_off, dtype=np.float64)
    J = len(parents)
    T = R.shape[0]
    W = np.zeros_like(R)
    for j in range(J):
        W[:, j] = R[:, j] if parents[j] < 0 else np.matmul(W[:, parents[j]], R[:, j])
    Wp = np.zeros_like(R)
    for j in range(J):
        if parents[j] < 0:
            Wp[:, j] = R[:, j]
            continue
        posed = np.einsum("tij,j->ti", W[:, j], off[j])     # posed bone vector
        Wp[:, j] = _min_rots(np.broadcast_to(tp[j] / max(np.linalg.norm(tp[j]), 1e-12), (T, 3)), posed)
    Lp = np.zeros_like(R)
    for j in range(J):
        par = parents[j]
        Lp[:, j] = Wp[:, j] if par < 0 else np.matmul(np.swapaxes(Wp[:, par], -1, -2), Wp[:, j])
    # continuity in time: unwrap Euler triples (per channel, mod 360) — this
    # does not change the rotation matrix, only the reported angles
    eu_new, fl = matrix_to_euler(Lp, channels, return_flips=True)
    return unwrap_euler(eu_new, channels, flips=fl)


def min_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimal rotation (matrix) taking direction u to direction v (3D)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-9 or nv < 1e-9:
        return np.eye(3)
    a, b = u / nu, v / nv
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        ax = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(a, [0.0, 1.0, 0.0])
        ax = ax / np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)
    return _min_rots(a[None], b[None])[0]
