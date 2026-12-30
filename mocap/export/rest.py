"""Rest-pose handling for BVH / glTF export.

The exported files use the STANDARD BVH skeleton convention (what Blender,
Maya, MotionBuilder and every BVH player implement):

    pos[j] = pos[parent] + W[parent] @ OFFSET[j]
    W[j]   = W[parent] @ L[j]            (L[j] = the joint's own rotation)

i.e. a joint's rotation orients its children's bones, not its own incoming
offset.  The fitter's internal representation (`FitResult.euler`) is the
opposite ("own-rotation") convention pos[j] = pos[parent] + W[j] @ offset[j],
which keeps every bone direction under one joint's rotation.  `to_standard`
re-expresses a fitted motion from the internal convention into the standard
one for a chosen rest skeleton (T-pose offsets or the internal frame-0
offsets); `write_export` calls it before writing the BVH, the glTF and the
read-back checks.

`output.bvh.rest_pose`:
  - "frame0": the standard rest skeleton uses the fit's own (frame-0
    direction, median length) offsets as they are.  No re-parameterisation.
  - "tpose" (default): a canonical T-pose skeleton scaled to the subject's
    median bone lengths (rest directions from `TPOSE_DIRS`).

`to_standard` is not exact: the standard convention moves the rotation that
orients a bone from the child joint to the parent joint, so a joint with
several children has only one rotation for all of them.  The restrictions are
resolved as follows (they are small on real motion; measured on the synthetic
walk body skeleton: T-pose rest mean 0.33 cm / max 3.01 cm against the fit's
own positions, frame0 rest mean 0.32 cm / max 2.17 cm; with fingers+face on:
mean 1.56 cm / max 4.83 cm; see docs/DECISIONS.md):
  - root: Kabsch rotation aligning the rest cluster (rest offset vectors of
    the root's children) with the measured cluster (parent -> child direction
    times the rest length) — preserves the length and position of the
    pelvis -> hip / spine groups;
  - joints with one child: the parent rotation is the child's own rotation
    mapped from the old bone to the new rest bone, so the child bone lands
    exactly on its posed position (when the old and new rest bone lengths are
    equal, as for frame0 and for the body bones of the T-pose);
  - joints with several children: Kabsch rotation of the children's rest
    offsets onto their measured directions;
  - leaf joints: the internal rotation, only re-expressed on the new rest
    bone (only the End Site / a leaf bone of the leaf moves if the rest
    bone direction changed);
  - the head keeps its internal orientation (so face-derived yaw/pitch/roll
    still show on the head node in the glTF and on the head gizmo);
  - root translation (root motion) is unchanged.
"""
from __future__ import annotations

import numpy as np

# canonical T-pose bone directions (unit vectors, world axes: Y-up, +X left,
# +Z forward).  Fingers are placed in the T-pose hand frame: fingers along
# +-X, palm down (back of the hand up).
#  l_hip / r_hip: lateral +-X (pelvis -> hip joint), so the legs hang straight
#    in the rest pose; the hip joint's own offset is straight down (-Y).
#  l_ankle / r_ankle: the shin (knee -> ankle) points straight down, from the
#    T-pose shin offset; l_toe / r_toe: the foot (ankle -> toe) points forward
#    with a slight downward slope, l_heel / r_heel: back and down.
TPOSE_DIRS = {
    "pelvis": (0.0, 1.0, 0.0), "spine": (0.0, 1.0, 0.0), "thorax": (0.0, 1.0, 0.0),
    "neck": (0.0, 1.0, 0.0), "head": (0.0, 1.0, 0.0), "head_top": (0.0, 1.0, 0.0),
    "l_shoulder": (1.0, 0.0, 0.0), "r_shoulder": (-1.0, 0.0, 0.0),
    "l_elbow": (1.0, 0.0, 0.0), "r_elbow": (-1.0, 0.0, 0.0),
    "l_wrist": (1.0, 0.0, 0.0), "r_wrist": (-1.0, 0.0, 0.0),
    "hand_l": (1.0, 0.0, 0.0), "hand_r": (-1.0, 0.0, 0.0),
    "l_hip": (1.0, 0.0, 0.0), "r_hip": (-1.0, 0.0, 0.0),
    "l_knee": (0.0, -1.0, 0.0), "r_knee": (0.0, -1.0, 0.0),
    "l_ankle": (0.0, -1.0, 0.0), "r_ankle": (0.0, -1.0, 0.0),
    "l_toe": (0.0, -0.9, 1.0), "r_toe": (0.0, -0.9, 1.0),
    "l_heel": (0.0, -1.0, -0.15), "r_heel": (0.0, -1.0, -0.15),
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


def internal_positions(euler: np.ndarray, offsets: np.ndarray, parents: list[int],
                       root_translation: np.ndarray | None = None,
                       channels: str = "ZXY") -> np.ndarray:
    """The fitter's internal own-rotation FK:
    rot[j] = rot[parent] @ local[j];  pos[j] = pos[parent] + rot[j] @ offset[j]
    (root: root_translation).  Returns (T, J, 3)."""
    from ..skeleton.rotations import euler_to_matrix

    eu = np.asarray(euler, dtype=np.float64)
    off = np.asarray(offsets, dtype=np.float64)
    local = euler_to_matrix(eu, channels)
    T, J = eu.shape[:2]
    root = (np.zeros((T, 3)) if root_translation is None
            else np.asarray(root_translation, dtype=np.float64))
    W = np.empty_like(local)
    P = np.zeros((T, J, 3))
    for j in range(J):
        par = int(parents[j])
        W[:, j] = local[:, j] if par < 0 else np.matmul(W[:, par], local[:, j])
        P[:, j] = (root if par < 0 else P[:, par]) + np.einsum("tij,j->ti", W[:, j], off[j])
    return P


def _kabsch(F: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Rotation Q minimising sum_k |Q F[k] - D[k]|^2 (3x3 proper rotation)."""
    M = np.zeros((3, 3))
    for f, d in zip(F, D):
        M += np.outer(f, d)
    U, _S, Vt = np.linalg.svd(M)
    V = Vt.T
    det = float(np.linalg.det(V @ U.T))
    Dm = np.diag([1.0, 1.0, 1.0 if det >= 0.0 else -1.0])
    return V @ Dm @ U.T


def _clusters(parents: list[int]) -> dict[int, tuple[int, ...]]:
    """(joint, children tuple) pairs handled by the Kabsch cluster fit: the
    root and every joint with two or more children."""
    children: dict[int, list[int]] = {}
    for j, p in enumerate(parents):
        if p >= 0:
            children.setdefault(p, []).append(j)
    out: dict[int, tuple[int, ...]] = {}
    for j, p in enumerate(parents):
        kids = children.get(j, [])
        if p < 0 or len(kids) >= 2:
            out[j] = tuple(kids)
    return out


def _svd_ratio(D: np.ndarray) -> np.ndarray:
    """Second/largest singular value of offset clusters D (..., K, 3).

    Near 0 when the child offsets are near-collinear: the cluster rotation
    about that line (twist) is then unconstrained by the data, which is how
    a cropped/occluded foot (heel and toe landmarks collapsing onto one
    line, measured heel-toe angle 31 -> 3 deg at confidence ~0.15-0.3 on
    the feet-cropped synthetic clip) made the Kabsch ankle rotation flip
    by up to 176 deg in one frame."""
    D = np.asarray(D, dtype=np.float64)
    if D.shape[-2] < 2:
        return np.zeros(D.shape[:-2])
    sv = np.linalg.svd(D, compute_uv=False)
    return sv[..., 1] / np.maximum(sv[..., 0], 1e-12)


def _cap_rotation_steps(R: np.ndarray, max_step_deg: float) -> np.ndarray:
    """Forward/backward SLERP cap on per-frame geodesic steps of rotation
    sequences R (T, ..., 3, 3); steps above `max_step_deg` are spread over
    neighbouring frames instead of happening in one frame."""
    from ..skeleton.smoothing import align_sign, matrix_from_quat, quat_from_matrix, slerp

    q = align_sign(quat_from_matrix(R), 0)
    T = q.shape[0]
    if T < 2:
        return R
    lim = np.radians(float(max_step_deg))
    for _ in range(2):
        for t in range(1, T):
            dot = np.clip(np.abs(np.sum(q[t] * q[t - 1], axis=-1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot)
            over = ang > lim
            if over.any():
                frac = np.where(over, lim / np.maximum(ang, 1e-9), 1.0)
                q[t] = np.where(over[..., None], slerp(q[t - 1], q[t], frac), q[t])
        for t in range(T - 2, -1, -1):
            dot = np.clip(np.abs(np.sum(q[t] * q[t + 1], axis=-1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot)
            over = ang > lim
            if over.any():
                frac = np.where(over, lim / np.maximum(ang, 1e-9), 1.0)
                q[t] = np.where(over[..., None], slerp(q[t + 1], q[t], frac), q[t])
    return matrix_from_quat(q)

def _repair_cluster_sequence(Qj: np.ndarray, degenerate: np.ndarray,
                             max_step_deg: float | None) -> np.ndarray:
    """Continuity repair for one cluster joint's world rotations Qj (T,3,3).

    Frames whose child-offset cluster is degenerate (near-collinear, twist
    unconstrained) get their rotation SLERP-interpolated between the
    nearest well-conditioned neighbours (edge runs hold the nearest good
    frame) instead of trusting the Kabsch result there.  A despike pass
    and a forward/backward step cap in quaternion space then bound any
    remaining one-frame jump to `max_step_deg`, the same budget the
    fitter applies to internal local rotations -- the standard-convention
    cluster rotation previously bypassed that cap entirely."""
    from ..skeleton.smoothing import (align_sign, despike_quat, matrix_from_quat,
                                      quat_from_matrix, slerp)

    T = Qj.shape[0]
    if T < 2:
        return Qj
    q = align_sign(quat_from_matrix(Qj), 0)
    good = ~np.asarray(degenerate, dtype=bool)
    if good.any() and not good.all():
        idx = np.nonzero(good)[0]
        for t in np.nonzero(~good)[0]:
            before = idx[idx < t]
            after = idx[idx > t]
            if len(before) and len(after):
                a, b = int(before[-1]), int(after[0])
                q[t] = slerp(q[a], q[b], np.asarray((t - a) / (b - a)))
            elif len(before):
                q[t] = q[int(before[-1])]
            else:
                q[t] = q[int(after[0])]
        q = align_sign(q, 0)
    if max_step_deg and max_step_deg > 0:
        q = despike_quat(q, max_step_deg=float(max_step_deg))
        return _cap_rotation_steps(matrix_from_quat(align_sign(q, 0)),
                                   float(max_step_deg))
    return matrix_from_quat(q)

def to_standard(euler: np.ndarray, offsets: np.ndarray, rest_offsets: np.ndarray,
                parents: list[int], names: list[str], channels: str = "ZXY",
                head_name: str | None = "head",
                max_step_deg: float | None = 59.0,
                cluster_degenerate_frac: float = 0.35,
                leaf_max_step_deg: float | None = 35.0,
                cluster_max_step_deg: float | None = 35.0) -> np.ndarray:
    """Re-express internal ("own-rotation") local rotations as STANDARD BVH
    local rotations for the rest skeleton `rest_offsets` (parent-relative,
    same units as `offsets`).

    Internal convention (fitter):  W[j] = W[par] @ L[j];
        P[j] = P[par] + W[j] @ offsets[j]          (a joint rotates its own bone)
    Standard convention (BVH, Blender, glTF):  Q[j] = Q[par] @ L'[j];
        P[j] = P[par] + Q[par] @ rest_offsets[j]   (a joint rotates its children)

    The world rotations Q[t, j] of the standard skeleton are built from the
    internal world rotations W[t, a(c)] (a = parent of the rest child c, whose
    posed bone P[c] - P[a] the standard bone Q[a] @ rest_offsets[c] has to
    reproduce -- the internal bone of a joint c is exactly the direction the
    old rest offset of c took); see the module docstring.  Returns euler
    (T, J, 3) in `channels` order, continuous in time (unwrap_euler).

    `names` are used to find the head joint (`head_name` keeps the internal
    head orientation).  Cluster joints (root, thorax, ankles, ...) get the
    continuity repair of `_repair_cluster_sequence`: frames whose child
    cluster is near-collinear (singular-value ratio below
    `cluster_degenerate_frac` of the rest cluster's ratio) are interpolated
    instead of Kabsch-fitted, and the world-rotation step is capped at
    `max_step_deg` (None disables the cap/despike, not the interpolation).
    """
    from ..skeleton.rotations import euler_to_matrix, matrix_to_euler, unwrap_euler

    eu = np.asarray(euler, dtype=np.float64)
    R = euler_to_matrix(eu, channels)              # (T, J, 3, 3)
    O = np.asarray(offsets, dtype=np.float64)
    F = np.asarray(rest_offsets, dtype=np.float64)
    J = len(parents)
    T = R.shape[0]
    if T == 0:
        return np.zeros_like(eu)
    if F.shape != (J, 3) or O.shape != (J, 3):
        raise ValueError(f"offsets must be ({J}, 3), got {O.shape} / {F.shape}")
    W = np.empty_like(R)
    for j in range(J):
        W[:, j] = R[:, j] if parents[j] < 0 else np.matmul(W[:, parents[j]], R[:, j])
    P = np.zeros((T, J, 3))
    for j in range(J):
        par = parents[j]
        vec = np.einsum("tij,j->ti", W[:, j], O[j])
        P[:, j] = vec if par < 0 else P[:, par] + vec
    # A[c]: minimal rotation new rest bone F[c] -> old rest bone O[c]
    # (so W[c] @ A[c] carries the new rest bone of c onto its posed direction)
    A = np.zeros((J, 3, 3))
    for j in range(1, J):
        no, nf = float(np.linalg.norm(O[j])), float(np.linalg.norm(F[j]))
        if no > 1e-9 and nf > 1e-9:
            A[j] = _min_rots((F[j] / nf)[None], (O[j] / no)[None])[0]
        else:
            A[j] = np.eye(3)
    Q = np.zeros_like(R)
    clusters = _clusters(parents)
    for j, kids in clusters.items():
        if kids and names[j] in ("hand_l", "hand_r"):
            # Palm helper: its orientation is already the anatomical palm
            # frame from hand fitting (wrist_fit), step-capped internally.
            # A per-frame Kabsch over the five knuckle offsets re-derived it
            # from near-collinear points and flipped by up to 59 deg/frame on
            # DOOOOM (the exported finger locals counter-jumped, although the
            # internal finger steps were capped at 12 deg).  Use the internal
            # world rotation with one constant alignment B mapping the rest
            # knuckle cluster onto the internal rest cluster.
            B = _kabsch(F[list(kids)], O[list(kids)])
            Q[:, j] = np.matmul(W[:, j], B)
            if max_step_deg and max_step_deg > 0:
                Q[:, j] = _cap_rotation_steps(Q[:, j], float(max_step_deg))
        elif kids:
            # cluster orientation: Kabsch of the rest offsets onto the posed
            # (parent -> child) directions scaled back to the rest lengths
            Fv = F[list(kids)]
            nF = np.linalg.norm(Fv, axis=1, keepdims=True)
            D = P[:, list(kids)] - P[:, j][:, None, :]
            nD = np.linalg.norm(D, axis=2, keepdims=True)
            D = D / np.maximum(nD, 1e-12) * nF[None]
            for t in range(T):
                Q[t, j] = _kabsch(Fv, D[t])
            rest_ratio = float(_svd_ratio(Fv[None])[0])
            if rest_ratio > 1e-6:
                degenerate = _svd_ratio(D) < float(cluster_degenerate_frac) * rest_ratio
            else:
                degenerate = np.zeros(T, dtype=bool)
            Q[:, j] = _repair_cluster_sequence(
                Q[:, j], degenerate,
                cluster_max_step_deg if cluster_max_step_deg else max_step_deg)
        else:
            Q[:, j] = W[:, j] @ A[j]
    # remaining joints: head keeps the internal head orientation; a parent
    # with one child takes the child's internal bone rotation (exact child
    # direction); a leaf takes its own internal rotation re-expressed
    done = set(clusters.keys())
    children: dict[int, list[int]] = {}
    for j, p in enumerate(parents):
        if p >= 0:
            children.setdefault(p, []).append(j)
    for j in range(J):
        if j in done:
            continue
        if head_name is not None and names[j] == head_name:
            Q[:, j] = W[:, j] @ A[j]
            continue
        kids = children.get(j, [])
        if len(kids) == 1:
            Q[:, j] = np.matmul(W[:, kids[0]], A[kids[0]])
        else:
            Q[:, j] = W[:, j] @ A[j]
    # local rotations of the standard skeleton
    Lp = np.empty_like(Q)
    for j in range(J):
        par = parents[j]
        Lp[:, j] = Q[:, j] if par < 0 else np.matmul(np.swapaxes(Q[:, par], -1, -2), Q[:, j])
    if leaf_max_step_deg and leaf_max_step_deg > 0:
        # Leaf joints (heel/toe/head_top/finger tips) carry no children, so
        # their local rotation is pure orientation cosmetics -- and the
        # heel/toe direction flips when the foot is occluded (moonwalk
        # f193 l_heel hit the 59 deg cap).  Cap leaves tighter: 35 deg per
        # frame at 30 fps is still >1000 deg/s, no real foot motion lost.
        _has_kid = np.zeros(J, bool)
        for _j, _par in enumerate(parents):
            if _par >= 0:
                _has_kid[_par] = True
        _leaves = np.nonzero(~_has_kid)[0]
        if len(_leaves):
            Lp[:, _leaves] = _cap_rotation_steps(Lp[:, _leaves],
                                                 float(leaf_max_step_deg))
    if cluster_max_step_deg and cluster_max_step_deg > 0:
        # Cluster joints (ankles/thorax/root) local steps too: the ankle
        # Kabsch twist flip showed as a 59 deg l_ankle step (moonwalk
        # f193) even with the world-rotation repair capped.
        _cl = [j for j, kids in clusters.items() if kids]
        if _cl:
            Lp[:, _cl] = _cap_rotation_steps(Lp[:, _cl],
                                             float(cluster_max_step_deg))
    if max_step_deg and max_step_deg > 0:
        # The standard local rotations are what the BVH/glTF actually carry;
        # cap their steps at the same budget the fitter applies internally,
        # so the conversion (cluster Kabsch, parent/child recombination)
        # cannot reintroduce a >limit one-frame flip in the exported file.
        Lp = _cap_rotation_steps(Lp, float(max_step_deg))
    eu_raw, fl = matrix_to_euler(Lp, channels, return_flips=True)
    return unwrap_euler(eu_raw, channels, flips=fl)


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
