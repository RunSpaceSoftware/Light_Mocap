"""Fit joint rotations from 3D joint positions (M1.5 / M2 version of the M5 IK stage).

Input: target 3D joint positions (T, J, 3). Output: a BVH-ready motion
(parent-relative rest OFFSETs, Euler rotations per joint in the BVH channel
order, root translation, and the forward-kinematics positions).

Pipeline:
  1. pre-fit cleanup (`cleanup.smooth_bone_outliers`, optional): a bone whose
     measured length deviates more than 25% from its clip median marks its
     child joint missing for that frame; the position is linearly filled from
     the neighbouring frames (`FitResult.cleanup`).
  2. rest pose: median bone length per bone (the skeleton never stretches)
     and the direction each bone has in frame 0.
  3. per-frame world rotations and local rotations (see below).
  4. post-fit smoothing (`smoothing.one_euro_quat` or `savgol_quat`, optional)
     on the LOCAL rotations as quaternions (SLERP / tangent-space Savitzky-
     Golay), never on Euler channels.
  5. Euler angles in the BVH channel order, unwrapped across frames.

Forward kinematics (the single convention shared by the fitter, the BVH
writer, the reader and the preview):
    world[0] = local[0]                       # root
    world[j] = world[parent] @ local[j]
    pos[0]  = root translation
    pos[j]  = pos[parent] + world[j] @ rest_offset[j]

Per frame the fitter assigns a world rotation to every bone:
  - root (pelvis): rigid fit of the orthonormal frame built from the
    pelvis -> thorax chain (V1) and the hip line (V2).  Degenerate frames
    (short / collinear vectors) fall back to a swing of the previous root
    rotation, because one direction cannot fix the twist.
  - every other joint: the minimal rotation taking its rest bone direction
    to the measured bone direction, rolled about the bone so that a twist
    reference (branch vector) lines up with its measured counterpart:
      thorax          -> shoulder line
      elbows          -> normal of the elbow bend plane (upper x fore arm)
      knees           -> normal of the knee bend plane (thigh x shin)
    Bend-plane normals vanish when a limb is straight; the roll is then
    skipped (swing-only).  Local rotation = world[parent]^T @ world[j].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cleanup import smooth_bone_outliers
from .definition import SkeletonDef
from .rotations import continuous_euler, euler_to_matrix, matrix_to_euler, unwrap_euler


def _rotation_budget(cleanup: dict | None, smooth: dict | None) -> float:  # noqa: D401
    """Budget (deg/frame) for the true local rotation step (before smoothing):
    smooth.max_step_deg when smoothing is on, else cleanup.rotation_max_step_deg
    when the cleanup is on, else smooth.default_step_deg; all part of the one
    `smooth.rotation_limit_deg` (default 60 deg) per-frame step."""
    kind = (smooth or {}).get("type", "none")
    if kind not in (None, "none", ""):
        return float(smooth.get("max_step_deg", smooth.get("rotation_limit_deg", 60.0)))
    if cleanup:
        return float(cleanup.get("rotation_max_step_deg", 0.65 * smooth.get("rotation_limit_deg", 60.0) if smooth else 40.0))
    return float((smooth or {}).get("default_step_deg", 30.0))


def euler_max_step_deg(smooth: dict | None, cleanup: dict | None = None,
                       fps: float = 30.0) -> float:
    """Channel continuity budget for `continuous_euler`.

    Euler continuity only picks among representations of the same rotation
    (`euler_alternatives`), so the natural limit is the same `rotation_limit_deg`
    (default 60 deg) the rotation channels use: a true rotation step below
    that limit can always be represented without a larger channel step.  The
    earlier split (limit minus the rotation-step budget, leaving 1 deg when
    smoothing was on) made the DP reject legitimate alternate-branch
    transitions (a 177 deg jump on l_toe with a 1 deg true step).  Keep the
    function for callers; it now returns the limit itself."""
    return float((smooth or {}).get("rotation_limit_deg", 60.0))
from .smoothing import (
    despike_quat,
    matrix_from_quat,
    one_euro_quat,
    quat_from_matrix,
    savgol_quat,
)

_EPS = 1e-9


@dataclass
class FitResult:
    offsets: np.ndarray          # (J, 3) rest offsets, parent-relative
    rest: np.ndarray             # (J, 3) rest positions, root at origin
    euler: np.ndarray            # (T, J, 3) ZXY angles in radians, unwrapped
    root_translation: np.ndarray  # (T, 3) root path written to the BVH (world axes)
    positions: np.ndarray        # (T, J, 3) FK positions of the fitted skeleton
    target: np.ndarray           # (T, J, 3) target positions used (world axes)
    fit_error_cm: float          # mean |fitted - target| in cm (rest-length scaling)
    stretch_ratio: float         # mean measured bone length / rest length (1 = exact)
    per_joint_cm: dict | None = None  # per-joint mean |fitted - target| in cm
    cleanup: dict = field(default_factory=dict)  # bone-length outlier report
    smooth: dict = field(default_factory=dict)   # smoothing settings used
    hand_report: dict = field(default_factory=dict)  # optional hand/finger fit report
    head_report: dict = field(default_factory=dict)  # optional face/head fit report


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > _EPS else np.zeros_like(v)


def _unit_world(world: np.ndarray) -> np.ndarray:
    """Cheap orthonormal correction (re-orthonormalise via SVD) so tiny
    numerical drift does not accumulate over long chains."""
    u, _, vt = np.linalg.svd(world)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1
        out = u @ vt
    return out


def _min_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimal rotation taking unit u to unit v (180 degrees about any
    perpendicular axis when opposite)."""
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        a = _norm(np.cross(u, a))
        return 2.0 * np.outer(a, a) - np.eye(3)
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _min_rot_v(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorised `_min_rot`: minimal rotation taking unit u to unit v for
    (..., 3) inputs -> (..., 3, 3).  Opposite vectors get a half turn about
    a perpendicular axis like the scalar version."""
    u, v = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), _EPS)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), _EPS)
    c = np.clip(np.sum(u * v, axis=-1), -1.0, 1.0)
    ax = np.cross(u, v)
    s = np.linalg.norm(ax, axis=-1)
    k = ax / np.maximum(s, 1e-300)[..., None]
    z = np.zeros_like(s)
    K = np.stack([np.stack([z, -k[..., 2], k[..., 1]], axis=-1),
                  np.stack([k[..., 2], z, -k[..., 0]], axis=-1),
                  np.stack([-k[..., 1], k[..., 0], z], axis=-1)], axis=-2)
    out = np.eye(3) + s[..., None, None] * K + (1.0 - c)[..., None, None] * (K @ K)
    opp = (s < 1e-8) & (c < 0.0)
    if np.any(opp):
        uu = u[opp]
        alt = np.where(np.abs(uu[:, 0:1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        a = np.cross(uu, alt)
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), _EPS)
        out[opp] = 2.0 * a[:, :, None] * a[:, None, :] - np.eye(3)
    return out


def _twist_align_v(R: np.ndarray, rest_vec: np.ndarray, cur_vec: np.ndarray,
                   bone_cur: np.ndarray) -> np.ndarray:
    """Vectorised `_twist_align` (broadcast over leading axes): roll R about
    bone_cur so R @ rest_vec lines up with cur_vec; degenerate cases return
    R unchanged, exactly like the scalar version."""
    R = np.asarray(R, dtype=np.float64)
    a_raw = np.asarray(bone_cur, dtype=np.float64)
    na = np.linalg.norm(a_raw, axis=-1, keepdims=True)
    a = np.where(na > _EPS, a_raw / np.maximum(na, _EPS), 0.0)
    rest_v = np.broadcast_to(np.asarray(rest_vec, dtype=np.float64), R.shape[:-2] + (3,))
    tp0 = np.einsum("...ij,...j->...i", R, rest_v)
    tp = tp0 - a * np.sum(a * tp0, axis=-1, keepdims=True)
    cur_v = np.asarray(cur_vec, dtype=np.float64)
    tc = cur_v - a * np.sum(a * cur_v, axis=-1, keepdims=True)
    ntp = np.linalg.norm(tp, axis=-1)
    ntc = np.linalg.norm(tc, axis=-1)
    ok = (ntp >= 1e-6) & (ntc >= 1e-6)
    tp = tp / np.maximum(ntp, 1e-300)[..., None]
    tc = tc / np.maximum(ntc, 1e-300)[..., None]
    ang = np.arctan2(np.sum(a * np.cross(tp, tc), axis=-1), np.sum(tp * tc, axis=-1))
    z = np.zeros_like(ang)
    K = np.stack([np.stack([z, -a[..., 2], a[..., 1]], axis=-1),
                  np.stack([a[..., 2], z, -a[..., 0]], axis=-1),
                  np.stack([-a[..., 1], a[..., 0], z], axis=-1)], axis=-2)
    Rr = (np.eye(3) + np.sin(ang)[..., None, None] * K
          + (1.0 - np.cos(ang))[..., None, None] * (K @ K)) @ R
    return np.where(ok[..., None, None], Rr, R)


def _rot_about(axis: np.ndarray, angle: float) -> np.ndarray:
    k = _norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _ortho_frame(v1: np.ndarray, v2: np.ndarray, min_sin: float = 0.2) -> np.ndarray | None:
    """Right-handed (v1', v2', v1' x v2'); None when the vectors are too short
    or nearly collinear."""
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    a = v1 / n1
    b = v2 / n2
    b = b - a * np.dot(a, b)
    nb = float(np.linalg.norm(b))
    if nb < min_sin:
        return None
    b /= nb
    return np.column_stack([a, b, np.cross(a, b)])


def _twist_align(R: np.ndarray, rest_vec: np.ndarray, cur_vec: np.ndarray, bone_cur: np.ndarray) -> np.ndarray:
    """Roll R about bone_cur so R @ rest_vec lines up with cur_vec.

    Works on the bench: for a limb bend (knee / elbow) a roll about the bone
    cannot change the bend plane (the normal is parallel to the rotation
    axis), so it is skipped by the caller.
    """
    a = _norm(bone_cur)
    if not np.any(a):
        return R
    tp = R @ rest_vec
    tp = tp - a * np.dot(a, tp)
    tc = cur_vec - a * np.dot(a, cur_vec)
    if np.linalg.norm(tp) < 1e-6 or np.linalg.norm(tc) < 1e-6:
        return R
    tp = tp / np.linalg.norm(tp)
    tc = tc / np.linalg.norm(tc)
    ang = np.arctan2(float(np.dot(a, np.cross(tp, tc))), float(np.dot(tp, tc)))
    return _rot_about(a, ang) @ R


def _blend_twist(cv: np.ndarray, rest_vec: np.ndarray, u_dir: np.ndarray,
                 prev_world_j: np.ndarray, lo: float, hi: float) -> np.ndarray | None:
    """Twist reference for the current frame with a degeneracy blend.

    `cv` is the measured reference (bend-plane normal), `rest_vec` its rest
    value, `u_dir` the current bone direction, `prev_world_j` the previous
    frame's world rotation of the joint.  Near-straight limbs give a tiny
    bend-plane normal whose direction is noise, so the measured normal is
    blended towards the prediction `prev_world_j @ rest_vec` (the previous
    roll carried to this frame): weight 0 when the perpendicular measured
    component is below `lo * |rest_vec|`, 1 above `hi * |rest_vec|`."""
    tc = cv - u_dir * float(np.dot(u_dir, cv))
    ntc = float(np.linalg.norm(tc))
    cv_pred = prev_world_j @ rest_vec
    cp = cv_pred - u_dir * float(np.dot(u_dir, cv_pred))
    ncp = float(np.linalg.norm(cp))
    rel = ntc / (float(np.linalg.norm(rest_vec)) + _EPS)
    wgt = min(1.0, max(0.0, (rel - lo) / max(hi - lo, 1e-9)))
    if wgt >= 1.0:
        return cv
    if ntc < 1e-12 or ncp < 1e-12:
        return None if ncp < 1e-12 else cv_pred
    out = wgt * (tc / ntc) + (1.0 - wgt) * (cp / ncp)
    n = float(np.linalg.norm(out))
    return out * (float(np.linalg.norm(rest_vec)) / n) if n > 1e-12 else None


def _twist_ref(points: np.ndarray, idx: dict, name: str) -> np.ndarray | None:
    """Twist-reference vector for a joint, from a pose (rest or current)."""
    side = name[:1]

    def has(*ns):
        return all(n in idx for n in ns)

    j = idx.get(name)
    if j is None:
        return None
    if name in ("thorax", "spine") and has("l_shoulder", "r_shoulder"):
        return points[idx["l_shoulder"]] - points[idx["r_shoulder"]]
    if name.endswith("_elbow") and has(f"{side}_shoulder", f"{side}_wrist"):
        return np.cross(points[idx[f"{side}_shoulder"]] - points[j], points[idx[f"{side}_wrist"]] - points[j])
    if name.endswith("_knee") and has(f"{side}_hip", f"{side}_ankle"):
        return np.cross(points[idx[f"{side}_hip"]] - points[j], points[idx[f"{side}_ankle"]] - points[j])
    return None


def _twist_ref_names(name: str) -> tuple[str, ...]:
    """Joints a joint's twist reference is built from (same rules as
    `_twist_ref`): the joint itself plus its branch partners."""
    side = name[:1]
    if name in ("thorax", "spine"):
        return (name, "l_shoulder", "r_shoulder")
    if name.endswith("_elbow"):
        return (name, f"{side}_shoulder", f"{side}_wrist")
    if name.endswith("_knee"):
        return (name, f"{side}_hip", f"{side}_ankle")
    return (name,)


def _ref_unsafe(name: str, idx: dict, ref_ok: np.ndarray) -> bool:
    """True when the twist reference of joint `name` is built from a joint
    that is not trustworthy on this frame."""
    return any(n in idx and not bool(ref_ok[idx[n]]) for n in _twist_ref_names(name))


def _twist_ref_belief(measured: np.ndarray, belief: np.ndarray, ref_ok: np.ndarray,
                      idx: dict, name: str) -> np.ndarray | None:
    """Twist reference of a joint built from the measured points, with every
    untrustworthy joint of the reference (a bone-length outlier, `ref_ok`
    False) replaced by its `belief` position (rest pose placed by the
    previous frame's world rotations)."""
    side = name[:1]

    def pick(n: str) -> np.ndarray:
        j = idx[n]
        return measured[j] if bool(ref_ok[j]) else belief[j]

    if name not in idx:
        return None
    if name in ("thorax", "spine") and "l_shoulder" in idx and "r_shoulder" in idx:
        return pick("l_shoulder") - pick("r_shoulder")
    if name.endswith("_elbow") and f"{side}_shoulder" in idx and f"{side}_wrist" in idx:
        return np.cross(pick(f"{side}_shoulder") - pick(name), pick(f"{side}_wrist") - pick(name))
    if name.endswith("_knee") and f"{side}_hip" in idx and f"{side}_ankle" in idx:
        return np.cross(pick(f"{side}_hip") - pick(name), pick(f"{side}_ankle") - pick(name))
    return None


def _fk(euler: np.ndarray, offsets: np.ndarray, skel: SkeletonDef, root_pos: np.ndarray,
        parents: list[int] | None = None) -> np.ndarray:
    """Forward kinematics of one frame (BVH convention used by writer and
    reader): a joint's own world rotation carries its children's offsets,
    pos[j] = pos[parent] + rot[j] @ offset[j]."""
    n = skel.n
    par_list = skel.parents if parents is None else parents
    pos = np.zeros((n, 3))
    rot = np.zeros((n, 3, 3))
    pos[0] = root_pos
    rot[0] = euler_to_matrix(euler[0], skel.channels)
    for j in range(1, n):
        par = par_list[j]
        rot[j] = rot[par] @ euler_to_matrix(euler[j], skel.channels)
        pos[j] = pos[par] + rot[j] @ offsets[j]
    return pos


def _fk_batch(euler: np.ndarray, offsets: np.ndarray, skel: SkeletonDef,
              root_pos: np.ndarray | None = None, parents: list[int] | None = None) -> np.ndarray:
    """Vectorised forward kinematics over all frames (same convention as
    _fk: pos[j] = pos[par] + rot[j] @ offset[j], rot[j] = rot[par] @
    local[j]; local rotations in euler).  euler (T, J, 3) radians, offsets
    (J, 3), root_pos (T, 3) or None (zeros); returns (T, J, 3)."""
    eu = np.asarray(euler, dtype=np.float64)
    off = np.asarray(offsets, dtype=np.float64)
    par_list = list(skel.parents if parents is None else parents)
    T, J = eu.shape[:2]
    loc = euler_to_matrix(eu, skel.channels)                  # (T, J, 3, 3)
    rot = np.empty((T, J, 3, 3))
    pos = np.zeros((T, J, 3))
    for j in range(J):
        par = par_list[j]
        rot[:, j] = loc[:, j] if par < 0 else rot[:, par] @ loc[:, j]
        pos[:, j] = (root_pos if (root_pos is not None and par < 0) else pos[:, par]) \
            + rot[:, j] @ off[j]
    return pos


def _world_from_local(loc: np.ndarray, parents: list[int]) -> np.ndarray:
    """(T, J, 3, 3) local rotations -> world rotations along the FK chain."""
    T, J = loc.shape[:2]
    w = np.empty_like(loc)
    for j in range(J):
        par = parents[j]
        w[:, j] = loc[:, j] if par < 0 else w[:, par] @ loc[:, j]
    return w


def _local_from_world(w: np.ndarray, parents: list[int]) -> np.ndarray:
    T, J = w.shape[:2]
    loc = np.empty_like(w)
    for j in range(J):
        par = parents[j]
        loc[:, j] = w[:, j] if par < 0 else np.swapaxes(w[:, par], -1, -2) @ w[:, j]
    return loc


def _filter_world_rotations(world: np.ndarray, parents: list[int], cfg: dict,
                            fps: float) -> np.ndarray:
    """Smooth WORLD rotations (T, J, 3, 3) in quaternion space and return the
    resulting LOCAL rotations (T, J, 3, 3).  `cfg` is the skeleton_fit.smooth
    section of the config (empty / type none = off)."""
    kind = (cfg or {}).get("type", "one_euro")
    if kind in (None, "none", ""):
        return _local_from_world(world, parents)
    q = quat_from_matrix(world)                # (T, J, 4)
    if kind == "one_euro":
        qs = one_euro_quat(q, fps, min_cutoff=float(cfg.get("min_cutoff", 1.0)),
                           beta=float(cfg.get("beta", 0.0)),
                           d_cutoff=float(cfg.get("d_cutoff", 1.0)))
    elif kind == "savgol":
        qs = savgol_quat(q, window=int(cfg.get("window", 5)),
                         polyorder=int(cfg.get("polyorder", 2)))
    elif kind == "savgol+despike":
        qs = despike_quat(q, max_step_deg=float(cfg.get("despike_deg", 45.0)))
        qs = savgol_quat(qs, window=int(cfg.get("window", 5)),
                         polyorder=int(cfg.get("polyorder", 2)))
    else:
        raise ValueError(f"unknown skeleton_fit.smooth.type '{kind}'")
    return _local_from_world(matrix_from_quat(qs), parents)


def _smooth_local_rotations(loc: np.ndarray, cfg: dict, fps: float) -> tuple[np.ndarray, dict]:
    """Smooth LOCAL rotations (T, J, 3, 3) in quaternion space (kept for
    callers that want a local filter; the fitter filters world rotations,
    see `_filter_world_rotations`).  `cfg` is the skeleton_fit.smooth section
    of the config; returns (smoothed local rotations, info)."""
    kind = (cfg or {}).get("type", "one_euro")
    if kind in (None, "none", ""):
        return loc, {"type": "none"}
    q = quat_from_matrix(loc)                  # (T, J, 4)
    if kind == "one_euro":
        mc = float(cfg.get("min_cutoff", 1.0))
        beta = float(cfg.get("beta", 0.0))
        d_cut = float(cfg.get("d_cutoff", 1.0))
        qs = one_euro_quat(q, fps, min_cutoff=mc, beta=beta, d_cutoff=d_cut)
        info = {"type": kind, "min_cutoff": mc, "beta": beta, "d_cutoff": d_cut}
    elif kind == "savgol":
        win = int(cfg.get("window", 5))
        poly = int(cfg.get("polyorder", 2))
        qs = savgol_quat(q, window=win, polyorder=poly)
        info = {"type": kind, "window": win, "polyorder": poly,
                "despike_deg": float(cfg.get("despike_deg", 45.0))}
    elif kind == "savgol+despike":
        win = int(cfg.get("window", 5))
        poly = int(cfg.get("polyorder", 2))
        deg = float(cfg.get("despike_deg", 45.0))
        qs = despike_quat(q, max_step_deg=deg)
        qs = savgol_quat(qs, window=win, polyorder=poly)
        info = {"type": kind, "window": win, "polyorder": poly, "despike_deg": deg}
    else:
        raise ValueError(f"unknown skeleton_fit.smooth.type '{kind}'")
    return matrix_from_quat(qs), info


def _rot_angle_deg(R: np.ndarray) -> np.ndarray:
    """Geodesic angle (deg) of rotations (..., 3, 3)."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def _limit_local_steps(loc: np.ndarray, max_deg: float = 60.0, passes: int = 2) -> np.ndarray:
    """Hard cap on the per-frame rotation step of every LOCAL rotation: when
    the geodesic angle between q[t] and q[t-1] exceeds `max_deg`, q[t] is
    replaced by the SLERP from q[t-1] towards q[t] by max_deg/angle (forward
    pass, then a backward pass so the end of the clip is not left hanging).
    The values stay valid rotations; a genuine turning motion is slowed at
    the clamp frames but never removed."""
    from .smoothing import align_sign, matrix_from_quat, quat_from_matrix, slerp

    q = align_sign(quat_from_matrix(loc), 0).copy()
    T = q.shape[0]
    if T < 2:
        return loc
    lim = np.radians(max_deg)
    for _ in range(passes):
        for t in range(1, T):
            dot = np.clip(np.abs(np.sum(q[t] * q[t - 1], axis=-1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot)
            over = ang > lim
            if not over.any():
                continue
            frac = np.where(over, lim / np.maximum(ang, 1e-9), 1.0)
            new = slerp(q[t - 1], q[t], frac)
            q[t] = np.where(over[..., None], new, q[t])
        for t in range(T - 2, -1, -1):
            dot = np.clip(np.abs(np.sum(q[t] * q[t + 1], axis=-1)), 0.0, 1.0)
            ang = 2.0 * np.arccos(dot)
            over = ang > lim
            if not over.any():
                continue
            frac = np.where(over, lim / np.maximum(ang, 1e-9), 1.0)
            new = slerp(q[t + 1], q[t], frac)
            q[t] = np.where(over[..., None], new, q[t])
    return matrix_from_quat(q)


def fit_rotations(positions: np.ndarray, skel: SkeletonDef,
                  world_axes: tuple[int, int, int] = (0, 1, 2),
                  fps: float = 30.0,
                  cleanup: dict | None = None,
                  smooth: dict | None = None,
                  root_translation: np.ndarray | None = None,
                  twist_plane: tuple[float, float] = (0.1, 0.4),
                  symmetrize: dict | None = None,
                  bone_lengths: dict | None = None) -> FitResult:
    """Fit a BVH-ready motion from target 3D positions (T, J, 3).

    cleanup: dict(max_rel_dev=0.25) enables bone-length outlier rejection and
             linear fill before fitting (None / {} = disabled).
    smooth:  dict(type='one_euro'|'savgol'|'none', ...) smooths the local
             rotations in quaternion space after fitting (None = off).
    root_translation: optional (T, 3) root path (world axes) written to the
             root position channels; the target positions are shifted by the
             same path so fit errors include it.  None = use positions[:, 0].
    twist_plane: (lo, hi) degeneracy thresholds for the bend-plane twist
             reference (knees, elbows): below `lo` the roll is carried from
             the previous frame, linear blend up to `hi` (see `_blend_twist`).
    """
    raw = np.asarray(positions, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1] != skel.n or raw.shape[2] != 3:
        raise ValueError(f"positions must be (T, {skel.n}, 3), got {raw.shape}")
    lo, hi = (float(v) for v in (twist_plane if twist_plane is not None else (0.1, 0.4)))
    p = raw[:, :, list(world_axes)].copy()
    T, J = p.shape[:2]
    idx = {n: i for i, n in enumerate(skel.joints)}
    parents = list(skel.parents)
    bones = [(j, parents[j]) for j in range(1, J)]

    # 0. optional pre-fit cleanup: bone-length outliers -> filled from neighbours
    cleanup_report: dict = {}
    outlier_mask: np.ndarray | None = None
    if cleanup:
        p, cleanup_report, outlier_mask = smooth_bone_outliers(
            p, parents, list(skel.joints),
            max_rel_dev=float(cleanup.get("max_rel_dev", 0.25)), return_mask=True)

    # 1. Rest pose: median bone length over the clip; the rest directions are
    #    the frame-0 directions, so the skeleton does not stretch.
    rest_offsets = np.zeros((J, 3))
    rest_len = np.zeros(J)
    rest_dir = np.zeros((J, 3))
    for j, par in bones:
        d = p[:, j] - p[:, par]
        rest_len[j] = float(np.median(np.linalg.norm(d, axis=1)))
        rest_dir[j] = _norm(p[0, j] - p[0, par])
    # Optional left/right symmetrization of the limb segment lengths
    # (config skeleton_fit.symmetrize): single-camera depth compression
    # makes the median lengths strongly asymmetric (measured on DOOOOM:
    # upper arm l 0.21 m vs r 0.29 m, thigh l 0.42 vs r 0.35, shin the
    # other way; same pattern on the synthetic/moonwalk clips), which
    # shows in the T-pose rest and hurts retargeting.  Human limb
    # segments are symmetric to ~1 cm.  `pairs` are pulled towards their
    # mean by `strength` (1 = fully symmetric, 0 = old behaviour).
    # `ratio_chains` (opt-in, e.g. the leg thigh+shin) instead average
    # the segment SHARES of each side's total while keeping each side's
    # total length.  Leg symmetrization is NOT on by default: both the
    # full and ratio forms measurably worsened floor penetration on the
    # synthetic regression clips (base foot min -0.8 -> -1.6 cm,
    # feet_cropped -0.9 -> -2.6 cm full / -1.1 cm ratio), while the arm
    # pairs (whose total asymmetry is the artefact) symmetrize with no
    # slide/floor/root change on any regression clip.
    # Weak/derived joints (hand_*, heel, toe, head_top) are excluded:
    # their lengths are not measured limb segments.
    sym_cfg = symmetrize or {}
    if sym_cfg.get("enabled", False):
        strength = float(np.clip(sym_cfg.get("strength", 1.0), 0.0, 1.0))
        if strength > 0.0:
            pairs = sym_cfg.get("pairs")
            if pairs is None:
                pairs = ("hip", "shoulder", "elbow", "wrist")
            for base in pairs:
                ln, rn = f"l_{base}", f"r_{base}"
                if ln in idx and rn in idx:
                    li, ri = idx[ln], idx[rn]
                    mean_len = 0.5 * (rest_len[li] + rest_len[ri])
                    rest_len[li] += strength * (mean_len - rest_len[li])
                    rest_len[ri] += strength * (mean_len - rest_len[ri])
            chains = sym_cfg.get("ratio_chains") or ()
            for chain in chains:
                sides = {}
                for side in ("l", "r"):
                    js = [idx[f"{side}_{b}"] for b in chain
                          if f"{side}_{b}" in idx]
                    if len(js) == len(chain) and rest_len[js].sum() > 0:
                        sides[side] = js
                if len(sides) != 2:
                    continue
                shares = {s: rest_len[js] / rest_len[js].sum()
                          for s, js in sides.items()}
                mean_share = 0.5 * (shares["l"] + shares["r"])
                for side, js in sides.items():
                    total = rest_len[js].sum()
                    target = total * ((1.0 - strength) * shares[side]
                                      + strength * mean_share)
                    rest_len[js] = target
    # Calibration profile (mocap.calibration): measured/A-pose bone lengths
    # win over the clip median.  None (no profile) = previous behaviour.
    if bone_lengths:
        for name, length in bone_lengths.items():
            if name in idx and float(length) > 0:
                rest_len[idx[name]] = float(length)
    for j, par in bones:
        rest_offsets[j] = rest_dir[j] * rest_len[j]
    rest = np.zeros((J, 3))
    for j, par in bones:
        rest[j] = rest[par] + rest_offsets[j]
    rest -= rest[0]

    twist_refs = {j: _twist_ref(rest, idx, skel.joints[j]) for j in range(J)}
    twist_refs = {j: v for j, v in twist_refs.items()
                  if v is not None and np.linalg.norm(v) > _EPS}

    def root_frame(points: np.ndarray) -> np.ndarray | None:
        """Orthonormal root frame from the pelvis -> thorax chain and the hip
        line (Gram-Schmidt, right-handed)."""
        if not all(n in idx for n in ("pelvis", "thorax", "l_hip", "r_hip")):
            return None
        v1 = points[idx["thorax"]] - points[idx["pelvis"]]
        v2 = points[idx["l_hip"]] - points[idx["r_hip"]]
        return _ortho_frame(v1, v2)

    rest_root = root_frame(rest)

    # Twist/branch reference source per frame: measured points where the
    # reference joints are trustworthy, otherwise the BELIEF (rest pose placed
    # by the previous frame's rotations).  A bone-length outlier joint (see
    # cleanup) is exactly a joint whose twist reference would be garbage
    # (e.g. an elbow whose wrist collapsed by 73%); its value is not used for
    # the twist on that frame.  The belief is used when the cleanup is ON
    # (before, the cleaned positions filled the outlier, which could still
    # flip the parent's twist sign); with cleanup off or no outliers every
    # frame uses the measured points.
    use_belief = bool(cleanup is not None and outlier_mask is not None and outlier_mask.any())
    world = np.zeros((T, J, 3, 3))  # world rotation carried by each joint
    prev_root = np.eye(3)
    prev_world = np.tile(np.eye(3), (J, 1, 1))
    for t in range(T):
        tgt = p[t]
        # ---- root: pose-to-pose frame rotation --------------------------
        root_R = None
        if rest_root is not None:
            cur_root = root_frame(tgt)
            if cur_root is not None:
                root_R = cur_root @ rest_root.T
        if root_R is None:
            # degenerate root frame: swing the torso chain, keep previous roll
            if all(n in idx for n in ("pelvis", "thorax")):
                r1 = _norm(rest[idx["thorax"]] - rest[idx["pelvis"]])
                c1 = _norm(tgt[idx["thorax"]] - tgt[idx["pelvis"]])
                root_R = _min_rot(r1, c1) @ prev_root
            else:
                root_R = prev_root
        prev_root = root_R
        # Convention shared with _fk, the BVH writer and the reader:
        #   pos[j] = pos[par] + world[j] @ rest_offset[j]
        #   world[j] = world[par] @ local[j]
        # so world[j] is the rotation taking rest_dir[j] to the measured
        # direction u_j (plus a branch-vector twist), and the local rotation
        # written to the BVH is world[par]^T @ world[j].
        w = world[t]
        w[0] = root_R
        if use_belief:
            # belief: rest pose transformed by the previous frame's world
            # rotations (root placed at the pelvis), only used as a twist
            # reference for frames/joints whose measured one is not safe
            belief = np.zeros_like(rest)
            for j, par in bones:
                belief[j] = belief[par] + prev_world[j] @ rest_offsets[j]
            ref_ok = ~outlier_mask[t]
        # Twist reference per joint: the measured points, unless the twist
        # reference of that joint is built from a joint that is untrustworthy
        # on this frame (a bone-length outlier such as a collapsed wrist);
        # then the lower-order belief (the rest pose placed by the previous
        # frame's world rotations) supplies the missing point in a reference
        # vector that is otherwise measured, and the bone roll comes from
        # that vector.  The roll of a bone never affects the positions of its
        # children (they hang off the child joint's own rotation), so the
        # fit error is unchanged; what changes is that a garbage lever arm
        # can no longer flip an arm's roll by up to 144 deg in one frame;
        # a joint without such a bad reference is fitted exactly as before.
        for j, par in bones:
            u_dir = _norm(tgt[j] - tgt[par])
            Rj = _min_rot(rest_dir[j], u_dir)
            if j in twist_refs:
                if use_belief and _ref_unsafe(skel.joints[j], idx, ref_ok):
                    cv = _twist_ref_belief(tgt, belief, ref_ok, idx, skel.joints[j])
                else:
                    cv = _twist_ref(tgt, idx, skel.joints[j])
                if cv is not None and np.linalg.norm(cv) > _EPS:
                    # near-straight limbs: blend the noisy bend-plane normal
                    # towards the previous roll so the twist does not spin
                    cv = _blend_twist(cv, twist_refs[j], u_dir, prev_world[j],
                                      lo, hi)
                if cv is not None and np.linalg.norm(cv) > _EPS:
                    Rj = _twist_align(Rj, twist_refs[j], cv, u_dir)
            w[j] = _unit_world(Rj)
        prev_world = w
    loc = _local_from_world(world, parents)

    # 2. optional post-fit smoothing in quaternion space, applied to the
    #    WORLD rotations (smoothing local rotations accumulates the error
    #    down deep chains: measured 11 cm vs 5.5 cm on the RTMPose output of
    #    the synthetic clip), then converted back to local rotations
    #    (`_filter_world_rotations` only ever feeds world matrices to the
    #    quaternion filters and converts the result to local once).
    smooth_info: dict = {"type": "none"}
    if smooth and smooth.get("type", "none") not in (None, "none", ""):  # smoothing on
        loc = _filter_world_rotations(world, parents, smooth, fps)
        smooth_info = {"type": smooth.get("type", "one_euro")}
        for k in ("window", "polyorder", "min_cutoff", "beta", "d_cutoff", "despike_deg",
                  "max_step_deg"):
            if k in smooth:
                smooth_info[k] = smooth[k]
        # hard cap on the per-frame LOCAL rotation step so no channel turns
        # by more than `max_step_deg` (default 59) in one frame
        loc = _limit_local_steps(loc, max_deg=float((smooth or {}).get("max_step_deg", 59.0)))

    euler_raw = matrix_to_euler(loc, skel.channels)
    # continuous Euler output: per joint and frame the equivalent triple
    # closest to the previous frame (both Tait-Bryan solutions plus +-2*pi
    # shifts), so a rotation passing gimbal lock no longer makes a channel
    # jump by ~180 deg (raw steps up to 169 deg/frame on dance_street.mp4
    # while the true rotation step stayed <= 23.5 deg)
    euler = continuous_euler(euler_raw, skel.channels,
                             max_half_step_deg=float(euler_max_step_deg(smooth, cleanup, fps)))

    # root path: explicit (root-motion estimate) or the measured root joint
    if root_translation is None:
        root_path = p[:, 0].copy()
        target = p.copy()
    else:
        root_path = np.asarray(root_translation, dtype=np.float64).copy()
        # positions are root-relative; shift the targets by the root path so
        # FK and fit errors include the estimated root motion
        target = p + root_path[:, None, :]
    fitted = _fk_batch(euler, rest_offsets, skel, root_path)
    fit_err = np.linalg.norm(fitted - target, axis=2) * 100.0
    err = float(fit_err.mean())
    per_joint = {skel.joints[j]: float(fit_err[:, j].mean()) for j in range(J)}
    measured = np.stack([np.linalg.norm(p[:, j] - p[:, par], axis=1) for j, par in bones], axis=1)
    stretch = float(np.mean(measured / np.maximum(rest_len[1:], _EPS)))
    return FitResult(
        offsets=rest_offsets, rest=rest, euler=euler,
        root_translation=root_path, positions=fitted, target=target,
        fit_error_cm=err, stretch_ratio=stretch, per_joint_cm=per_joint,
        cleanup=cleanup_report, smooth=smooth_info,
    )
