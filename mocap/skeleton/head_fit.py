"""Head/neck rotation from FaceLandmarker facial transformation matrices.

The body fit already aligns each joint's offset to the measured 2D-pose
direction but cannot observe head yaw (twist about the neck->head bone).
FaceLandmarker gives a 3D head rotation R_face (world axes).  We apply it
while preserving the body-fit positions:
  - head: twist about the rest neck->head axis (position unchanged) plus the
    face forward direction (the twist angle aligns the face forward vector
    projected perpendicular to the neck->head axis);
  - head_top: world rotation follows R_face (pitch/roll; leaf joint);
  - neck: takes `neck_blend` of the head twist about the rest thorax->neck
    axis (also position-preserving).
Frames where the face is not valid blend towards the body fit by the face
weight computed in postprocess_face.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .definition import SkeletonDef
from .fit import FitResult, _fk, _rot_about, _norm
from .rotations import continuous_euler, euler_to_matrix, matrix_to_euler
from .smoothing import matrix_from_quat, quat_from_matrix, slerp


def _world_from_local(fit: FitResult, skel: SkeletonDef) -> np.ndarray:
    loc = euler_to_matrix(fit.euler, skel.channels)
    T, J = loc.shape[:2]
    W = np.empty_like(loc)
    for j in range(J):
        p = skel.parents[j]
        W[:, j] = loc[:, j] if p < 0 else W[:, p] @ loc[:, j]
    return W


def _perp(v: np.ndarray, axis: np.ndarray) -> np.ndarray | None:
    w = v - axis * float(np.dot(v, axis))
    n = float(np.linalg.norm(w))
    return w / n if n > 1e-6 else None


def apply_face(fit: FitResult, face: dict, cfg: dict, skel_body: SkeletonDef) -> tuple[FitResult, dict]:
    """Apply face-derived head orientation to the body fit (positions of the
    neck and head stay fixed; head_top follows the face pitch/roll)."""
    fcfg = cfg.get("tracking", {}).get("face", {}) or {}
    neck_blend = float(fcfg.get("neck_blend", 0.5))
    max_twist_deg = float(fcfg.get("max_twist_deg", 45.0))
    idx = {n: i for i, n in enumerate(skel_body.joints)}
    head_i, neck_i, top_i, thorax_i = idx["head"], idx["neck"], idx["head_top"], idx["thorax"]
    W = _world_from_local(fit, skel_body)
    T = fit.euler.shape[0]
    rest_head_axis = _norm(fit.offsets[head_i])
    rest_neck_axis = _norm(fit.offsets[neck_i])
    rest_fwd = np.array([0.0, 0.0, 1.0])
    ref = _perp(rest_fwd, rest_head_axis)
    if ref is None:
        ref = _perp(np.array([1.0, 0.0, 0.0]), rest_head_axis)
    weight = np.asarray(face.get("weight", np.zeros(T)), dtype=np.float64)
    rot_face = np.asarray(face.get("rotation", np.tile(np.eye(3), (T, 1, 1))), dtype=np.float64)
    n_override = 0
    max_twist = 0.0
    for t in range(T):
        w = float(weight[t])
        if w <= 0.0:
            continue
        Rf = rot_face[t]
        W_head_b = W[t, head_i]
        u = W_head_b @ rest_head_axis
        pred = _perp(W_head_b @ ref, u)
        meas = _perp(Rf @ ref, u)
        if pred is None or meas is None:
            continue
        # nearest twist angle only: an axial direction cannot distinguish a
        # rotation by theta from theta + 180 deg; a residual ~180 deg error on
        # a joint whose bone points along the axis means the head is turning
        # (mostly a yaw ambiguity, not a real twist) and is clamped
        theta = float(np.arctan2(np.dot(u, np.cross(pred, meas)), np.dot(pred, meas))) * w
        twist_cap = np.radians(max_twist_deg)
        theta = float(np.clip(theta, -twist_cap, twist_cap))
        max_twist = max(max_twist, abs(float(np.degrees(theta))))
        W[t, head_i] = _rot_about(u, theta) @ W_head_b
        # neck takes neck_blend of the head twist about its own bone axis
        # (local rotation, so the neck twist adds to the head's world twist)
        W[t, neck_i] = W[t, neck_i] @ _rot_about(rest_neck_axis, neck_blend * theta)
        # head_top follows the face orientation (pitch/roll), blended by w
        q_b = quat_from_matrix(W[t, top_i])
        q_f = quat_from_matrix(Rf)
        if w < 1.0:
            q_n = slerp(q_b, q_f, w)
        else:
            q_n = q_f
        if float(np.dot(q_n, q_b)) < 0:
            q_n = -q_n
        W[t, top_i] = matrix_from_quat(q_n)
        n_override += 1
    loc = np.empty_like(W)
    for j in range(skel_body.n):
        p = skel_body.parents[j]
        loc[:, j] = W[:, j] if p < 0 else np.swapaxes(W[:, p], -1, -2) @ W[:, j]
    euler_raw = matrix_to_euler(loc, skel_body.channels)
    euler = continuous_euler(euler_raw, skel_body.channels,
                             max_half_step_deg=float(cfg.get("skeleton_fit", {}).get("smooth", {}).get("rotation_limit_deg", 60.0)))
    root = fit.root_translation
    fitted = np.stack([_fk(euler[t], fit.offsets, skel_body, root[t]) for t in range(T)])
    err = np.linalg.norm(fitted - fit.target, axis=2) * 100.0
    per_joint = {skel_body.joints[j]: float(err[:, j].mean()) for j in range(skel_body.n)}
    rep = {"rotation_override_frames": int(n_override),
           "max_twist_deg": float(max_twist), "neck_blend": neck_blend}
    fit2 = replace(fit, euler=euler, positions=fitted,
                   fit_error_cm=float(err.mean()), per_joint_cm=per_joint,
                   head_report=rep)
    return fit2, rep
