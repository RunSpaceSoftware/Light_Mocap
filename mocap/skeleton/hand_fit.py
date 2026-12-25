"""Fit wrist orientation and finger rotations from tracked hand landmarks.

Takes the body FitResult (24 joints) plus the temporally filled hand tracks
(world_rel = 21 landmarks in world axes relative to the wrist) and either:
  - `fingers: false` (default): tracked palm orientation on hand_l/hand_r
    plus a constant relaxed finger pose (slight natural curl from
    tracking.hands.relaxed_pose) on the extended 64-joint skeleton, so a
    skinned character shows natural hands that follow the palm.  Finger
    tracking from one camera is unreliable when hands are small in frame
    (DOOOOM: ~19-22 px wrist->MCP in the analysis frame), hence opt-in.
    (The old palm-only mode rotated the wrist joint about the forearm; the
    standard-BVH conversion then moved that twist onto the exported elbow
    bone, doubling its rotation step.  Palm orientation now lives on the
    hand joint in both modes.)
  - `fingers: true`: fits hand_l + tracked finger rotations with
    anatomical limits on the same 64-joint skeleton.

Finger rotations are swing + twist from the hand-plane frame, decomposed in
the canonical hand basis (flexion about lateral x, abduction about palm
normal z, twist about the bone dropped to 0), clamped to the anatomical
limits in config.yaml, smoothed in quaternion space (Savitzky-Golay tangent
space) and step-capped.  Euler angles are converted to continuous triples in
the unchanged ZXY channel order.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .definition import SkeletonDef
from .fit import (FitResult, _fk, _fk_batch, _limit_local_steps, _min_rot, _norm, _twist_align, _rot_about,
                  _min_rot_v, _twist_align_v)
from .hand_model import (
    FINGERS, FINGER_LANDMARKS, PALM_LANDMARKS, SEG_NAMES,
    all_finger_joints, default_hand_local, frame_from_forearm, hand_frame,
    landmarks_to_local,
)
from .rotations import continuous_euler, euler_to_matrix, matrix_to_euler
from .smoothing import (
    matrix_from_quat, quat_from_matrix, savgol_quat, slerp,
)
from .wrist_fit import finger_foreshorten, fit_wrist_series, limit_steps, wrist_cfg
from ..tracking.hands import (
    STATE_BLEND, STATE_FADED, STATE_PREDICTED, STATE_TRACKED,
)

STATE_ACTIVE = (STATE_TRACKED, STATE_PREDICTED, STATE_BLEND)


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    """Indices of contiguous True runs in a boolean mask."""
    idx = np.nonzero(mask)[0]
    if not len(idx):
        return []
    splits = np.nonzero(np.diff(idx) > 1)[0] + 1
    return [r for r in np.split(idx, splits)]


def _blend_returns(n_sm: np.ndarray, state: np.ndarray, hcfg: dict) -> np.ndarray:
    """Ease the hand in after a gap so a returning hand never pops: the
    first `blend_frames` frames after a non-active frame blend by SLERP from
    the relaxed hand pose (rotation identity relative to the rest hand) to
    the tracked pose."""
    blend = max(int(hcfg.get("blend_frames", 4)), 1)
    out = n_sm.copy()
    T = len(state)
    active = np.isin(state, STATE_ACTIVE)
    q_rest = quat_from_matrix(np.broadcast_to(np.eye(3), (21, 3, 3)))
    for t in range(T):
        if not active[t]:
            continue
        k = 0
        while k < blend and t - k - 1 >= 0 and not active[t - k - 1] and state[t - k - 1] != STATE_FADED:
            k += 1
        if k == 0:
            continue
        a = min(1.0, float(k + 1) / float(blend + 1))
        q_t = quat_from_matrix(out[t])
        q_b = slerp(q_rest, q_t, a)
        out[t] = matrix_from_quat(q_b)
    return out


def extended_skeleton(base_skel_cfg: dict) -> SkeletonDef:
    """Body skeleton + 40 finger joints (left then right), channel order
    unchanged, parents before children."""
    joints = list(base_skel_cfg["joints"])
    parents = [joints.index(base_skel_cfg["parents"][j]) if base_skel_cfg["parents"][j] != -1 else -1
               for j in joints]
    for name, parent, _lm, _finger, _seg in all_finger_joints():
        if name in joints:
            continue
        joints.append(name)
        parents.append(joints.index(parent))
    return SkeletonDef(base_skel_cfg.get("name", "skeleton"), tuple(joints),
                       tuple(parents), base_skel_cfg.get("channels", "ZXY"))


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _decompose_flex_abduct(R: np.ndarray) -> tuple[float, float]:
    """(abduction about z, flexion about x) of R = Rz(a) @ Rx(f) (twist
    dropped), returning angles in radians."""
    sf = float(np.clip(R[2, 1], -1.0, 1.0))
    f = float(np.arcsin(sf))
    cf = float(np.cos(f))
    if abs(cf) > 1e-4:
        a = float(np.arctan2(-R[0, 1], R[1, 1]))
    else:
        a = float(np.arctan2(R[1, 0], R[0, 0]))
    return a, f


def _clamp_hinge_v(R_hand: np.ndarray, lo_deg: float, hi_deg: float) -> np.ndarray:
    """Vectorised `_clamp_hinge` over (..., 3, 3)."""
    f = np.degrees(np.arctan2(R_hand[..., 2, 1], R_hand[..., 1, 1]))
    f = np.clip(f, lo_deg, hi_deg)
    a = np.radians(f)
    c, s_ = np.cos(a), np.sin(a)
    out = np.zeros(R_hand.shape)
    out[..., 0, 0] = 1.0
    out[..., 1, 1], out[..., 1, 2] = c, -s_
    out[..., 2, 1], out[..., 2, 2] = s_, c
    return out


def _clamp_flex_abduct_v(R_hand: np.ndarray, flex_lim, abduct_lim) -> np.ndarray:
    """Vectorised `_clamp_flex_abduct` over (..., 3, 3)."""
    sf = np.clip(R_hand[..., 2, 1], -1.0, 1.0)
    f = np.arcsin(sf)
    cf = np.cos(f)
    big = np.abs(cf) > 1e-4
    a = np.where(big, np.arctan2(-R_hand[..., 0, 1], R_hand[..., 1, 1]),
                 np.arctan2(R_hand[..., 1, 0], R_hand[..., 0, 0]))
    f = np.degrees(f)
    a = np.degrees(a)
    fc = np.clip(f, flex_lim[0], flex_lim[1])
    ac = np.clip(a, abduct_lim[0], abduct_lim[1])
    fr, ar = np.radians(fc), np.radians(ac)
    cz, sz = np.cos(ar), np.sin(ar)
    cx, sx = np.cos(fr), np.sin(fr)
    Rz = np.zeros(R_hand.shape)
    Rz[..., 0, 0], Rz[..., 0, 1] = cz, -sz
    Rz[..., 1, 0], Rz[..., 1, 1] = sz, cz
    Rz[..., 2, 2] = 1.0
    Rx = np.zeros(R_hand.shape)
    Rx[..., 0, 0] = 1.0
    Rx[..., 1, 1], Rx[..., 1, 2] = cx, -sx
    Rx[..., 2, 1], Rx[..., 2, 2] = sx, cx
    return Rz @ Rx


def _cap_flex_deg_v(R_hand: np.ndarray, kind: str, cap_deg: float) -> np.ndarray:
    """Vectorised `_cap_flex_deg` over (..., 3, 3): only the elements that
    exceed the cap are changed (the others keep their exact rotation)."""
    out = R_hand.copy()
    if kind == "fa":
        sf = np.clip(R_hand[..., 2, 1], -1.0, 1.0)
        f = np.arcsin(sf)
        cf = np.cos(f)
        a = np.where(np.abs(cf) > 1e-4, np.arctan2(-R_hand[..., 0, 1], R_hand[..., 1, 1]),
                     np.arctan2(R_hand[..., 1, 0], R_hand[..., 0, 0]))
        over = np.degrees(f) > cap_deg
        if over.any():
            ao = a[over]
            cz, sz = np.cos(ao), np.sin(ao)
            cx, sx = np.cos(np.radians(cap_deg)), np.sin(np.radians(cap_deg))
            Rz = np.zeros((ao.shape[0], 3, 3))
            Rz[:, 0, 0], Rz[:, 0, 1] = cz, -sz
            Rz[:, 1, 0], Rz[:, 1, 1] = sz, cz
            Rz[:, 2, 2] = 1.0
            Rx = np.zeros((ao.shape[0], 3, 3))
            Rx[:, 0, 0] = 1.0
            Rx[:, 1, 1], Rx[:, 1, 2] = cx, -sx
            Rx[:, 2, 1], Rx[:, 2, 2] = sx, cx
            out[over] = Rz @ Rx
        return out
    f = np.degrees(np.arctan2(R_hand[..., 2, 1], R_hand[..., 1, 1]))
    over = f > cap_deg
    if over.any():
        cx, sx = np.cos(np.radians(cap_deg)), np.sin(np.radians(cap_deg))
        Rx = np.zeros((int(over.sum()), 3, 3))
        Rx[:, 0, 0] = 1.0
        Rx[:, 1, 1], Rx[:, 1, 2] = cx, -sx
        Rx[:, 2, 1], Rx[:, 2, 2] = sx, cx
        out[over] = Rx
    return out


def _clamp_hinge(R_hand: np.ndarray, lo_deg: float, hi_deg: float) -> np.ndarray:
    f = float(np.degrees(np.arctan2(R_hand[2, 1], R_hand[1, 1])))
    f = float(np.clip(f, lo_deg, hi_deg))
    return _rx(np.radians(f))


def _clamp_flex_abduct(R_hand: np.ndarray, flex_lim, abduct_lim) -> np.ndarray:
    a, f = _decompose_flex_abduct(R_hand)
    f = float(np.degrees(f))
    a = float(np.degrees(a))
    fc = float(np.clip(f, flex_lim[0], flex_lim[1]))
    ac = float(np.clip(a, abduct_lim[0], abduct_lim[1]))
    return _rz(np.radians(ac)) @ _rx(np.radians(fc))


def _cap_flex_deg(R_hand: np.ndarray, kind: str, cap_deg: float) -> np.ndarray:
    """Limit the finger FLEXION angle (not abduction/deviation) to cap_deg."""
    if kind == "fa":
        a, f = _decompose_flex_abduct(R_hand)
        if float(np.degrees(f)) > cap_deg:
            return _rz(a) @ _rx(np.radians(cap_deg))
        return R_hand
    f = float(np.degrees(np.arctan2(R_hand[2, 1], R_hand[1, 1])))
    if f > cap_deg:
        return _rx(np.radians(cap_deg))
    return R_hand


def _limits_for(seg: str, finger: str, lim: dict) -> tuple[str, tuple]:
    """Which anatomical limit applies to the node carrying segment `seg`:
    the node at landmark k rotates the bone from landmark k-1 to k, so its
    joint is the anatomical joint at landmark k-1 (MCP for the proximal
    phalanx node, PIP for the middle phalanx node, DIP for the distal node)."""
    is_thumb = finger == "thumb"
    if not is_thumb:
        if seg in ("mcp", "pip"):
            mf = tuple(lim.get("finger_mcp_flex", (-20, 90)))
            ma = tuple(lim.get("finger_mcp_abduct", (-25, 25)))
            return "fa", (mf, ma)
        if seg == "dip":
            return "hinge", tuple(lim.get("finger_pip_flex", (-5, 110)))
        return "hinge", tuple(lim.get("finger_dip_flex", (-5, 80)))
    if seg in ("cmc", "mcp"):
        cf = tuple(lim.get("thumb_cmc_flex", (-30, 60)))
        ca = tuple(lim.get("thumb_cmc_abduct", (-40, 50)))
        return "fa", (cf, ca)
    if seg == "ip":
        return "hinge", tuple(lim.get("thumb_mcp_flex", (-10, 60)))
    return "hinge", tuple(lim.get("thumb_ip_flex", (-15, 80)))


def _canonical_rest(side: str, world_rel: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Rest hand landmarks in the local hand frame (21, 3).  Palm points come
    from the median tracked hand (rigid); finger segments are straight at
    rest with median tracked bone lengths; without enough detections the
    default open hand is used."""
    n_det = int(detected.sum())
    fallback = default_hand_local(side, 0.0)
    if n_det < 3:
        return fallback
    idx = np.nonzero(detected)[0]
    Fs = []
    locals_ = []
    for t in idx:
        pts = world_rel[t]
        if not np.isfinite(pts).all():
            continue
        F = hand_frame(pts, side)
        loc = landmarks_to_local(pts, side)
        if np.isfinite(loc).all():
            Fs.append(F)
            locals_.append(loc)
    if len(locals_) < 3:
        return fallback
    loc = np.stack(locals_)                          # (N, 21, 3)
    med = np.median(loc, axis=0)                     # (21, 3)
    rest = fallback.copy()
    for lm in PALM_LANDMARKS:
        rest[lm] = med[lm]
    rest[0] = 0.0
    # thumb CMC (lm1) from the median; its chain follows the median thumb
    # direction with median segment lengths
    rest[1] = med[1]
    def seg_len(a: int, b: int) -> float:
        d = np.linalg.norm(loc[:, b] - loc[:, a], axis=1)
        m = float(np.median(d))
        return m if m > 1e-4 else float(np.linalg.norm(fallback[b] - fallback[a]))
    # thumb chain 1->2->3->4
    tdir = med[2] - med[1]
    nt = float(np.linalg.norm(tdir))
    if nt < 1e-5:
        tdir = fallback[2] - fallback[1]
        nt = max(float(np.linalg.norm(tdir)), 1e-6)
    tdir = tdir / nt
    p = rest[1].copy()
    for k, (a, b) in enumerate(((1, 2), (2, 3), (3, 4))):
        p = p + tdir * seg_len(a, b)
        rest[b] = p
    # fingers: straight along +y from each MCP with median bone lengths
    for finger in ("index", "middle", "ring", "pinky"):
        mcp = rest[FINGER_LANDMARKS[finger][0]].copy()
        mcp[2] = med[FINGER_LANDMARKS[finger][0], 2]
        rest[FINGER_LANDMARKS[finger][0]] = mcp
        p = mcp.copy()
        for k, (a, b) in enumerate(zip(FINGER_LANDMARKS[finger][:-1],
                                       FINGER_LANDMARKS[finger][1:])):
            p = p + np.array([0.0, seg_len(a, b), 0.0])
            rest[b] = p
    return rest


def _body_world_rotations(fit: FitResult, skel: SkeletonDef) -> np.ndarray:
    T, J = fit.euler.shape[:2]
    loc = euler_to_matrix(fit.euler, skel.channels)   # (T, J, 3, 3)
    W = np.empty_like(loc)
    for j in range(J):
        p = skel.parents[j]
        W[:, j] = loc[:, j] if p < 0 else W[:, p] @ loc[:, j]
    return W


def _rotate_about_axis(R: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """R_new = Rot_world(axis, angle) @ R."""
    return _rot_about(axis, angle) @ R


def _twist_angles(world_rel: np.ndarray, side: str, w_body_wrist: np.ndarray,
                  rest_dir_rest: np.ndarray, n_rest: np.ndarray,
                  u_meas: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Signed wrist twist (radians) about the forearm axis that aligns the
    predicted palm normal with the measured palm normal."""
    T = len(world_rel)
    ang = np.zeros(T)
    for t in range(T):
        if weights[t] <= 0.0:
            continue
        F = hand_frame(world_rel[t], side)
        n_meas = F[:, 2]
        u = u_meas[t]
        if np.linalg.norm(u) < 1e-6:
            continue
        # predicted palm normal from the body-fit wrist rotation
        pred = w_body_wrist[t] @ n_rest
        p0 = pred - u * float(np.dot(u, pred))
        pm = n_meas - u * float(np.dot(u, n_meas))
        if np.linalg.norm(p0) < 1e-6 or np.linalg.norm(pm) < 1e-6:
            continue
        p0 /= np.linalg.norm(p0)
        pm /= np.linalg.norm(pm)
        a = float(np.arctan2(np.dot(u, np.cross(p0, pm)), np.dot(p0, pm)))
        ang[t] = a * float(weights[t])
    # smooth the twist angle (1D) in the same Savitzky-Golay window
    return ang


def _smooth_angle(a: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    if window < 3 or len(a) < 3:
        return a
    if window % 2 == 0:
        window += 1
    if window <= 2 * polyorder + 1:
        polyorder = max(1, (window - 1) // 2 - 1)
    from scipy.signal import savgol_filter
    return savgol_filter(a, window_length=min(window, len(a) if len(a) % 2 else len(a) - 1),
                         polyorder=polyorder, mode="interp")


def _rest_state_weights(state: np.ndarray, hcfg: dict) -> np.ndarray:
    w = np.zeros(len(state))
    for t, st in enumerate(state):
        if st in STATE_ACTIVE:
            w[t] = 1.0
        elif st == STATE_FADED:
            w[t] = 0.5
    return w


def apply_hands(fit: FitResult, tracks: dict, cfg: dict, fps: float,
                base_skel_cfg: dict, skel_body: SkeletonDef) -> tuple[FitResult, dict]:
    """Apply tracked hands to the body fit.  Returns (new_fit, hand_report)."""
    hcfg = cfg.get("tracking", {}).get("hands", {})
    fingers_on = bool(hcfg.get("fingers", False))
    T = fit.euler.shape[0]
    base_idx = {n: i for i, n in enumerate(skel_body.joints)}
    W_body = _body_world_rotations(fit, skel_body)
    rest_dir = {}
    for j in range(1, skel_body.n):
        rest_dir[j] = _norm(fit.offsets[j])
    tri = base_idx.get("thorax", base_idx.get("pelvis", 0))
    body_center = fit.positions[:, tri]
    wcfg = wrist_cfg(hcfg)
    fore_min = float(wcfg["foreshorten_min"])
    open_chord = float(wcfg["open_chord"])
    open_flex_cap = float(wcfg["open_flex_cap_deg"])
    hold_alpha = float(wcfg["hold_alpha"])
    fore_step = float(wcfg["foreshorten_step_deg"])

    hand_rep = {}
    # ---- per-side preparation: rest geometry, F_rest, wrist orientation ----
    prep = {}
    W_body_wrist = W_body.copy()
    for side in ("l", "r"):
        tr = tracks[side]
        state = tr["state"]
        wr = tr["world_rel"]
        det = tr["detected"]
        rest_local = _canonical_rest(side, wr, det)
        # Calibration profile: scale the whole rest hand so the middle
        # finger (MCP->tip chain, landmarks 9-12) matches the measured
        # finger size.  No profile = unchanged.  Clamped so a bad tape
        # measurement cannot explode the hand.
        _finger_m = (cfg.get("calibration") or {}).get("finger_m")
        if _finger_m:
            _chain = float(sum(np.linalg.norm(rest_local[b] - rest_local[a])
                               for a, b in ((9, 10), (10, 11), (11, 12))))
            if _chain > 1e-6:
                _s = float(np.clip(float(_finger_m) / _chain, 0.7, 1.4))
                rest_local = rest_local * _s
                hand_rep.setdefault("calibration_hand_scale", {})[side] = _s
        w_i, e_i = base_idx[f"{side}_wrist"], base_idx[f"{side}_elbow"]
        forearm_rest = _norm(fit.rest[w_i] - fit.rest[e_i])
        F_rest = frame_from_forearm(forearm_rest)
        # measured forearm direction from the body fit positions (world axes)
        u_meas = fit.positions[:, w_i] - fit.positions[:, e_i]
        norms = np.linalg.norm(u_meas, axis=1, keepdims=True)
        u_meas = u_meas / np.maximum(norms, 1e-9)
        weights = (np.asarray(tr["weight"], dtype=np.float64)
                   if "weight" in tr else _rest_state_weights(state, hcfg))
        F_meas = np.stack([hand_frame(wr[t], side) for t in range(T)])
        pts2d = tr.get("pts2d")
        if pts2d is None:
            ratio = np.ones(T)
        else:
            ratio, _raw = finger_foreshorten(np.asarray(pts2d, dtype=np.float64), wr)
        s_i = base_idx[f"{side}_shoulder"]
        upper_dir = fit.positions[:, e_i] - fit.positions[:, s_i]
        upper_dir = upper_dir / np.maximum(
            np.linalg.norm(upper_dir, axis=1, keepdims=True), 1e-9)
        wres = fit_wrist_series(
            F_meas, F_rest, W_body[:, w_i], u_meas, weights,
            np.asarray(det, dtype=bool), np.asarray(state), ratio,
            fit.positions[:, w_i], body_center, hcfg,
            side=side, upper_dir=upper_dir)
        prep[side] = {"rest_local": rest_local, "F_rest": F_rest, "w_i": w_i,
                      "e_i": e_i, "rest_local_forearm": forearm_rest,
                      "wrist": wres, "foreshorten": ratio, "pts2d": pts2d}
        psi = wres["psi_deg"]
        hand_rep[side] = {
            "twist_max_deg": float(np.max(np.abs(psi))) if T else 0.0,
            "twist_mean_abs_deg": float(np.mean(np.abs(psi))) if T else 0.0,
            "rest_landmarks_local_m": rest_local.tolist(),
            "wrist": dict(wres["flags"]),
        }

    # body world rotations: the body wrist keeps the body-fit orientation;
    # the hand joint (child of the wrist) carries the measured wrist
    # orientation (twist + flexion + deviation) in its local rotation
    loc_body = np.empty_like(W_body)
    for j in range(skel_body.n):
        p = skel_body.parents[j]
        loc_body[:, j] = W_body_wrist[:, j] if p < 0 else np.swapaxes(W_body_wrist[:, p], -1, -2) @ W_body_wrist[:, j]

    # ---- extended skeleton -------------------------------------------------
    skel_ext = extended_skeleton(base_skel_cfg)
    J = skel_ext.n
    ext_idx = {n: i for i, n in enumerate(skel_ext.joints)}
    off = np.zeros((J, 3))
    off[:skel_body.n] = fit.offsets
    target = np.zeros((T, J, 3))
    target[:, :skel_body.n] = fit.target
    local = np.zeros((T, J, 3, 3))
    local[:, :skel_body.n] = loc_body
    local[:, :, :, :] = np.eye(3)
    # fill body local rotations (the loop above only wrote off[:skel_body.n])
    loc_body_full = loc_body
    local[:, :skel_body.n] = loc_body_full

    hand_frames = {}
    for side in ("l", "r"):
        tr = tracks[side]
        wr = tr["world_rel"]
        state = tr["state"]
        p = prep[side]
        F_rest = p["F_rest"]
        rest_local = p["rest_local"]
        w_i = p["w_i"]
        wres = p["wrist"]
        ratio = p["foreshorten"]
        hand_i = base_idx[f"hand_{side}"]
        palm_center_local = rest_local[list(PALM_LANDMARKS)].mean(axis=0)
        # rest offsets in rest-world coordinates
        off[hand_i] = F_rest @ palm_center_local
        defs = [d for d in all_finger_joints() if d[0].startswith(side + "_")]
        lm_parent = {f"hand_{side}": None}
        for name, parent, lm, finger, seg in defs:
            pl = palm_center_local if parent == f"hand_{side}" else rest_local[lm_parent[parent]]
            off[ext_idx[name]] = F_rest @ (rest_local[lm] - pl)
            lm_parent[name] = lm
        # rest positions of the extended joints (parent-first order)
        # local rotations of hand + finger joints
        hand_names = [f"hand_{side}"] + [d[0] for d in defs]
        n_local = np.zeros((T, 21, 3, 3))   # hand_l + 20 finger joints
        n_fing = len(defs)
        pts2d = p.get("pts2d")
        cur_pts = None if pts2d is None else np.asarray(pts2d, dtype=np.float64)
        # 2D curl metrics per frame (chords only: used for the flex cap)
        curls_chord = np.ones((T, n_fing))
        if cur_pts is not None:
            from ..tracking.hands import hand_curl_metrics

            for t in range(T):
                cu = hand_curl_metrics(cur_pts[t], hcfg)
                ch = cu.get("chord") or {}
                for k in range(n_fing):
                    curls_chord[t, k] = float(ch.get(defs[k][3], 1.0))
        defs_idx = {nm: k for k, (nm, *_rest) in enumerate(defs)}

        # ---- vectorised finger fit (same math as the per-frame loop) ---
        # d_meas / d_rest for every frame and finger joint
        # rest bone directions (metres, hand-canvas frame before F_rest):
        # the rest offsets are built from `rest_local` (landmarks_to_local
        # frame) above, the loop used _norm(off[ext_idx[name]]) directly
        d_rest_v = np.stack([_norm(off[ext_idx[nm]]) for nm, *_ in defs])        # (K, 3)
        lm_idx = np.array([lm for _nm, _par, lm, _f, _s in defs], dtype=int)
        # finger joints parented to the hand measure from the palm centre
        # (mean of PALM_LANDMARKS), not from landmark 0 (the wrist)
        palm_ref = wr[:, list(PALM_LANDMARKS), :].mean(axis=1)          # (T, 3)
        wr_p = np.empty((T, n_fing, 3))
        for k, (_nm, _par, _lm, _f, _s) in enumerate(defs):
            wr_p[:, k] = palm_ref if _par == f"hand_{side}" else wr[:, lm_parent[_par]]
        # parent of finger joint k inside the 21-node local array: hand = 0,
        # finger joint index = 1 + parent index in defs
        par_local = np.array([0 if _par == f"hand_{side}" else 1 + defs_idx[_par]
                              for _nm, _par, _lm, _f, _s in defs], dtype=int)
        dm_raw = wr[:, lm_idx, :] - wr_p
        d_meas = dm_raw / np.maximum(np.linalg.norm(dm_raw, axis=-1, keepdims=True), 1e-300)
        d_meas = np.where(np.linalg.norm(dm_raw, axis=-1, keepdims=True) > 1e-9, d_meas, 0.0)
        R_sw = _min_rot_v(d_rest_v[None], d_meas)                # (T, K, 3, 3)
        R_j = _twist_align_v(R_sw, F_rest[:, 0][None, None, :], wres["F_used"][:, None, :, 0], d_meas)
        F_used = wres["F_used"]                                  # (T, 3, 3)
        # finger chain, parent first: parent_W[name] = parent_W[parent] @ Lc where
        # Lc = F_rest Lh2 F_rest^T; each joint is held on foreshortened frames
        # BEFORE it feeds its children (same order as the per-frame loop)
        parent_W_all = np.empty((T, 21, 3, 3))
        parent_W_all[:, 0] = wres["hand_world"]
        Lh_all = np.empty((T, n_fing, 3, 3))
        fore_mask = ratio < fore_min
        for k in range(n_fing):
            pw = parent_W_all[:, par_local[k]]
            L = np.swapaxes(pw, -1, -2) @ R_j[:, k]
            Lh = F_rest.T @ L @ F_rest
            nm, par, lm, finger, seg = defs[k]
            kind, lim = _limits_for(seg, finger, hcfg.get("limits", {}) or {})
            if kind == "fa":
                Lh2 = _clamp_flex_abduct_v(Lh, lim[0], lim[1])
            else:
                Lh2 = _clamp_hinge_v(Lh, lim[0], lim[1])
            # 2D curl plausibility (vectorised over frames)
            if cur_pts is not None and finger != "thumb":
                chord = curls_chord[:, k]
                over = chord >= open_chord
                if over.any():
                    Lh2[over] = _cap_flex_deg_v(Lh2[over], kind, open_flex_cap)
            Lc = F_rest @ Lh2 @ F_rest.T
            if fore_mask.any():
                prev = np.eye(3)
                for t in range(T):
                    if fore_mask[t]:
                        q0 = quat_from_matrix(prev)
                        q1 = quat_from_matrix(Lc[t])
                        prev = matrix_from_quat(slerp(q0, q1, hold_alpha))
                        Lc[t] = prev
                    else:
                        prev = Lc[t]
            Lh_all[:, k] = Lc
            parent_W_all[:, 1 + k] = pw @ Lc
        n_local[:, 1:] = Lh_all
        n_local[:, 0] = wres["hand_local"]
        if not fingers_on:
            # relaxed natural fingers: constant per-segment flexion in the
            # hand canvas (Rx, curling towards the palm +z), following the
            # tracked palm orientation on hand_l/hand_r
            rp = hcfg.get("relaxed_pose", {}) or {}
            flex_deg = {"mcp": float(rp.get("mcp", 18.0)),
                        "pip": float(rp.get("pip", 26.0)),
                        "dip": float(rp.get("dip", 16.0)),
                        "thumb": float(rp.get("thumb", 10.0))}
            for k, (_nm, _par, _lm, finger, seg) in enumerate(defs):
                if seg == "tip":
                    deg = 0.0
                elif finger == "thumb":
                    deg = flex_deg["thumb"]
                else:
                    deg = flex_deg.get(seg, 0.0)
                Lh = _rx(np.radians(deg))
                n_local[:, 1 + k] = F_rest @ Lh @ F_rest.T
        # quaternion-space bidirectional filter + step cap on the 21 local
        # rotations: runs only inside contiguous "active" stretches (a hand
        # that leaves and returns is not pulled back towards its left-hand
        # pose), and the per-frame step is capped so there is no pop on return
        scfg = hcfg.get("smooth", {}) or {}
        win = int(scfg.get("window", 5))
        poly = int(scfg.get("polyorder", 2))
        max_step = float(scfg.get("max_step_deg", 30.0))
        import numpy as _np
        q = quat_from_matrix(n_local)
        active = _np.isin(state, STATE_ACTIVE) | (state == STATE_FADED)
        for side_mask in _runs(active):
            sl = slice(int(side_mask[0]), int(side_mask[-1]) + 1)
            seg = q[sl]
            if win >= 3 and len(seg) >= 3:
                seg = savgol_quat(seg, window=win, polyorder=poly)
            q[sl] = seg
        n_sm = matrix_from_quat(q)
        # per-frame / per-joint step cap: wrist joint uses the wrist cap,
        # fingers use the smooth cap, and foreshortened frames get the lower
        # foreshorten step cap for both
        cap = np.full((T, 21), max_step)
        cap[:, 0] = float(wcfg["max_step_deg"])
        fore_mask = ratio < fore_min
        cap[fore_mask, :] = np.minimum(cap[fore_mask, :], min(fore_step, max_step))
        cap[fore_mask, 0] = min(float(wcfg["max_step_deg"]), fore_step)
        n_sm = limit_steps(n_sm, cap)
        # blend the hand back in after a gap: the first frames of a returning
        # stretch start from the relaxed/predicted pose and ease in; then
        # re-apply the step cap so the blend itself can never pop
        if fingers_on:
            n_sm = _blend_returns(n_sm, state, hcfg)
        n_sm = limit_steps(n_sm, cap)
        for k, name in enumerate(hand_names):
            local[:, ext_idx[name]] = n_sm[:, k]
        # measured hand targets (anchored at the fitted body wrist position)
        wrist_tgt = fit.positions[:, w_i]
        palm_tgt = wr[:, list(PALM_LANDMARKS)].mean(axis=1)
        target[:, ext_idx[f"hand_{side}"]] = wrist_tgt + palm_tgt
        for name, parent, lm, finger, seg in defs:
            target[:, ext_idx[name]] = wrist_tgt + wr[:, lm]
        hand_frames[side] = {"names": hand_names, "F_rest": F_rest, "rest_local": rest_local}

    # Euler conversion (continuous per joint) and FK
    euler_raw = matrix_to_euler(local, skel_ext.channels)
    max_half = max(60.0, float(hcfg.get("smooth", {}).get("max_step_deg", 45.0)))
    euler = continuous_euler(euler_raw, skel_ext.channels, max_half_step_deg=max_half)
    root = fit.root_translation
    fitted = _fk_batch(euler, off, skel_ext, root)

    # rest positions of the extended skeleton
    rest = np.zeros((J, 3))
    for j in range(1, J):
        par = skel_ext.parents[j]
        rest[j] = rest[par] + off[j]
    rest -= rest[0]

    if not fingers_on:
        # relaxed fingers have no measured target; do not report their
        # distance to the (untracked) landmarks as fit error
        fidx = [ext_idx[d[0]] for d in all_finger_joints()]
        target[:, fidx] = fitted[:, fidx]
    # errors: body target (unchanged) and hand targets on tracked frames
    err_all = np.linalg.norm(fitted - target, axis=2) * 100.0
    per_joint = {skel_ext.joints[j]: float(err_all[:, j].mean()) for j in range(J)}
    hand_err = {}
    for side in ("l", "r"):
        det = tracks[side]["detected"] | np.isin(tracks[side]["state"], STATE_ACTIVE)
        if not det.any():
            hand_err[side] = None
            continue
        jidx = [ext_idx[f"hand_{side}"]] + (
            [ext_idx[d[0]] for d in all_finger_joints() if d[0].startswith(side + "_")]
            if fingers_on else [])
        hand_err[side] = float(err_all[det][:, jidx].mean())
    # bone-length stretch of the extended skeleton
    measured = []
    rest_len = []
    for j in range(1, J):
        par = skel_ext.parents[j]
        # use the extended target consistently (hand_l/hand_r are re-anchored
        # there; mixing the old body target for them inflated the mean)
        measured.append(np.linalg.norm(target[:, j] - target[:, par], axis=1))
        rest_len.append(np.linalg.norm(off[j]))
    measured = np.stack(measured, axis=1)
    rest_len = np.array(rest_len)
    stretch = float(np.mean(measured / np.maximum(rest_len, 1e-9)))
    fit2 = replace(fit, offsets=off, rest=rest, euler=euler, positions=fitted,
                   target=target, fit_error_cm=float(err_all.mean()),
                   stretch_ratio=stretch, per_joint_cm=per_joint,
                   hand_report={"sides": hand_rep, "fit_error_cm": hand_err,
                                "fingers": fingers_on, "joints": list(skel_ext.joints),
                                "parents": list(skel_ext.parents)})
    rep = {"fingers": fingers_on, "n_joints": J, "hand_fit_error_cm": hand_err,
           "sides": hand_rep}
    return fit2, rep
